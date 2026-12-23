"""Runs one delivery: grip, swing, release, flight, bounce, stumps."""
import math
from dataclasses import dataclass, field
import mujoco
import numpy as np
from . import hand
from . import model as M
from .deliveries import Delivery
from .model import Body
from .mpc import MPC
from .physics import PITCH, Conditions, fly

START = math.radians(-265)          # arm held out in front; swings down, back and over
GRIP_T = 0.10                       # time to close the fingers and settle
TICK = 1e-3                         # controller period
SUB = 10                            # physics steps per tick
TRUNK_BACK, TRUNK_T = math.radians(-14), 0.12
SPARE = 60.0                        # cable pull on fingers that are not gripping, N
LEAN = math.radians(6)              # arm leans slightly outwards, as a bowler's does


@dataclass
class Params:
    """What the robot learns for each delivery."""
    omega: float                    # shoulder speed at release, rad/s
    release: float                  # shoulder angle at which the fingers open, rad (0 = in line with the trunk)
    yaw: float = 0.0                # waist rotation, rad
    axis: tuple = None              # how to seat the seam: the spin axis this grip produces, in the wrist frame

    @staticmethod
    def guess(d: Delivery, b: Body = Body()):
        wt = trunk_speed(d)
        v = d.speed/3.6 - wt*(b.shoulder - b.hip + b.reach) - d.snap*M.BALL_IN_HAND[2]
        v -= 3.0*max(0., 1 - abs(d.palm)/60)               # the ball gains a little as it rolls off the fingers
        return Params(v/b.reach, math.radians(-24), b.sign*-0.012)


def trunk_speed(d):
    return 4.5*d.speed/110


@dataclass
class Realism:
    """Imperfections of a real machine. level 0 = perfect, 1 = good hardware, 2 = cheap hardware."""
    level: float = 1.0
    seed: int = 0
    timing_ms: float = 0.06         # scatter of the finger-release command
    encoder_rad: float = 2.0e-4     # joint reading noise (about 15 bit)
    ripple: float = 0.015           # motor torque ripple
    strength: float = 0.004         # shot-to-shot motor strength (temperature, supply voltage)
    grip: float = 0.03              # shot-to-shot fingertip friction
    seat_mm: float = 0.3            # where the ball sits in the hand
    backlash_rad: float = 3.0e-4    # shot-to-shot joint offset from gear play


@dataclass
class Result:
    delivery: Delivery
    params: Params
    ok: bool = False
    note: str = ""
    t_release: float = 0.0
    speed: float = 0.0              # km/h
    height: float = 0.0
    spin: np.ndarray = None         # rad/s, world, at release
    seam_angle: float = 0.0
    seat_error: np.ndarray = None   # spin axis minus seam normal as released, in the wrist frame
    seam_normal: np.ndarray = None
    wobble: float = 0.0             # angle between seam normal and spin axis, degrees
    peak_torque: dict = field(default_factory=dict)
    peak_power: float = 0.0
    elbow_ext: float = 0.0          # degrees of straightening over the swing (limit 15)
    grip_force: float = 0.0         # largest single finger contact force, N
    limited: int = 0                # ticks on which the MPC hit a motor limit
    flight: object = None
    times: np.ndarray = None
    qpos: np.ndarray = None

    rpm = property(lambda s: float(np.linalg.norm(s.spin)*60/(2*math.pi)))
    bounce = property(lambda s: s.flight.bounce)
    bounce_t = property(lambda s: s.flight.bounce_t)
    at_stumps = property(lambda s: s.flight.at_stumps)
    stumps_t = property(lambda s: s.flight.stumps_t)
    swing = property(lambda s: s.flight.swing)
    turn = property(lambda s: s.flight.turn)
    hit = property(lambda s: s.flight.hit)
    path = property(lambda s: s.flight.path)
    length = property(lambda s: M.STUMPS_X - s.flight.bounce[0])


def _run(t, T, w):
    """Constant-acceleration run to speed w at time T, then constant speed. Position is relative to T."""
    if t < 0:
        return -w*T/2, 0., 0.
    if t < T:
        a = w/T
        return 0.5*a*t*t - w*T/2, a*t, a
    return w*(t - T), w, 0.


def _brake(q, w, t, T):
    """Slow from speed w to rest over T."""
    x = min(t, T)
    return q + w*(x - x*x/(2*T)), w*(1 - x/T), (-w/T if t < T else 0.)


_cache = {}


def get_model(scenery, pitch, body, screen=None):
    k = (scenery, pitch if scenery else "", body, screen)
    if k not in _cache:
        _cache[k] = mujoco.MjModel.from_xml_string(M.build_xml(scenery, pitch, body, screen=screen))
    return _cache[k]


def plan(d, p, b):
    """Joint references as functions of time, and the planned release time."""
    swing = p.release - START
    T_acc = 2*swing*0.92/p.omega                             # full speed at 92 % of the swing
    t_top = GRIP_T + T_acc + (swing - p.omega*T_acc/2)/p.omega
    wt = trunk_speed(d)
    t_tr = t_top - TRUNK_T
    tr_end = TRUNK_BACK + wt*TRUNK_T/2                        # trunk angle at release
    s = b.sign
    U, F, (bx, by, bz) = b.upper, b.fore, M.BALL_IN_HAND
    wr0 = math.radians(-4) if d.snap else 0.0
    A = tr_end + p.release
    z = b.hip + (b.shoulder - b.hip)*math.cos(tr_end) + ((U + F + bz)*math.cos(A) - bx*math.cos(math.radians(d.palm))*math.sin(A))*math.cos(LEAN)
    lift = max(-.24, min(.24, d.height - .09 - z))        # the ball rises ~9 cm more as it rolls off the fingers
    palm = math.radians(d.palm) + (math.radians(d.seam)*0.55 if not d.palm else 0.0)

    def ref(t):
        pos, v, a = _run(t - GRIP_T, T_acc, p.omega)
        q = START + p.omega*T_acc/2 + pos
        ts = t - t_top - 0.015                               # follow-through
        if ts > 0:
            q, v, a = _brake(p.release + p.omega*0.015, p.omega, ts, 0.28)
        u = t - t_tr
        if u <= 0:
            tr = (TRUNK_BACK, 0., 0.)
        elif u < TRUNK_T:
            tr = (TRUNK_BACK + wt*u*u/(2*TRUNK_T), wt*u/TRUNK_T, wt/TRUNK_T)
        else:
            tr = _brake(tr_end, wt, u - TRUNK_T, 0.25)
        if d.snap:
            T = .06
            pos, wv, wa = _run(t - (t_top - T), T, d.snap)
            wr = (wr0 + pos, wv, wa) if t <= t_top + .01 else _brake(wr0 + d.snap*.01, d.snap, t - t_top - .01, .05)
        else:
            wr = (wr0, 0., 0.)
        return np.array([(lift, 0, 0), (p.yaw, 0, 0), tr, (0, 0, 0), (LEAN, 0, 0), (q, v, a),
                         (math.radians(5), 0, 0), (palm, 0, 0), (0, 0, 0), wr])

    def off(t):
        """The other arm: reaches up, then pulls down as the bowling arm comes over."""
        x = min(1., max(0., (t - GRIP_T - .25*T_acc)/(t_top + .05 - GRIP_T - .25*T_acc)))
        e = x*x*(3 - 2*x)
        return np.array([math.radians(14), math.radians(25) + math.radians(155)*e, math.radians(12) + math.radians(45)*e, 0])
    return ref, off, t_top


def bowl(d: Delivery, p: Params, cond: Conditions = None, body: Body = Body(), real: Realism = None,
         scenery=False, record=False, tail=0.0, screen=None):
    c = cond or Conditions(roughness=d.roughness)
    m = get_model(scenery, c.pitch, body, screen)
    D = mujoco.MjData(m)
    res = Result(d, p)
    rng = np.random.default_rng(real.seed) if real and real.level > 0 else None
    lv = real.level if rng is not None else 0.0
    n01 = (lambda s, k=None: lv*s*rng.normal(size=k)) if rng is not None else (lambda s, k=None: 0.0 if k is None else np.zeros(k))

    J = M.ARM
    qa = np.array([m.joint(j).qposadr[0] for j in J]); va = np.array([m.joint(j).dofadr[0] for j in J])
    oq = np.array([m.joint(j).qposadr[0] for j in M.OFF]); ov = np.array([m.joint(j).dofadr[0] for j in M.OFF])
    act = {m.actuator(i).name: i for i in range(m.nu)}
    ai = np.array([act[j] for j in J]); oi = np.array([act[j] for j in M.OFF])
    tmax = np.array([M.MOTOR[j][0] for j in J], float)*(1 + n01(real.strength if real else 0, len(J)))
    vmax = np.array([M.MOTOR[j][1] for j in J], float)
    gear_play = n01(real.backlash_rad if real else 0, len(J)); gear_play[0] = 0
    bq, bv, bb = m.joint("ball").qposadr[0], m.joint("ball").dofadr[0], m.body("ball").id
    sp = J.index("b_sh_pitch")
    side = body.side
    cmc = m.joint(f"{side}_thumb_cmc_abd"); cq, cv = cmc.qposadr[0], cmc.dofadr[0]
    fq = {f: [m.joint(j).qposadr[0] for j in hand.joints(side, f)] for f in hand.FINGERS}
    fv = {f: [m.joint(j).dofadr[0] for j in hand.joints(side, f)] for f in hand.FINGERS}
    wrist = m.body("b_wrist").id
    if rng is not None:
        m.pair_friction[:, :2] = _base_friction(m)[:, :2]*(1 + n01(real.grip))
    else:
        m.pair_friction[:, :2] = _base_friction(m)[:, :2]

    ref, off, t_top = plan(d, p, body)
    r0 = ref(0)
    D.qpos[qa], D.qpos[oq] = r0[:, 0], off(0)
    for f in hand.FINGERS:                                    # an open hand, ready for the ball
        D.qpos[fq[f]] = (.35, .25, .25) if f in d.fingers else (.1, .1, .1)
    D.qpos[cq] = 1.2
    mujoco.mj_kinematics(m, D)
    Rw = D.xmat[wrist].reshape(3, 3)
    seat = np.array(M.BALL_IN_HAND)*[1, -body.sign, 1]
    seat = seat + n01((real.seat_mm if real else 0)*1e-3, 3)
    # the seam is seated square to the spin axis this grip is known to produce, so it stays stable in the air
    nrm = Rw @ (np.array(p.axis) if p.axis is not None else np.array([0, 1.0, 0]))
    ax = np.cross(nrm, [0.3, 0.5, 0.8]); ax /= np.linalg.norm(ax)
    qt = np.zeros(4); mujoco.mju_mat2Quat(qt, np.column_stack([ax, np.cross(nrm, ax), nrm]).ravel())
    D.qpos[bq:bq+3] = D.xpos[wrist] + Rw @ seat
    D.qpos[bq+3:bq+7] = qt
    mujoco.mj_forward(m, D)

    ctrl = MPC(len(J), TICK)
    Mf, Jp, Jd = np.zeros((m.nv, m.nv)), np.zeros((3, m.nv)), np.zeros((3, m.nv))
    peak = np.zeros(len(J)); elbow = []
    t_fire = None; t_cmd = 1e9; tau = np.zeros(len(J)); tau_next = None
    times, qs = [], []
    free = 0; fl = None; fx = None; loose = False
    lag = 0.0012
    flex_n = {f: hand.FLEX_N[f]*(0.80 if f != "th" else 0.70) for f in hand.FINGERS}
    t_end, t = 4.0, 0.0
    hold_until = GRIP_T*0.6

    def fingers(t):
        fire = t - t_cmd
        for f in hand.FINGERS:
            fl_, ex = act[f + "_flex"], act[f + "_ext"]
            if f == "th" or f in d.fingers:
                wait = 0.0 if f == "th" else lag
                if f != "th" and wait <= fire < d.drag_ms*1e-3:
                    D.ctrl[fl_] = -flex_n[f]*d.drag; D.ctrl[ex] = 0   # ball squeezes out under the fingertips
                elif fire >= wait:
                    D.ctrl[fl_] = 0
                    q = D.qpos[fq[f]].mean(); w = D.qvel[fv[f]].mean()
                    k = d.flick if f != "th" else 1.0
                    D.ctrl[ex] = min(hand.EXT_NM, max(0., hand.EXT_NM*k*min(1., (q - .05)/.25) - .0 + .01*w))
                else:
                    D.ctrl[fl_] = -flex_n[f]*min(1., t/.03); D.ctrl[ex] = 0
            else:
                D.ctrl[fl_] = -SPARE; D.ctrl[ex] = 0 if SPARE > 5 else .3     # spare fingers stay out of the way
        D.ctrl[act["th_mcpflex"]] = 0 if fire >= 0 else -flex_n["th"]*.5*min(1., t/.03)
        want = 1.35 if fire < 0 else 0.5
        D.ctrl[act["th_cmc"]] = np.clip(20*(want - D.qpos[cq]) - .15*D.qvel[cv], -hand.CMC_NM, hand.CMC_NM)

    while t < t_end:
        t = D.time
        # ---- control tick ----
        if t < t_top + .40 or record:
            q = D.qpos[qa] + gear_play + n01(real.encoder_rad if real else 0, len(J)); v = D.qvel[va]
            mujoco.mj_fullM(m, D, Mf)
            Ma = Mf[np.ix_(va, va)].copy(); h = D.qfrc_bias[va].copy()
            if not loose:                                     # feel the weight of the ball in the hand
                pt = D.xpos[bb]
                mujoco.mj_jac(m, D, Jp, None, pt, wrist); mujoco.mj_jacDot(m, D, Jd, None, pt, wrist)
                Jc = Jp[:, va]
                Ma += M.BALL_M*Jc.T @ Jc
                h += M.BALL_M*Jc.T @ (Jd[:, va] @ v + [0, 0, 9.81])
            lim = tmax*np.clip(1 - np.maximum(0, np.abs(v))/vmax, .05, 1)
            lim = np.where(tau*v < 0, tmax, lim)              # braking is not speed limited
            refs = np.array([ref(t + (k+1)*TICK) for k in range(ctrl.N)])
            tau = ctrl.solve(Ma, h, q, v, refs, lim)
            out = np.clip(tau*(1 + n01(real.ripple if real else 0, len(J))), -tmax, tmax)
            D.ctrl[ai] = out
            o = off(t); D.ctrl[oi] = np.clip(D.qfrc_bias[ov] + np.diag(Mf)[ov]*(900*(o - D.qpos[oq]) - 60*D.qvel[ov]), -120, 120)
            if GRIP_T < t < t_top + .02:
                peak = np.maximum(peak, np.abs(out)); elbow.append(math.degrees(D.qpos[qa[6]]))
                res.peak_power = max(res.peak_power, abs(out[sp]*v[sp]))
            # schedule the release with a hardware timer: far finer than the 1 ms control period
            if t_fire is None and t > GRIP_T + .05 and v[sp] > 5:
                eta = (p.release - D.qpos[qa[sp]] - gear_play[sp])/v[sp]
                if eta < 1.5*TICK:
                    t_fire = t + max(0., eta)
                    Rfire = D.xmat[wrist].reshape(3, 3).copy()
                    t_cmd = t_fire + n01((real.timing_ms if real else 0)*1e-3)
        # ---- physics ----
        steps = SUB if (t_fire is None or t > t_cmd + .02) else 1
        for _ in range(SUB//steps):
            t = D.time
            fingers(t)
            if t < hold_until:                                # the ball is fed into the hand and held there
                Rw = D.xmat[wrist].reshape(3, 3)
                D.xfrc_applied[bb, :3] = 4000*(D.xpos[wrist] + Rw @ seat - D.xpos[bb]) - 30*D.qvel[bv:bv+3]
                D.xfrc_applied[bb, 3:] = -.002*D.qvel[bv+3:bv+6]
            elif fl is None:
                D.xfrc_applied[bb] = 0
            if fl is not None and not fx:                     # in the air: the flight model owns the ball
                i = min(len(fl.path) - 1, int(np.searchsorted(fl.path[:, 0], t)))
                i0 = max(0, i - 1); span = fl.path[i, 0] - fl.path[i0, 0]
                a = 0 if span <= 0 else min(1., max(0., (t - fl.path[i0, 0])/span))
                D.qpos[bq:bq+3] = fl.path[i0, 1:]*(1 - a) + fl.path[i, 1:]*a
                D.qvel[bv:bv+3] = fl.vel[i]
                Rb = D.xmat[bb].reshape(3, 3)
                D.qvel[bv+3:bv+6] = Rb.T @ fl.spin[i]
                if D.qpos[bq] > M.STUMPS_X - .25 or t >= fl.stumps_t:
                    fx = True                                 # hand back to MuJoCo to hit the stumps
            if fx and D.qpos[bq+2] < M.BALL_R and D.qvel[bv+2] < 0:
                D.qvel[bv:bv+3] *= [.8, .8, -.4]
            if record and (not times or t - times[-1] >= 4.9e-4):
                times.append(t); qs.append(D.qpos.copy())
            mujoco.mj_step(m, D, nstep=steps)
            if fl is None and t_fire is not None and D.time > t_cmd + .0005:
                touch = False
                for i in range(D.ncon):
                    g = D.contact.geom[i]
                    if m.geom_bodyid[g[0]] == bb or m.geom_bodyid[g[1]] == bb:
                        touch = True; break
                free = 0 if touch else free + steps
                if free >= 15:
                    loose = True
                    Rb = D.xmat[bb].reshape(3, 3)
                    x, v3, w = D.qpos[bq:bq+3].copy(), D.qvel[bv:bv+3].copy(), Rb @ D.qvel[bv+3:bv+6]
                    res.t_release, res.speed, res.height, res.spin = D.time, float(np.linalg.norm(v3)*3.6), float(x[2]), w
                    nb = Rb[:, 2].copy()
                    if nb[1] < 0:
                        nb = -nb
                    res.seam_angle = math.degrees(math.asin(np.clip(-(nb @ v3)/np.linalg.norm(v3), -1, 1)))
                    res.seam_normal = Rb[:, 2].copy()
                    u = w/np.linalg.norm(w)
                    res.wobble = math.degrees(math.acos(min(1., abs(float(nb @ u)))))
                    res.seat_error = Rfire.T @ ((u if u @ nb > 0 else -u) - nb)
                    res.ok = v3[0] > 5
                    if not res.ok:
                        res.note = "bad release"; t_end = 0; break
                    fl = res.flight = fly(x, v3, w, Rb[:, 2], c, rng, t=D.time)
                    if fl.full_toss:
                        res.note = "full toss"
                    if not record:
                        t_end = 0
                    else:
                        t_end = fl.stumps_t + tail
                    break
                if D.time > t_cmd + .04:
                    res.note = "ball stuck in the hand"; t_end = 0; break
        if fl is None and t_fire is None and t > hold_until:
            Rw = D.xmat[wrist].reshape(3, 3)
            if np.linalg.norm(Rw.T @ (D.xpos[bb] - D.xpos[wrist]) - seat) > .035:
                res.note = "grip slipped before release"; break
            if t > GRIP_T and int(round(t*1000)) % 10 == 0:
                for i in range(D.ncon):
                    f6 = np.zeros(6); mujoco.mj_contactForce(m, D, i, f6)
                    res.grip_force = max(res.grip_force, f6[0])
        if not np.isfinite(D.qpos[0]):
            res.note = "simulation diverged"; break
    res.peak_torque = dict(zip(J, peak.tolist()))
    res.elbow_ext = max(elbow) - min(elbow) if elbow else 0.0
    res.limited = ctrl.limited
    if record:
        res.times, res.qpos = np.array(times), np.array(qs)
    return res


_mu = {}


def _base_friction(m):
    k = id(m)
    if k not in _mu:
        _mu[k] = m.pair_friction.copy()
    return _mu[k]
