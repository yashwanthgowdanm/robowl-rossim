// Runs one delivery in MuJoCo: grip, swing, release, flight. A port of robowl/sim.py bowl().
import { BALL_IN_HAND, BALL_M, BALL_R } from "./model.js";
import { MPC } from "./mpc.js";
import { fly } from "./physics.js";
import { RAD, rng as makeRng } from "./robot.js";

const START = -265*RAD, GRIP_T = 0.10, TICK = 1e-3, SUB = 10, TRUNK_BACK = -14*RAD, TRUNK_T = 0.12, SPARE = 60, LEAN = 6*RAD;
const REAL = { timing_ms: 0.06, encoder_rad: 2.0e-4, ripple: 0.015, strength: 0.004, grip: 0.03, seat_mm: 0.3, backlash_rad: 3.0e-4 };
const JOINT = 3, BODY = 1, ACT = 19;

const run = (t, T, w) => t < 0 ? [-w*T/2, 0, 0] : t < T ? [0.5*(w/T)*t*t - w*T/2, (w/T)*t, w/T] : [w*(t - T), w, 0];
const brake = (q, w, t, T) => { const x = Math.min(t, T); return [q + w*(x - x*x/(2*T)), w*(1 - x/T), t < T ? -w/T : 0]; };
const trunkSpeed = d => 4.5*d.speed/110;

export function plan(d, p, b) {
  const swing = p.release - START, T_acc = 2*swing*0.92/p.omega;
  const t_top = GRIP_T + T_acc + (swing - p.omega*T_acc/2)/p.omega;
  const wt = trunkSpeed(d), t_tr = t_top - TRUNK_T, tr_end = TRUNK_BACK + wt*TRUNK_T/2;
  const [bx, , bz] = BALL_IN_HAND, U = b.upper, F = b.fore, wr0 = d.snap ? -4*RAD : 0, A = tr_end + p.release;
  const z = b.hip + (b.shoulder - b.hip)*Math.cos(tr_end) + ((U + F + bz)*Math.cos(A) - bx*Math.cos(d.palm*RAD)*Math.sin(A))*Math.cos(LEAN);
  const lift = Math.max(-.24, Math.min(.24, d.height - .09 - z));
  const palm = d.palm*RAD + (d.palm ? 0 : d.seam*RAD*0.55);
  const ref = t => {
    let [pos, v, a] = run(t - GRIP_T, T_acc, p.omega), q = START + p.omega*T_acc/2 + pos;
    const ts = t - t_top - 0.015;
    if (ts > 0) [q, v, a] = brake(p.release + p.omega*0.015, p.omega, ts, 0.28);
    const u = t - t_tr;
    const tr = u <= 0 ? [TRUNK_BACK, 0, 0] : u < TRUNK_T ? [TRUNK_BACK + wt*u*u/(2*TRUNK_T), wt*u/TRUNK_T, wt/TRUNK_T] : brake(tr_end, wt, u - TRUNK_T, 0.25);
    let wr = [wr0, 0, 0];
    if (d.snap) {
      const T = .06, [ps, wv, wa] = run(t - (t_top - T), T, d.snap);
      wr = t <= t_top + .01 ? [wr0 + ps, wv, wa] : brake(wr0 + d.snap*.01, d.snap, t - t_top - .01, .05);
    }
    return [[lift, 0, 0], [p.yaw, 0, 0], tr, [0, 0, 0], [LEAN, 0, 0], [q, v, a], [5*RAD, 0, 0], [palm, 0, 0], [0, 0, 0], wr];
  };
  const off = t => {
    const x = Math.min(1, Math.max(0, (t - GRIP_T - .25*T_acc)/(t_top + .05 - GRIP_T - .25*T_acc))), e = x*x*(3 - 2*x);
    return [14*RAD, 25*RAD + 155*RAD*e, 12*RAD + 45*RAD*e, 0];
  };
  return { ref, off, t_top };
}

const mat = (X, i) => X.subarray(9*i, 9*i + 9);                       // 3x3 row major
const mv = (R, x) => [R[0]*x[0] + R[1]*x[1] + R[2]*x[2], R[3]*x[0] + R[4]*x[1] + R[5]*x[2], R[6]*x[0] + R[7]*x[1] + R[8]*x[2]];
const mtv = (R, x) => [R[0]*x[0] + R[3]*x[1] + R[6]*x[2], R[1]*x[0] + R[4]*x[1] + R[7]*x[2], R[2]*x[0] + R[5]*x[1] + R[8]*x[2]];
const col = (R, j) => [R[j], R[3 + j], R[6 + j]];
const cross = (a, b) => [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]];
const dot = (a, b) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
const unit = a => { const n = Math.hypot(...a); return a.map(x => x/n); };

/**
 * mj: the MuJoCo module, m/data: model and a fresh MjData, D: exported data, d: delivery, p: action,
 * c: Conditions, body: Body, real: {level, seed} or null. Records body poses for playback.
 */
export function bowl(mj, m, data, D, d, p, c, body, real = null, { record = true, follow = 0.30, every = 5e-4 } = {}) {
  const res = { ok: false, note: "", peak: {}, elbow_ext: 0, limited: 0 };
  const g = real && real.level > 0 ? makeRng(real.seed) : null, lv = g ? real.level : 0;
  const n01 = (s, k) => k == null ? (g ? lv*s*g() : 0) : Array.from({ length: k }, () => g ? lv*s*g() : 0);
  const id = (type, name) => { const i = mj.mj_name2id(m, type, name); if (i < 0) throw Error(`missing ${name}`); return i; };
  mj.mj_resetData(m, data);
  const J = D.arm, n = J.length, side = body.side;
  const jq = j => m.jnt_qposadr[id(JOINT, j)], jv = j => m.jnt_dofadr[id(JOINT, j)];
  const qa = J.map(jq), va = J.map(jv), oq = D.off.map(jq), ov = D.off.map(jv);
  const act = name => id(ACT, name), ai = J.map(act), oi = D.off.map(act);
  const tmax = J.map((j, i) => D.motor[j][0]*(1 + n01(REAL.strength))), vmax = J.map(j => D.motor[j][1]);
  const play = n01(REAL.backlash_rad, n); play[0] = 0;
  const bj = id(JOINT, "ball"), bq = m.jnt_qposadr[bj], bv = m.jnt_dofadr[bj], bb = id(BODY, "ball");
  const sp = J.indexOf("b_sh_pitch"), wrist = id(BODY, "b_wrist");
  const cq = jq(`${side}_thumb_cmc_abd`), cv = jv(`${side}_thumb_cmc_abd`);
  const FJ = D.hand.joints[side], fq = {}, fv = {};
  for (const f of D.hand.fingers) { fq[f] = FJ[f].map(jq); fv[f] = FJ[f].map(jv); }
  const pf = m.pair_friction;                                         // fingertip friction varies a little from ball to ball
  if (!m._mu) m._mu = Float64Array.from(pf);
  const gk = 1 + n01(REAL.grip);
  for (let i = 0; i < pf.length; i++) pf[i] = m._mu[i]*(i % 5 < 2 ? gk : 1);

  const { ref, off, t_top } = plan(d, p, body);
  const qpos = () => data.qpos, qvel = () => data.qvel, ctrl = () => data.ctrl;
  const r0 = ref(0);
  qa.forEach((a, i) => qpos()[a] = r0[i][0]); oq.forEach((a, i) => qpos()[a] = off(0)[i]);
  for (const f of D.hand.fingers) fq[f].forEach((a, k) => qpos()[a] = d.fingers.includes(f) ? [.35, .25, .25][k] : .1);
  qpos()[cq] = 1.2;
  mj.mj_kinematics(m, data);
  let Rw = mat(data.xmat, wrist);
  const seat = [BALL_IN_HAND[0], -body.sign*BALL_IN_HAND[1], BALL_IN_HAND[2]].map(x => x + n01(REAL.seat_mm*1e-3));
  const nrm = mv(Rw, p.axis || [0, 1, 0]), ax = unit(cross(nrm, [0.3, 0.5, 0.8])), ay = cross(nrm, ax);
  const qt = new mj.DoubleBuffer(4);
  mj.mju_mat2Quat(qt, [ax[0], ay[0], nrm[0], ax[1], ay[1], nrm[1], ax[2], ay[2], nrm[2]]);
  const wp = data.xpos.subarray(3*wrist, 3*wrist + 3), s0 = mv(Rw, seat);
  for (let k = 0; k < 3; k++) qpos()[bq + k] = wp[k] + s0[k];
  qpos().set(qt.GetView(), bq + 3); qt.delete();
  mj.mj_forward(m, data);

  const mpc = new MPC(D.mpc, n), nv = m.nv;
  const Mf = new mj.DoubleBuffer(nv*nv), Jp = new mj.DoubleBuffer(3*nv), Jd = new mj.DoubleBuffer(3*nv);
  const peak = new Float64Array(n), elbow = [];
  let t_fire = null, t_cmd = 1e9, tau = new Float64Array(n), Rfire = null, free = 0, fl = null, loose = false;
  const lag = 0.0012, flexN = {}, frames = [], times = [];
  for (const f of D.hand.fingers) flexN[f] = D.hand.flex[f]*(f === "th" ? 0.70 : 0.80);
  let t_end = 4.0, t = 0;
  const hold_until = GRIP_T*0.6, nb = m.nbody;
  const snap = () => { const f = new Float32Array(7*nb); f.set(data.xpos, 0); f.set(data.xquat, 3*nb); frames.push(f); times.push(data.time); };

  const fingers = t => {
    const fire = t - t_cmd, C = ctrl(), Q = qpos(), V = qvel();
    for (const f of D.hand.fingers) {
      const fl_ = act(`${f}_flex`), ex = act(`${f}_ext`);
      if (f === "th" || d.fingers.includes(f)) {
        const wait = f === "th" ? 0 : lag;
        if (f !== "th" && wait <= fire && fire < d.drag_ms*1e-3) { C[fl_] = -flexN[f]*d.drag; C[ex] = 0; }
        else if (fire >= wait) {
          C[fl_] = 0;
          const q = fq[f].reduce((s, a) => s + Q[a], 0)/3, w = fv[f].reduce((s, a) => s + V[a], 0)/3, k = f === "th" ? 1 : d.flick;
          C[ex] = Math.min(D.hand.ext, Math.max(0, D.hand.ext*k*Math.min(1, (q - .05)/.25) + .01*w));
        } else { C[fl_] = -flexN[f]*Math.min(1, t/.03); C[ex] = 0; }
      } else { C[fl_] = -SPARE; C[ex] = 0; }
    }
    C[act("th_mcpflex")] = fire >= 0 ? 0 : -flexN.th*.5*Math.min(1, t/.03);
    const want = fire < 0 ? 1.35 : 0.5;
    C[act("th_cmc")] = Math.min(D.hand.cmc, Math.max(-D.hand.cmc, 20*(want - Q[cq]) - .15*V[cv]));
  };
  const touching = () => {
    if (!data.ncon) return false;
    const cs = data.contact; let hit = false;
    for (let i = 0; i < data.ncon && !hit; i++) {
      const k = cs.get(i);
      hit = m.geom_bodyid[k.geom1] === bb || m.geom_bodyid[k.geom2] === bb;
      k.delete?.();
    }
    cs.delete();
    return hit;
  };

  outer: while (t < t_end) {
    t = data.time;
    if (t < Math.min(t_top + .40, t_end)) {
      const Q = qpos(), V = qvel();
      const q = qa.map((a, i) => Q[a] + play[i] + n01(REAL.encoder_rad)), v = va.map(a => V[a]);
      mj.mj_fullM(m, data, Mf);
      const MF = Mf.GetView(), Ma = new Float64Array(n*n), h = va.map(a => data.qfrc_bias[a]);
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) Ma[i*n + j] = MF[va[i]*nv + va[j]];
      if (!loose) {                                                  // feel the weight of the ball in the hand
        const pt = Array.from(data.xpos.subarray(3*bb, 3*bb + 3));
        mj.mj_jac(m, data, Jp, null, pt, wrist); mj.mj_jacDot(m, data, Jd, null, pt, wrist);
        const JP = Jp.GetView(), JD = Jd.GetView(), Jc = [0, 1, 2].map(r => va.map(a => JP[r*nv + a]));
        const acc = [0, 1, 2].map(r => va.reduce((s, a, k) => s + JD[r*nv + a]*v[k], 0) + (r === 2 ? 9.81 : 0));
        for (let i = 0; i < n; i++) {
          for (let j = 0; j < n; j++) Ma[i*n + j] += BALL_M*(Jc[0][i]*Jc[0][j] + Jc[1][i]*Jc[1][j] + Jc[2][i]*Jc[2][j]);
          h[i] += BALL_M*(Jc[0][i]*acc[0] + Jc[1][i]*acc[1] + Jc[2][i]*acc[2]);
        }
      }
      const lim = tmax.map((tm, i) => tau[i]*v[i] < 0 ? tm : tm*Math.min(1, Math.max(.05, 1 - Math.max(0, Math.abs(v[i]))/vmax[i])));
      const refs = Array.from({ length: mpc.N }, (_, k) => ref(t + (k + 1)*TICK));
      tau = mpc.solve(Ma, h, q, v, refs, lim);
      const C = ctrl();
      tau.forEach((x, i) => { const o = Math.min(tmax[i], Math.max(-tmax[i], x*(1 + n01(REAL.ripple)))); C[ai[i]] = o;
        if (GRIP_T < t && t < t_top + .02) { peak[i] = Math.max(peak[i], Math.abs(o)); if (i === sp) res.peak_power = Math.max(res.peak_power || 0, Math.abs(o*v[i])); } });
      if (GRIP_T < t && t < t_top + .02) elbow.push(Q[qa[6]]/RAD);
      const o = off(t);
      oi.forEach((a, i) => C[a] = Math.min(120, Math.max(-120, data.qfrc_bias[ov[i]] + MF[ov[i]*nv + ov[i]]*(900*(o[i] - Q[oq[i]]) - 60*V[ov[i]]))));
      if (t_fire === null && t > GRIP_T + .05 && v[sp] > 5) {           // a hardware timer, finer than the 1 ms control tick
        const eta = (p.release - Q[qa[sp]] - play[sp])/v[sp];
        if (eta < 1.5*TICK) { t_fire = t + Math.max(0, eta); Rfire = Float64Array.from(mat(data.xmat, wrist)); t_cmd = t_fire + n01(REAL.timing_ms*1e-3); }
      }
    }
    const steps = t_fire === null || t > t_cmd + .02 ? SUB : 1;
    for (let s = 0; s < SUB/steps; s++) {
      t = data.time;
      fingers(t);
      const X = data.xfrc_applied;
      if (t < hold_until) {                                          // the ball is fed into the hand and held there
        Rw = mat(data.xmat, wrist);
        const w0 = data.xpos.subarray(3*wrist, 3*wrist + 3), sp_ = mv(Rw, seat), V = qvel();
        for (let k = 0; k < 3; k++) { X[6*bb + k] = 4000*(w0[k] + sp_[k] - data.xpos[3*bb + k]) - 30*V[bv + k]; X[6*bb + 3 + k] = -.002*V[bv + 3 + k]; }
      } else if (!fl) for (let k = 0; k < 6; k++) X[6*bb + k] = 0;
      if (fl) {                                                      // in the air: the flight model owns the ball
        const P = fl.path; let i = fl._i || 1;
        while (i < P.length - 1 && P[i][0] < t) i++;
        fl._i = i;
        const a = Math.min(1, Math.max(0, (t - P[i-1][0])/Math.max(1e-9, P[i][0] - P[i-1][0]))), Q = qpos(), V = qvel();
        for (let k = 0; k < 3; k++) { Q[bq + k] = P[i-1][k+1]*(1 - a) + P[i][k+1]*a; V[bv + k] = fl.vel[i][k]; }
        const sw = mtv(mat(data.xmat, bb), fl.spin[i]); for (let k = 0; k < 3; k++) V[bv + 3 + k] = sw[k];
      }
      if (record && (!times.length || t - times[times.length - 1] >= every - 1e-6)) snap();
      for (let k = 0; k < steps; k++) mj.mj_step(m, data);
      if (!fl && t_fire !== null && data.time > t_cmd + .0005) {
        free = touching() ? 0 : free + steps;
        if (free >= 15) {
          loose = true;
          const Rb = mat(data.xmat, bb), Q = qpos(), V = qvel();
          const x = [0, 1, 2].map(k => Q[bq + k]), v3 = [0, 1, 2].map(k => V[bv + k]), w = mv(Rb, [V[bv + 3], V[bv + 4], V[bv + 5]]);
          Object.assign(res, { t_release: data.time, speed: Math.hypot(...v3)*3.6, height: x[2], spin: w, rpm: Math.hypot(...w)*60/(2*Math.PI) });
          let nb3 = col(Rb, 2); const nraw = [...nb3]; if (nb3[1] < 0) nb3 = nb3.map(x => -x);
          res.seam_angle = Math.asin(Math.max(-1, Math.min(1, -dot(nb3, v3)/Math.hypot(...v3))))/RAD;
          const u = unit(w);
          res.wobble = Math.acos(Math.min(1, Math.abs(dot(nb3, u))))/RAD;
          res.seam_normal = nraw;
          if (v3[0] <= 5) { res.note = "bad release"; break outer; }
          fl = res.flight = fly(x, v3, w, nraw, c, g, data.time);
          res.ok = true;
          if (fl.full_toss) res.note = "full toss";
          t_end = record ? data.time + follow : 0;
          break;
        }
        if (data.time > t_cmd + .04) { res.note = "ball stuck in the hand"; break outer; }
      }
    }
    if (!fl && t_fire === null && t > hold_until) {
      Rw = mat(data.xmat, wrist);
      const rel = mtv(Rw, [0, 1, 2].map(k => data.xpos[3*bb + k] - data.xpos[3*wrist + k]));
      if (Math.hypot(rel[0] - seat[0], rel[1] - seat[1], rel[2] - seat[2]) > .035) { res.note = "grip slipped before release"; break; }
    }
    if (!Number.isFinite(qpos()[0])) { res.note = "simulation diverged"; break; }
  }
  Mf.delete(); Jp.delete(); Jd.delete();
  J.forEach((j, i) => res.peak[j] = peak[i]);
  res.elbow_ext = elbow.length ? Math.max(...elbow) - Math.min(...elbow) : 0;
  res.limited = mpc.limited;
  res.t_top = t_top;
  if (record) { res.times = times; res.frames = frames; }
  if (res.ok) {
    const f = res.flight;
    Object.assign(res, { length: 18.90 - f.bounce[0], line: f.at_stumps[1], z: f.at_stumps[2], swing: f.swing, turn: f.turn, hit: f.hit, full_toss: f.full_toss });
  }
  return res;
}
