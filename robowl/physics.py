"""Ball flight and bounce, built on published measurements.

Sources (see README): swing coefficients and switch Reynolds numbers from the 2024 Flow
review of cricket ball swing and the 2023 Flow wind-tunnel study of an SG Test ball; lift
from Sayers & Hill as quoted in that review; pitch restitution from Howard's Cambridge
laboratory pitches. Values marked EST are estimates, not measurements.
"""
from dataclasses import dataclass, asdict
import math
import numpy as np
from .model import BALL_R, BALL_M, STUMPS_X, STUMP_H, STUMP_HALF_W

AREA = math.pi*BALL_R**2
INERTIA = 0.4*BALL_M*BALL_R**2


@dataclass
class Conditions:
    pitch: str = "hard"          # green | hard | dust
    roughness: float = 0.1       # 0 = brand new, 1 = very worn
    temp_c: float = 25.0
    humidity: float = 0.5
    altitude: float = 0.0        # m above sea level
    wind_x: float = 0.0          # m/s, + is a tail wind
    wind_y: float = 0.0          # m/s, + blows towards the off side

    @property
    def rho(self):
        T = self.temp_c + 273.15
        P = 101325*(1 - 2.25577e-5*self.altitude)**5.25588
        pv = self.humidity*611.2*math.exp(17.67*self.temp_c/(self.temp_c + 243.5))
        return (P - pv)/(287.05*T) + pv/(461.5*T)

    @property
    def nu(self):
        """Kinematic viscosity (Sutherland)."""
        T = self.temp_c + 273.15
        return 1.458e-6*T**1.5/(T + 110.4)/self.rho


# pitch: restitution, friction (EST), crater slope in radians (EST, set so a 115 km/h
# good-length ball reaches about the top of the stumps on a hard pitch), seam kick in degrees (EST)
PITCH = {"green": (0.38, 0.36, 0.085, 1.0),
         "hard": (0.40, 0.40, 0.075, 0.5),
         "dust": (0.30, 0.52, 0.070, 0.4)}     # cracked pitches measured near 0.30

# conventional swing coefficient against seam angle: 0.36 at 15 deg, 0.31 at 30 deg (Barton)
_ANG = np.array([0, 10, 15, 30, 50, 70, 90.])
_CS = np.array([0, .27, .36, .31, .27, .12, 0])
_RE = np.array([0, 10, 20, 30, 90.])            # switch Reynolds number falls as the seam turns
_REK = np.array([1.2, 1.15, 1.0, .95, .80])


def side_coeff(re, ang, wear):
    """Swing coefficient: + towards the seam (conventional), - away from it (reverse)."""
    conv = float(np.interp(ang, _ANG, _CS))*0.9*(1 - 0.4*wear)
    rev = -(0.08 + 0.12*wear)*min(1.0, ang/10)
    sw = (2.0e5 - 0.82e5*wear)*float(np.interp(ang, _RE, _REK))
    k = 0.5*(1 + math.tanh((re - sw)/0.10e5))
    onset = min(1.0, max(0.0, (re - 0.35e5)/0.35e5))
    return onset*(conv*(1 - k) + rev*k)


def lift_coeff(S):
    """Magnus lift against spin parameter: 0.14 at 0.063 and 0.21 at 0.126 (Sayers & Hill, 30 m/s)."""
    return S/(0.30 + 2.38*S)


def drag_coeff(re, ang, wear):
    """0.40-0.48 below the drag crisis, falling gently above it for small seam angles."""
    cd = 0.43 - 0.03*min(1.0, ang/70)
    k = 0.5*(1 + math.tanh((re - 2.0e5 + 0.4e5*wear)/0.2e5))
    return cd - 0.10*k


def aero_acc(v, w, n, c, rho, nu):
    u0, u1, u2 = v[0] - c.wind_x, v[1] - c.wind_y, v[2]
    s = math.sqrt(u0*u0 + u1*u1 + u2*u2)
    if s < 1:
        return np.zeros(3)
    e = np.array([u0, u1, u2])/s
    q = 0.5*rho*AREA*s*s/BALL_M
    re = s*2*BALL_R/nu
    nv = float(n @ e)
    ang = math.degrees(math.asin(min(1.0, abs(nv))))
    a = -drag_coeff(re, ang, c.roughness)*q*e
    sp = np.array([w[1]*e[2] - w[2]*e[1], w[2]*e[0] - w[0]*e[2], w[0]*e[1] - w[1]*e[0]])
    m = math.sqrt(sp @ sp)
    if m > 1e-6:
        a += q*lift_coeff(BALL_R*m/s)*sp/m
    if ang > 0.02:
        side = -math.copysign(1.0, nv)*(n - nv*e)
        a += q*side_coeff(re, ang, c.roughness)*side/math.sqrt(side @ side)
    return a


def bounce(v, w, pitch, e=None, slope=None):
    """Rigid-ball impulse on a pitch whose crater tilts the surface back slightly."""
    e0, mu, sl, _ = PITCH[pitch]
    e, sl = (e0 if e is None else e), (sl if slope is None else slope)
    h = math.hypot(v[0], v[1])
    t = np.array([v[0]/h, v[1]/h, 0])
    sl *= min(1.0, h/30)                            # shallower crater at lower speed (EST)
    N = np.array([-t[0]*math.sin(sl), -t[1]*math.sin(sl), math.cos(sl)])
    vn = float(v @ N)
    r = -BALL_R*N
    slip = v + np.cross(w, r)
    slip = slip - (slip @ N)*N
    s = math.sqrt(slip @ slip)
    Jn = BALL_M*(1 + e)*abs(vn)
    J = -slip/s*min(mu*Jn, 2/7*BALL_M*s) if s > 1e-9 else np.zeros(3)
    return v + (Jn*N + J)/BALL_M, w + np.cross(r, J)/INERTIA


def _rot(n, w, dt):
    a = math.sqrt(w @ w)*dt
    if a < 1e-9:
        return n
    k = w/math.sqrt(w @ w)
    return n*math.cos(a) + np.cross(k, n)*math.sin(a) + k*(k @ n)*(1 - math.cos(a))


@dataclass
class Flight:
    path: np.ndarray             # t, x, y, z
    vel: np.ndarray
    spin: np.ndarray
    bounce: np.ndarray = None
    bounce_t: float = 0.0
    at_stumps: np.ndarray = None
    stumps_t: float = 0.0
    swing: float = 0.0
    turn: float = 0.0
    full_toss: bool = False
    hit: bool = False


def fly(x, v, w, n, c, rng=None, t=0.0, dt=1e-3):
    """Integrates from release to the stumps. rng switches on natural pitch variation."""
    g, rho, nu = np.array([0, 0, -9.81]), c.rho, c.nu
    x, v, w, n = (np.array(a, float) for a in (x, v, w, n))
    x0, v0 = x.copy(), v.copy()
    P, V, W = [[t, *x]], [v.copy()], [w.copy()]
    f = Flight(None, None, None)
    landed = False
    for _ in range(4000):
        a1 = g + aero_acc(v, w, n, c, rho, nu)
        vm, nm = v + a1*dt/2, _rot(n, w, dt/2)
        a2 = g + aero_acc(vm, w, nm, c, rho, nu)
        xn, vn = x + vm*dt, v + a2*dt
        n = _rot(n, w, dt)
        h = dt
        if xn[2] < BALL_R and vn[2] < 0:             # land exactly on the surface
            k = (x[2] - BALL_R)/max(1e-9, x[2] - xn[2])
            xn, vn, h = x + (xn - x)*k, v + (vn - v)*k, dt*k
            e, _, sl, kick = PITCH[c.pitch]
            if rng is not None:
                e *= 1 + rng.normal(0, .05)          # measured scatter 3-8 % between bounces
                sl *= 1 + rng.normal(0, .12)         # EST
            b = bounce(vn, w, c.pitch, e, sl)
            if rng is not None and abs(n[2]) < .35:  # landed on the seam: it can jag either way (EST)
                d = math.radians(rng.normal(0, kick)*(1 - .5*c.roughness))
                vv = b[0]
                b = (np.array([vv[0]*math.cos(d) - vv[1]*math.sin(d), vv[0]*math.sin(d) + vv[1]*math.cos(d), vv[2]]), b[1])
            if not landed:
                landed, f.bounce, f.bounce_t = True, xn.copy(), t + h
                ang = lambda u: math.degrees(math.atan2(u[1], u[0]))
                f.turn = ang(b[0]) - ang(vn)
                f.swing = xn[1] - (x0[1] + v0[1]*(xn[0] - x0[0])/v0[0])
            vn, w = b
        x, v, t = xn, vn, t + h
        P.append([t, *x]); V.append(v.copy()); W.append(w.copy())
        if x[0] >= STUMPS_X - BALL_R - .018 or v[0] < 3 or abs(x[1]) > 8:
            break
    f.at_stumps, f.stumps_t = x.copy(), t
    if not landed:
        f.full_toss = True
        z = x[2] - BALL_R
        tt = (v[2] + math.sqrt(max(0, v[2]**2 + 19.62*z)))/9.81
        f.bounce = x + tt*v                          # where it would have pitched
        f.bounce[2] = BALL_R
        f.swing = x[1] - (x0[1] + v0[1]*(x[0] - x0[0])/v0[0])
    f.hit = abs(x[1]) < STUMP_HALF_W + BALL_R and x[2] < STUMP_H + BALL_R
    f.path, f.vel, f.spin = np.array(P), np.array(V), np.array(W)
    return f
