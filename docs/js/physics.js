// Ball flight and bounce. A port of robowl/physics.py; tests/test_web.py checks the two agree.
import { BALL_R, BALL_M, STUMPS_X, STUMP_H, STUMP_HALF_W } from "./model.js";

const AREA = Math.PI*BALL_R*BALL_R, INERTIA = 0.4*BALL_M*BALL_R*BALL_R, DEG = 180/Math.PI;
export const PITCH = { green: [0.38, 0.36, 0.085, 1.0], hard: [0.40, 0.40, 0.075, 0.5], dust: [0.30, 0.52, 0.070, 0.4] };
const ANG = [0, 10, 15, 30, 50, 70, 90], CS = [0, .27, .36, .31, .27, .12, 0];
const RE = [0, 10, 20, 30, 90], REK = [1.2, 1.15, 1.0, .95, .80];

const interp = (x, X, Y) => {
  if (x <= X[0]) return Y[0];
  for (let i = 1; i < X.length; i++) if (x <= X[i]) return Y[i-1] + (Y[i] - Y[i-1])*(x - X[i-1])/(X[i] - X[i-1]);
  return Y[Y.length - 1];
};
const dot = (a, b) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
const cross = (a, b) => [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]];
const add = (a, b, k = 1) => [a[0] + k*b[0], a[1] + k*b[1], a[2] + k*b[2]];
const mul = (a, k) => [a[0]*k, a[1]*k, a[2]*k];
const norm = a => Math.sqrt(dot(a, a));

export class Conditions {
  constructor(o = {}) {
    Object.assign(this, { pitch: "hard", roughness: 0.1, temp_c: 25, humidity: 0.5, altitude: 0, wind_x: 0, wind_y: 0 }, o);
  }
  get rho() {
    const T = this.temp_c + 273.15, P = 101325*(1 - 2.25577e-5*this.altitude)**5.25588;
    const pv = this.humidity*611.2*Math.exp(17.67*this.temp_c/(this.temp_c + 243.5));
    return (P - pv)/(287.05*T) + pv/(461.5*T);
  }
  get nu() { const T = this.temp_c + 273.15; return 1.458e-6*T**1.5/(T + 110.4)/this.rho; }
}

export function sideCoeff(re, ang, wear) {
  const conv = interp(ang, ANG, CS)*0.9*(1 - 0.4*wear);
  const rev = -(0.08 + 0.12*wear)*Math.min(1, ang/10);
  const sw = (2.0e5 - 0.82e5*wear)*interp(ang, RE, REK);
  const k = 0.5*(1 + Math.tanh((re - sw)/0.10e5));
  const onset = Math.min(1, Math.max(0, (re - 0.35e5)/0.35e5));
  return onset*(conv*(1 - k) + rev*k);
}
const liftCoeff = S => S/(0.30 + 2.38*S);
const dragCoeff = (re, ang, wear) => 0.43 - 0.03*Math.min(1, ang/70) - 0.10*0.5*(1 + Math.tanh((re - 2.0e5 + 0.4e5*wear)/0.2e5));

export function aeroAcc(v, w, n, c, rho, nu) {
  const u = [v[0] - c.wind_x, v[1] - c.wind_y, v[2]], s = norm(u);
  if (s < 1) return [0, 0, 0];
  const e = mul(u, 1/s), q = 0.5*rho*AREA*s*s/BALL_M, re = s*2*BALL_R/nu;
  const nv = dot(n, e), ang = Math.asin(Math.min(1, Math.abs(nv)))*DEG;
  let a = mul(e, -dragCoeff(re, ang, c.roughness)*q);
  const sp = cross(w, e), m = norm(sp);
  if (m > 1e-6) a = add(a, sp, q*liftCoeff(BALL_R*m/s)/m);
  if (ang > 0.02) {
    const side = mul(add(n, e, -nv), -Math.sign(nv) || -1);
    a = add(a, side, q*sideCoeff(re, ang, c.roughness)/norm(side));
  }
  return a;
}

export function bounce(v, w, pitch, e, sl) {
  const [e0, mu, sl0] = PITCH[pitch];
  e = e ?? e0; sl = sl ?? sl0;
  const h = Math.hypot(v[0], v[1]), t = [v[0]/h, v[1]/h, 0];
  sl *= Math.min(1, h/30);
  const N = [-t[0]*Math.sin(sl), -t[1]*Math.sin(sl), Math.cos(sl)];
  const vn = dot(v, N), r = mul(N, -BALL_R);
  let slip = add(v, cross(w, r)); slip = add(slip, N, -dot(slip, N));
  const s = norm(slip), Jn = BALL_M*(1 + e)*Math.abs(vn);
  const J = s > 1e-9 ? mul(slip, -Math.min(mu*Jn, 2/7*BALL_M*s)/s) : [0, 0, 0];
  return [add(v, add(mul(N, Jn), J), 1/BALL_M), add(w, cross(r, J), 1/INERTIA)];
}

function rot(n, w, dt) {
  const wm = norm(w), a = wm*dt;
  if (a < 1e-9) return n;
  const k = mul(w, 1/wm), c = Math.cos(a), s = Math.sin(a);
  return add(add(mul(n, c), cross(k, n), s), k, dot(k, n)*(1 - c));
}

/** Integrates from release to the stumps. rng (a function giving N(0,1) samples) switches on natural pitch variation. */
export function fly(x, v, w, n, c, rng = null, t = 0, dt = 1e-3) {
  const g = [0, 0, -9.81], rho = c.rho, nu = c.nu, x0 = [...x], v0 = [...v];
  const P = [[t, ...x]], V = [[...v]], W = [[...w]];
  const f = { full_toss: false, hit: false, swing: 0, turn: 0, bounce: null, bounce_t: 0 };
  let landed = false;
  for (let k = 0; k < 4000; k++) {
    const a1 = add(g, aeroAcc(v, w, n, c, rho, nu));
    const vm = add(v, a1, dt/2), nm = rot(n, w, dt/2);
    const a2 = add(g, aeroAcc(vm, w, nm, c, rho, nu));
    let xn = add(x, vm, dt), vn = add(v, a2, dt), h = dt;
    n = rot(n, w, dt);
    if (xn[2] < BALL_R && vn[2] < 0) {
      const kk = (x[2] - BALL_R)/Math.max(1e-9, x[2] - xn[2]);
      xn = add(x, add(xn, x, -1), kk); vn = add(v, add(vn, v, -1), kk); h = dt*kk;
      let [e, , sl, kick] = PITCH[c.pitch];
      if (rng) { e *= 1 + 0.05*rng(); sl *= 1 + 0.12*rng(); }
      let [bv, bw] = bounce(vn, w, c.pitch, e, sl);
      if (rng && Math.abs(n[2]) < .35) {
        const d = rng()*kick*(1 - .5*c.roughness)/DEG, cs = Math.cos(d), sn = Math.sin(d);
        bv = [bv[0]*cs - bv[1]*sn, bv[0]*sn + bv[1]*cs, bv[2]];
      }
      if (!landed) {
        landed = true; f.bounce = [...xn]; f.bounce_t = t + h;
        f.turn = (Math.atan2(bv[1], bv[0]) - Math.atan2(vn[1], vn[0]))*DEG;
        f.swing = xn[1] - (x0[1] + v0[1]*(xn[0] - x0[0])/v0[0]);
      }
      vn = bv; w = bw;
    }
    x = xn; v = vn; t += h;
    P.push([t, ...x]); V.push([...v]); W.push([...w]);
    if (x[0] >= STUMPS_X - BALL_R - .018 || v[0] < 3 || Math.abs(x[1]) > 8) break;
  }
  f.at_stumps = [...x]; f.stumps_t = t;
  if (!landed) {
    f.full_toss = true;
    const z = x[2] - BALL_R, tt = (v[2] + Math.sqrt(Math.max(0, v[2]**2 + 19.62*z)))/9.81;
    f.bounce = add(x, v, tt); f.bounce[2] = BALL_R;
    f.swing = x[1] - (x0[1] + v0[1]*(x[0] - x0[0])/v0[0]);
  }
  f.hit = Math.abs(x[1]) < STUMP_HALF_W + BALL_R && x[2] < STUMP_H + BALL_R;
  Object.assign(f, { path: P, vel: V, spin: W });
  return f;
}
