// Deliveries, plain-English orders, and the learned policy. Ports of robowl/deliveries.py, commands.py and rl.py.
import { solve3 } from "./mpc.js";
import { Conditions, fly } from "./physics.js";
import { STUMPS_X } from "./model.js";

export const RAD = Math.PI/180;

export function rng(seed) {                     // seeded normal samples (mulberry32 + Box-Muller)
  let s = seed >>> 0;
  const u = () => { s = (s + 0x6D2B79F5) >>> 0; let t = s; t = Math.imul(t ^ t >>> 15, t | 1); t ^= t + Math.imul(t ^ t >>> 7, t | 61); return ((t ^ t >>> 14) >>> 0)/4294967296; };
  return () => Math.sqrt(-2*Math.log(u() + 1e-12))*Math.cos(2*Math.PI*u());
}

const NAMES = [
  ["reverse swing", /reverse/], ["outswinger", /out\s*-?\s*swing/], ["inswinger", /in\s*-?\s*swing/],
  ["off-cutter", /off\s*-?\s*cut/], ["leg-cutter", /leg\s*-?\s*cut/], ["off-break", /off\s*-?\s*(break|spin)/],
  ["leg-break", /leg\s*-?\s*(break|spin)/], ["bouncer", /bouncer|short ball/], ["yorker", /yorker/],
  ["seam-up", /seam|straight|stock|fast ball|pace/],
];
const LENGTHS = [["yorker", 1.0], ["full", 3.5], ["good length", 6.0], ["back of a length", 7.5], ["short", 9.5]];

/** "outswinger at 108 on off stump, green pitch, left arm" -> {delivery, cond, arm}. Throws if no delivery is named. */
export function parse(D, text) {
  let t = text.toLowerCase();
  const name = (NAMES.find(([, rx]) => rx.test(t)) || [])[0];
  if (!name) throw Error(`No delivery recognised. Try one of: ${Object.keys(D.repertoire).join(", ")}`);
  const d = { ...D.repertoire[name] };
  let m = t.match(/\b(left|right)[- ]?(?:arm|hand|handed)?\b(?!\s*stump)/);
  const arm = m ? m[1] : null;
  m = t.match(/(?:height|release\w*(?: at)?|from)\s*(?:of |at )?(\d\.\d+|\d)\s*m?/);
  if (m) { d.height = +m[1]; t = t.slice(0, m.index) + t.slice(m.index + m[0].length); }
  m = t.match(/(\d{2,3}(?:\.\d+)?)\s*(mph|miles)?/);
  if (m) d.speed = +m[1]*(m[2] ? 1.609 : 1);
  for (const [k, L] of LENGTHS) if (new RegExp(`\\b${k}\\b`).test(t) && !(k === "short" && name === "bouncer")) { d.length = L; break; }
  if (/outside off/.test(t)) d.line = 0.30;
  else if (/off[- ]stump/.test(t)) d.line = 0.095;
  else if (/leg[- ]stump/.test(t)) d.line = -0.095;
  else if (/middle[- ]stump|at the stumps/.test(t)) d.line = 0;
  if (/\b(old|worn|rough|scuffed)\b/.test(t)) d.roughness = 0.95;
  else if (/\bnew ball\b/.test(t)) d.roughness = 0.05;
  const pitch = /\bgreen/.test(t) ? "green" : /\b(dust|dry|turning|crack)/.test(t) ? "dust" : "hard";
  const cond = new Conditions({ pitch, roughness: d.roughness, humidity: /\bhumid|\bmuggy/.test(t) ? 0.9 : 0.5 });
  return { delivery: d, cond, arm };
}

/** Keeps an order inside what the arm can do. */
export function limit(D, d) {
  const notes = [], L = D.limits, kind = D.kind[d.name] || "pace";
  for (const [k, unit] of [["speed", "km/h"], ["length", "m"], ["line", "m"], ["height", "m"]]) {
    const [lo, hi] = k === "speed" ? L.speed[kind] : L[k], w = Math.min(hi, Math.max(lo, d[k]));
    if (Math.abs(w - d[k]) > 1e-9) { notes.push(`${k} limited to ${+w.toFixed(2)} ${unit}`); d[k] = w; }
  }
  return notes;
}

const feats = (a, h) => [1, a[0], a[1], a[2], h, a[1]*a[1], a[0]*a[1]];
const predict = (W, a, h) => W.map(row => row.reduce((s, w, i) => s + w*feats(a, h)[i], 0));
function jac(W, a) {
  return W.map(r => [r[1] + r[6]*a[1], r[2] + 2*r[5]*a[1] + r[6]*a[0], r[3]]);
}

/** The learned policy: the action whose predicted outcome is the target. */
export function act(D, W, want, h) {
  const S = D.sigma;
  let a = [0, 0, 0];
  for (let it = 0; it < 25; it++) {
    const p = predict(W, a, h), e = want.map((w, i) => (w - p[i])/S[i]);
    const J = jac(W, a);
    if (Math.abs(J[1][1]) < .25) J[1][1] = .25;
    const Js = J.map((row, i) => row.map((v, j) => v/S[i] + (i === j ? 1e-6 : 0)));
    const st = solve3(Js, e).map(x => Math.min(2, Math.max(-2, x))*.7);
    a = a.map((x, i) => Math.min([6, 9, 5][i], Math.max(-[6, 9, 5][i], x + st[i])));
  }
  return a;
}

export function policyParams(D, d, side) {
  const q = D.policy[`${d.name}|${side}`];
  if (!q) return null;
  const d0 = D.repertoire[d.name];
  const a = act(D, q.W, [d.speed, d.length, d.line], d.height - d0.height);
  const x = q.base.map((b, i) => (b + a[i])*D.scale[i]);
  return { omega: x[0], release: x[1], yaw: x[2], axis: q.axis, W: q.W, a };
}

/** The skill was learned on a hard pitch in calm air: think the ball through in today's conditions and turn to cancel the difference. */
export function allowForConditions(D, d, side, p, c) {
  const nom = D.nominal[`${d.name}|${side}`];
  if (!nom) return p;
  const base = new Conditions({ roughness: c.roughness });
  const a = fly(nom.x, nom.v, nom.w, nom.n, base), b = fly(nom.x, nom.v, nom.w, nom.n, c);
  return { ...p, yaw: p.yaw - (b.at_stumps[1] - a.at_stumps[1])/(STUMPS_X - nom.x[0]) };
}

/** One correction after a practice ball, using what the policy knows about how each knob moves each outcome. */
export function correct(D, p, miss) {
  const J = jac(p.W, p.a);
  if (Math.abs(J[1][1]) < .25) J[1][1] = .25;
  const st = solve3(J, miss.map(x => -x)).map((x, i) => Math.min(3, Math.max(-3, x))*D.scale[i]);
  return { ...p, omega: p.omega + st[0], release: p.release + st[1], yaw: p.yaw + st[2] };
}
