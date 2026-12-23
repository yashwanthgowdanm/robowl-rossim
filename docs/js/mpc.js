// Model predictive control with motor limits. A port of robowl/mpc.py; the matrices come from web/export.py.
export class MPC {
  constructor(m, n) {
    this.N = m.N; this.n = n; this.F = m.F; this.Hi = m.Hi; this.G = m.G; this.H = m.H; this.r = m.r; this.Hnorm = m.Hnorm;
    this.limited = 0;
  }
  /** M: n*n (row major), h, q, v: n, refs: [N][n][3], lim: n. Returns the torque to apply now. */
  solve(M, h, q, v, refs, lim) {
    const { N, n, F, Hi, G, r } = this;
    const D = Array.from({ length: 2*N }, (_, k) => {           // reference minus free response
      const row = new Float64Array(n), f0 = F[k][0], f1 = F[k][1], ki = k >> 1, odd = k & 1;
      for (let j = 0; j < n; j++) row[j] = refs[ki][j][odd] - (f0*q[j] + f1*v[j]);
      return row;
    });
    const g = Array.from({ length: N }, (_, i) => {
      const row = new Float64Array(n), Gi = G[i];
      for (let k = 0; k < 2*N; k++) { const c = Gi[k]; if (c) for (let j = 0; j < n; j++) row[j] += c*D[k][j]; }
      for (let j = 0; j < n; j++) row[j] += r*refs[i][j][2];
      return row;
    });
    const a = matmul(Hi, g, N, n);
    const tau = a.map(row => { const t = mulM(row, M, n); for (let j = 0; j < n; j++) t[j] += h[j]; return t; });
    if (tau.every(t => t.every((x, j) => Math.abs(x) <= lim[j]))) return tau[0];
    this.limited++;
    const Mi = inv(M, n), wt = new Float64Array(n);
    for (let j = 0; j < n; j++) wt[j] = 1/Math.max(Mi[j*n + j], 1e-9)**2;
    const A = new Float64Array(n*n);                              // (Mi * wt) @ Mi
    for (let i = 0; i < n; i++) for (let k = 0; k < n; k++) { const c = Mi[i*n + k]*wt[k]; for (let j = 0; j < n; j++) A[i*n + j] += c*Mi[k*n + j]; }
    const L = this.Hnorm*specNorm(A, n);
    const clip = t => t.map(row => row.map((x, j) => Math.min(lim[j], Math.max(-lim[j], x))));
    let x = clip(tau), y = x, tt = 1;
    for (let it = 0; it < 60; it++) {
      const ym = y.map(row => mulM(row.map((v_, j) => v_ - h[j]), Mi, n));
      const Hy = matmul(this.H, ym, N, n);
      const grad = Hy.map((row, i) => mulM(row.map((v_, j) => (v_ - g[i][j])*wt[j]), Mi, n));
      const xn = clip(y.map((row, i) => row.map((v_, j) => v_ - grad[i][j]/L)));
      const tn = (1 + Math.sqrt(1 + 4*tt*tt))/2;
      y = xn.map((row, i) => row.map((v_, j) => v_ + (tt - 1)/tn*(v_ - x[i][j])));
      x = xn; tt = tn;
    }
    return x[0];
  }
}

function matmul(A, B, N, n) {           // A: N x N (arrays), B: N rows of n
  return A.map(Ai => { const row = new Float64Array(n); for (let k = 0; k < N; k++) { const c = Ai[k]; if (c) for (let j = 0; j < n; j++) row[j] += c*B[k][j]; } return row; });
}
function mulM(x, M, n) {                // row vector x (n) times M (n*n row major)
  const out = new Float64Array(n);
  for (let k = 0; k < n; k++) { const c = x[k]; if (c) for (let j = 0; j < n; j++) out[j] += c*M[k*n + j]; }
  return out;
}
export function inv(M, n) {
  const A = Float64Array.from(M), I = new Float64Array(n*n);
  for (let i = 0; i < n; i++) I[i*n + i] = 1;
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(A[r*n + c]) > Math.abs(A[p*n + c])) p = r;
    if (p !== c) for (let j = 0; j < n; j++) { [A[c*n + j], A[p*n + j]] = [A[p*n + j], A[c*n + j]]; [I[c*n + j], I[p*n + j]] = [I[p*n + j], I[c*n + j]]; }
    const d = A[c*n + c];
    for (let j = 0; j < n; j++) { A[c*n + j] /= d; I[c*n + j] /= d; }
    for (let r = 0; r < n; r++) if (r !== c) { const f = A[r*n + c]; if (f) for (let j = 0; j < n; j++) { A[r*n + j] -= f*A[c*n + j]; I[r*n + j] -= f*I[c*n + j]; } }
  }
  return I;
}
export function solve3(J, e) {           // 3x3 solve (arrays of rows)
  const M = Float64Array.from(J.flat()), Mi = inv(M, 3);
  return [0, 1, 2].map(i => Mi[i*3]*e[0] + Mi[i*3 + 1]*e[1] + Mi[i*3 + 2]*e[2]);
}
function specNorm(A, n) {               // largest singular value, by power iteration on A'A
  let x = new Float64Array(n).fill(1), s = 0;
  for (let it = 0; it < 60; it++) {
    const y = new Float64Array(n), z = new Float64Array(n);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) y[i] += A[i*n + j]*x[j];
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) z[j] += A[i*n + j]*y[i];
    const m = Math.hypot(...z); if (!m) return 0;
    s = Math.sqrt(m); x = z.map(v => v/m);
  }
  return s;
}
