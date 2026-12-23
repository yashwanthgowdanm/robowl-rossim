// Draws the robot with three.js from the geometry MuJoCo reports, and plays back a simulated ball.
import * as THREE from "three";
import { OrbitControls } from "../lib/OrbitControls.js";

const PITCH_COL = { green: 0x85975a, hard: 0xbda377, dust: 0xb88a5e };
const MAT = { shell: [0.5, 0.1], accent: [0.5, 0.1], joint: [0.45, 0.3], steel: [0.3, 0.8], pad: [0.8, 0], leather: [0.35, 0], stitch: [0.7, 0], wood: [0.6, 0], line: [0.9, 0], strip: [0.95, 0] };
const q2t = (q, o = new THREE.Quaternion()) => o.set(q[1], q[2], q[3], q[0]);

function grassTexture() {
  const c = document.createElement("canvas"); c.width = c.height = 256; const x = c.getContext("2d");
  for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) { x.fillStyle = (i + j) % 2 ? "#3e6a34" : "#467739"; x.fillRect(i*128, j*128, 128, 128); }
  for (let k = 0; k < 2200; k++) { x.fillStyle = `rgba(30,60,25,${Math.random()*.25})`; x.fillRect(Math.random()*256, Math.random()*256, 2, 2); }
  const t = new THREE.CanvasTexture(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(30, 30); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8;
  return t;
}
function skyTexture() {
  const c = document.createElement("canvas"); c.width = 2; c.height = 256; const x = c.getContext("2d"), g = x.createLinearGradient(0, 0, 0, 256);
  g.addColorStop(0, "#4d7fb3"); g.addColorStop(.62, "#bcd3e6"); g.addColorStop(1, "#dfe8ee");
  x.fillStyle = g; x.fillRect(0, 0, 2, 256);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; return t;
}

export class View {
  constructor(canvas) {
    const r = this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    r.setPixelRatio(Math.min(2, devicePixelRatio)); r.shadowMap.enabled = true; r.shadowMap.type = THREE.PCFShadowMap;
    r.toneMapping = THREE.ACESFilmicToneMapping; r.toneMappingExposure = 1.05;
    const s = this.scene = new THREE.Scene();
    s.background = skyTexture();
    s.fog = new THREE.Fog(0xcfdde8, 40, 120);
    this.camera = new THREE.PerspectiveCamera(40, 1, 0.01, 300); this.camera.up.set(0, 0, 1);
    this.controls = new OrbitControls(this.camera, canvas); this.controls.enableDamping = true; this.controls.target.set(0, 0, 1.2);
    this.controls.addEventListener("start", () => { if (this.mode !== "free") this.setMode("free"); });
    s.add(new THREE.HemisphereLight(0xdfeaf5, 0x4a5a3a, 1.2));
    const sun = this.sun = new THREE.DirectionalLight(0xfff3e0, 2.4);
    sun.position.set(-7, -9, 16); sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048);
    Object.assign(sun.shadow.camera, { left: -3, right: 3, top: 3, bottom: -3, near: 1, far: 40 }); sun.shadow.bias = -0.0004; sun.shadow.normalBias = 0.01;
    s.add(sun, sun.target);
    const ground = new THREE.Mesh(new THREE.PlaneGeometry(240, 240), new THREE.MeshStandardMaterial({ map: grassTexture(), roughness: 1 }));
    ground.receiveShadow = true; s.add(ground);
    this.bodies = []; this.mode = "broadcast"; this.trail = null; this.ring = null; this.clip = null; this.time = 0;
    this.screenTex = new THREE.TextureLoader().load("assets/screen.jpg", t => t.colorSpace = THREE.SRGBColorSpace);
    this._q = new THREE.Quaternion(); this._v = new THREE.Vector3();
    new ResizeObserver(() => this.resize()).observe(canvas);
  }

  resize() {
    const c = this.renderer.domElement, w = c.clientWidth, h = c.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false); this.camera.aspect = w/h; this.camera.updateProjectionMatrix();
  }

  /** Builds three.js objects for every visible MuJoCo geom, grouped by body. */
  setRobot(scene, pitch) {
    for (const b of this.bodies) this.scene.remove(b);
    const names = scene.bodies, cache = this.meshCache ||= {};
    this.bodies = names.map(n => { const g = new THREE.Group(); g.name = n; this.scene.add(g); return g; });
    this.id = Object.fromEntries(names.map((n, i) => [n, i]));
    this.strips = [];
    for (const g of scene.geoms) {
      let geo;
      const [a, b, c] = g.size;
      if (g.type === 2) geo = new THREE.SphereGeometry(a, 24, 16);
      else if (g.type === 3) geo = new THREE.CapsuleGeometry(a, 2*b, 8, 16).rotateX(Math.PI/2);
      else if (g.type === 4) geo = new THREE.SphereGeometry(1, 24, 16).scale(a, b, c);
      else if (g.type === 5) geo = new THREE.CylinderGeometry(a, a, 2*b, 28).rotateX(Math.PI/2);
      else if (g.type === 6) geo = new THREE.BoxGeometry(2*a, 2*b, 2*c);
      else if (g.type === 7) {
        const m = scene.meshes[g.mesh] || cache[g.mesh];
        if (scene.meshes[g.mesh]) cache[g.mesh] = m;
        geo = new THREE.BufferGeometry();
        geo.setAttribute("position", new THREE.BufferAttribute(m.v, 3)); geo.setIndex(new THREE.BufferAttribute(m.f, 1));
        if (g.mat === "screen") {                                    // the touchscreen on the robot's back
          const p = m.v, uv = new Float32Array(p.length/3*2);
          for (let i = 0; i < p.length/3; i++) { uv[2*i] = (p[3*i + 1] + .11)/.22; uv[2*i + 1] = (p[3*i + 2] + .14)/.28; }
          geo.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
        }
        geo = geo.toNonIndexed(); geo.computeVertexNormals();
      } else continue;
      const [ro, me] = MAT[g.mat] || [0.6, 0];
      const col = new THREE.Color().setRGB(...g.rgba.slice(0, 3), THREE.SRGBColorSpace);
      const mat = g.mat === "screen" ? new THREE.MeshBasicMaterial({ map: this.screenTex })
        : new THREE.MeshStandardMaterial({ color: col, roughness: ro, metalness: me, transparent: g.rgba[3] < 1, opacity: g.rgba[3] });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.set(...g.pos); q2t(g.quat, mesh.quaternion);
      const big = g.type === 6 && a > 5;                             // the pitch strip
      mesh.castShadow = !big && g.mat !== "line"; mesh.receiveShadow = true;
      if (g.mat === "strip") this.strips.push(mat);
      this.bodies[g.body].add(mesh);
    }
    this.setPitch(pitch);
    this.ball = this.bodies[this.id.ball];
    this.stumps = [0, 1, 2].map(i => this.bodies[this.id[`stump${i}`]]).concat([0, 1].map(i => this.bodies[this.id[`bail${i}`]]));
    this.stumpHome = this.stumps.map(s => ({ p: s.position.clone(), q: s.quaternion.clone() }));
  }

  setPitch(p) { for (const m of this.strips) m.color.set(PITCH_COL[p]); }

  pose(frame, nb) {
    for (let i = 0; i < nb; i++) {
      const b = this.bodies[i];
      b.position.set(frame[3*i], frame[3*i + 1], frame[3*i + 2]);
      this._q.set(frame[3*nb + 4*i + 1], frame[3*nb + 4*i + 2], frame[3*nb + 4*i + 3], frame[3*nb + 4*i]);
      b.quaternion.copy(this._q);
    }
  }

  /** A simulated ball to play back. */
  setClip(r, frames, nb) {
    const n = r.times.length, fl = r.flight, P = fl.path;
    this.clip = { r, frames, nb, n, fl, t0: r.times[0], tEnd: fl.stumps_t + 0.9, lastFrame: frames.subarray((n - 1)*7*nb, n*7*nb) };
    if (this.trail) { this.scene.remove(this.trail); this.trail.geometry.dispose(); }
    if (this.ring) this.scene.remove(this.ring);
    const keep = [], times = [];
    for (const p of P) {                                              // every ~4 cm along the path, no repeated points
      const l = keep[keep.length - 1];
      if (!l || Math.hypot(p[1] - l.x, p[2] - l.y, p[3] - l.z) > 0.04) { keep.push(new THREE.Vector3(p[1], p[2], p[3])); times.push(p[0]); }
    }
    const tube = new THREE.TubeGeometry(new THREE.CatmullRomCurve3(keep, false, "centripetal"), keep.length - 1, 0.012, 6, false);
    this.trail = new THREE.Mesh(tube, new THREE.MeshBasicMaterial({ color: 0xffb347 }));
    this.trail.userData = { times };
    tube.setDrawRange(0, 0); this.scene.add(this.trail);
    if (!fl.full_toss) {
      this.ring = new THREE.Mesh(new THREE.RingGeometry(0.07, 0.1, 40), new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: .9 }));
      this.ring.position.set(fl.bounce[0], fl.bounce[1], 0.006); this.ring.visible = false; this.scene.add(this.ring);
    }
    this.stumps.forEach((s, i) => { s.position.copy(this.stumpHome[i].p); s.quaternion.copy(this.stumpHome[i].q); });
  }

  /** Shows the scene at simulation time t. */
  at(t) {
    const c = this.clip; if (!c) return;
    this.time = t;
    const T = c.r.times;
    let i = Math.min(c.n - 1, Math.max(0, Math.round((t - c.t0)/((T[c.n - 1] - c.t0)/(c.n - 1)))));
    this.pose(c.frames.subarray(i*7*c.nb, (i + 1)*7*c.nb), c.nb);
    const P = c.fl.path;
    if (t > T[c.n - 1] && t >= P[0][0]) {                              // after the recorded swing: ball from the flight model
      let k = 1; while (k < P.length - 1 && P[k][0] < t) k++;
      const a = Math.min(1, Math.max(0, (t - P[k-1][0])/Math.max(1e-9, P[k][0] - P[k-1][0])));
      this.ball.position.set(...[1, 2, 3].map(j => P[k-1][j]*(1 - a) + P[k][j]*a));
      const w = c.fl.spin[k], wm = Math.hypot(...w), dt = Math.max(0, Math.min(.01, t - (this._lt ?? t)));
      this._spin ||= new THREE.Quaternion().copy(this.ball.quaternion);
      if (wm > 0 && dt > 0) this._spin.premultiply(this._q.setFromAxisAngle(this._v.set(w[0]/wm, w[1]/wm, w[2]/wm), wm*dt));
      this.ball.quaternion.copy(this._spin);
    } else this._spin = null;
    this._lt = t;
    const tr = this.trail.userData;
    let s = 0; while (s < tr.times.length && tr.times[s] <= t) s++;
    this.trail.geometry.setDrawRange(0, Math.max(0, s - 1)*6*6);
    if (this.ring) this.ring.visible = t > c.fl.bounce_t;
    if (c.fl.hit) this.knock(t - c.fl.stumps_t);
  }

  knock(dt) {                                                           // stumps and bails fly when hit
    this.stumps.forEach((s, i) => {
      const h = this.stumpHome[i];
      s.position.copy(h.p); s.quaternion.copy(h.q);
      if (dt <= 0) return;
      const u = Math.min(dt, .8);
      if (i < 3) {
        const lean = Math.min(1.1, (2.2 - .5*i)*u*(1 + .5*Math.abs(i - 1)));
        s.quaternion.multiply(this._q.setFromAxisAngle(this._v.set(0.2*(i - 1), 1, 0).normalize(), lean));
      } else {
        const vy = i === 3 ? -1.2 : 1.3;
        s.position.set(h.p.x + 3.2*u, h.p.y + vy*u, Math.max(.01, h.p.z + 2.4*u - 4.9*u*u));
        s.quaternion.multiply(this._q.setFromAxisAngle(this._v.set(1, .3, .2).normalize(), 9*u));
      }
    });
  }

  setMode(m) { this.mode = m; this._snap = true; this.onMode?.(m); if (m === "free") this.zoom(40); }

  zoom(f) { if (Math.abs(this.camera.fov - f) > .01) { this.camera.fov = f; this.camera.updateProjectionMatrix(); } }

  /** Moves the camera for the chosen view. */
  frameCamera(side) {
    const c = this.camera, ctl = this.controls, s = side === "left" ? 1 : -1, clip = this.clip;
    const flying = clip && this.time > clip.r.t_release ? Math.min(1, Math.max(0, (this.ball.position.x - 1)/15)) : 0;
    let p, l, fov = 40;
    if (this.mode === "broadcast") { p = [-5.2, 0.7*s, 2.9]; l = [8 + 10*flying, 0, 1.1 - .5*flying]; fov = 40 - 22*flying; }
    else if (this.mode === "side") { p = [9.4, 19*s, 2.6]; l = [9.4, 0, 1.0]; fov = 52; }
    else if (this.mode === "batter") { p = [21.6, 0.25, 1.3]; l = [0, 0, 1.7]; fov = 30; }
    else if (this.mode === "hand" && this.handBody) {
      const h = this.handBody.position; l = [h.x + .03, h.y, h.z + .06]; p = [h.x + 1.0, h.y + 0.9*s, h.z + 0.2]; fov = 32;
    } else return;
    const k = this._snap ? 1 : this.mode === "hand" ? 0.35 : 0.15;
    this._snap = false;
    c.position.lerp(this._v.set(...p), k); ctl.target.lerp(new THREE.Vector3(...l), k);
    this.zoom(c.fov + (fov - c.fov)*k);
  }

  render() {
    if (this.mode !== "free") this.frameCamera(this.side);
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}
