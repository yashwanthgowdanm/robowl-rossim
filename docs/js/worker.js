// Runs the MuJoCo simulation off the page's main thread.
import load from "../lib/mujoco.js";
import { Body, buildXml } from "./model.js";
import { Conditions } from "./physics.js";
import { allowForConditions, correct, limit, policyParams, RAD } from "./robot.js";
import { bowl, plan } from "./sim.js";

let mj, D, vfs, model = null, data = null, key = "";
const post = (type, x = {}, tr = []) => postMessage({ type, ...x }, tr);

async function init() {
  const [m, json, bin] = await Promise.all([load(), fetch("../data/robowl.json").then(r => r.json()), fetch("../data/meshes.bin").then(r => r.arrayBuffer())]);
  mj = m; D = json; vfs = new mj.MjVFS();
  for (const [name, off, len] of D.meshes) vfs.addBuffer(name, new Uint8Array(bin, off, len));
  post("ready", { repertoire: D.repertoire, kind: D.kind, limits: D.limits });
}

function useBody(b) {
  const k = `${b.height}|${b.mass}|${b.side}`;
  if (k === key) return false;
  data?.delete(); model?.delete();
  model = mj.MjModel.from_xml_string(buildXml(D, b), vfs); data = new mj.MjData(model); key = k;
  return true;
}

function restPose(b) {
  const d = D.repertoire["seam-up"], p = policyParams(D, d, b.side);
  const { ref, off } = plan(d, p, b);
  mj.mj_resetData(model, data);
  const q = data.qpos, adr = j => model.jnt_qposadr[mj.mj_name2id(model, 3, j)];
  D.arm.forEach((j, i) => q[adr(j)] = ref(0)[i][0]); D.off.forEach((j, i) => q[adr(j)] = off(0)[i]);
  q[model.jnt_qposadr[mj.mj_name2id(model, 3, "ball")] + 2] = -1;            // ball out of sight until it is bowled
  mj.mj_forward(model, data);
  const nb = model.nbody, f = new Float32Array(7*nb); f.set(data.xpos, 0); f.set(data.xquat, 3*nb);
  return f;
}

function geometry() {
  const m = model, geoms = [], meshes = {}, name = (t, i) => mj.mj_id2name(m, t, i) || "";
  for (let i = 0; i < m.ngeom; i++) {
    const type = m.geom_type[i];
    if (m.geom_group[i] !== 0 || type === 0) continue;                         // visible geoms; the ground is drawn by the page
    const mat = m.geom_matid[i], g = Array.from(m.geom_rgba.subarray(4*i, 4*i + 4));
    const dflt = Math.abs(g[0] - .5) + Math.abs(g[1] - .5) + Math.abs(g[2] - .5) < 1e-6;
    const rgba = mat >= 0 && dflt ? Array.from(m.mat_rgba.subarray(4*mat, 4*mat + 4)) : g;
    if (rgba[3] === 0) continue;
    const mesh = m.geom_dataid[i];
    if (type === 7 && !(mesh in meshes)) {
      const va = m.mesh_vertadr[mesh], vn = m.mesh_vertnum[mesh], fa = m.mesh_faceadr[mesh], fn = m.mesh_facenum[mesh];
      meshes[mesh] = { v: Float32Array.from(m.mesh_vert.subarray(3*va, 3*(va + vn))), f: Uint32Array.from(m.mesh_face.subarray(3*fa, 3*(fa + fn))) };
    }
    geoms.push({ type, mesh, body: m.geom_bodyid[i], size: Array.from(m.geom_size.subarray(3*i, 3*i + 3)), pos: Array.from(m.geom_pos.subarray(3*i, 3*i + 3)),
                 quat: Array.from(m.geom_quat.subarray(4*i, 4*i + 4)), rgba, mat: mat >= 0 ? name(14, mat) : "", name: name(5, i) });
  }
  const bodies = Array.from({ length: m.nbody }, (_, i) => name(1, i));
  return { geoms, meshes, bodies };
}

function run(o, onProgress) {
  const b = new Body(o.body.height, o.body.mass, o.body.side), d = { ...o.delivery };
  const notes = limit(D, d), c = new Conditions(o.cond);
  d.roughness = c.roughness;
  let p = policyParams(D, d, b.side);
  if (!p) throw Error("This delivery has not been learned yet");
  p = allowForConditions(D, d, b.side, p, c);
  const real = o.realism > 0 ? { level: o.realism, seed: o.seed } : null;
  const standard = Math.abs(b.height - 1.75) < 1e-6 && Math.abs(b.mass - 75) < 1e-6;
  if (!standard) {                                                // a new body: practise first, as a person would
    notes.push("practised for this body size first");
    for (let k = 1; k <= 3; k++) {
      onProgress(`Practising for this body size, ball ${k} of 3`);
      const r = bowl(mj, model, data, D, d, p, c, b, real && { ...real, seed: real.seed + 7919*k }, { record: false });
      if (!r.ok) break;
      const miss = [r.speed - d.speed, r.length - d.length, r.line - d.line];
      if (Math.abs(miss[0]) < 1 && Math.abs(miss[1]) < .25 && Math.abs(miss[2]) < .04) break;
      p = correct(D, p, miss);
    }
  }
  onProgress("Bowling");
  const t0 = performance.now();
  const r = bowl(mj, model, data, D, d, p, c, b, real);
  r.compute_ms = performance.now() - t0;
  r.notes = notes; r.delivery = d; r.params = { omega: p.omega, release: p.release/RAD, yaw: p.yaw/RAD };
  return r;
}

onmessage = async ({ data: msg }) => {
  try {
    if (msg.type === "init") return await init();
    if (msg.type === "body") {
      const b = new Body(msg.body.height, msg.body.mass, msg.body.side);
      const changed = useBody(b), rest = restPose(b);
      return post("scene", { scene: changed || msg.force ? geometry() : null, rest, nbody: model.nbody }, [rest.buffer]);
    }
    if (msg.type === "bowl") {
      useBody(new Body(msg.order.body.height, msg.order.body.mass, msg.order.body.side));
      const r = run(msg.order, text => post("progress", { text }));
      const frames = r.frames || []; delete r.frames;
      const flat = new Float32Array(frames.length*(frames[0]?.length || 0));
      frames.forEach((f, i) => flat.set(f, i*f.length));
      return post("result", { result: r, frames: flat }, [flat.buffer]);
    }
  } catch (e) {
    post("error", { message: e.message || String(e) });
  }
};
post("loaded");
