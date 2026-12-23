// The page: controls, the simulation worker, playback.
import { View } from "./view.js";
import { parse } from "./robot.js";

const $ = id => document.getElementById(id);
const cap = s => s[0].toUpperCase() + s.slice(1);
const S = { arm: "right", delivery: "outswinger", length: 5, line: 0.1, pitch: "hard", cam: "broadcast" };
let R = null, busy = true, hist = [], clip = null, playing = false, simT = 0, lastFrame = 0;

// ---------- simulation worker ----------
const worker = new Worker("js/worker.js", { type: "module" });
let pending = null;
worker.onmessage = ({ data: m }) => {
  if (m.type === "loaded") return worker.postMessage({ type: "init" });
  if (m.type === "progress") return banner(m.text, "");
  if (m.type === "error") { const p = pending; pending = null; return p ? p.reject(Error(m.message)) : fail(m.message); }
  if (m.type === "ready") { R = m; return start(); }
  if (pending) { const p = pending; pending = null; p.resolve(m); }
};
worker.onerror = e => fail(e.message || "The simulator could not start in this browser.");
const ask = msg => new Promise((resolve, reject) => { pending = { resolve, reject }; worker.postMessage(msg); });

function banner(title, sub) {
  $("banner").hidden = !title;
  if (title) { $("bannerT").textContent = title; $("bannerS").textContent = sub ?? ""; }
}
function fail(t) { banner("Something went wrong", t); $("banner").querySelector(".bar").hidden = true; say(t, 1); }
const say = (t, bad) => { $("msg").textContent = t; $("msg").className = bad ? "bad" : ""; };

// ---------- 3D view ----------
const view = new View($("view"));
view.onMode = m => { S.cam = m; for (const b of $("cams").children) b.setAttribute("aria-pressed", b.dataset.v === m); };
$("cams").onclick = e => { const v = e.target.dataset?.v; if (v) view.setMode(v); };
view.setMode("broadcast");

function body() { return { height: +$("bodyH").value, mass: +$("bodyM").value, side: S.arm }; }
let bodyKey = "";
async function loadBody() {
  const b = body(), k = JSON.stringify(b);
  if (k === bodyKey) return;
  bodyKey = k;
  const m = await ask({ type: "body", body: b });
  if (m.scene) { view.setRobot(m.scene, S.pitch); view.handBody = view.bodies[view.id.b_wrist]; }
  view.side = S.arm; view.clip = null; clip = null; $("play").hidden = true; $("caption").hidden = true;
  if (view.trail) view.trail.visible = false;
  if (view.ring) view.ring.visible = false;
  view.stumps.forEach((s, i) => { s.position.copy(view.stumpHome[i].p); s.quaternion.copy(view.stumpHome[i].q); });
  view.pose(m.rest, m.nbody);
}

async function start() {
  banner("Building the robot", "");
  await loadBody();
  $("balls").innerHTML = Object.values(R.repertoire).map(d => `<button data-v="${d.name}" title="${d.blurb}">${icon(d)}<span>${cap(d.name)}</span></button>`).join("");
  pick("outswinger");
  banner(""); busy = false; $("bowl").disabled = false;
  say("Pick a delivery, tap where it should land, then press Bowl.");
  if (location.hostname.endsWith("github.io")) {
    const user = location.hostname.split(".")[0], repo = location.pathname.split("/")[1];
    if (repo) { $("repo").href = `https://github.com/${user}/${repo}`; $("repo").hidden = false; }
  }
}

// ---------- controls ----------
const fmt = {
  speed: v => v + " km/h", height: v => (+v).toFixed(2) + " m", wear: v => v < .2 ? "New" : v < .55 ? "Worn" : v < .8 ? "Old" : "Very old",
  windY: v => v == 0 ? "Calm" : Math.abs(v) + " m/s " + (v > 0 ? "to off" : "to leg"), windX: v => v == 0 ? "Calm" : Math.abs(v) + " m/s " + (v > 0 ? "behind" : "into"),
  temp: v => v + " °C", humidity: v => Math.round(v*100) + "%", altitude: v => v + " m",
  bodyH: v => (+v).toFixed(2) + " m", bodyM: v => v + " kg",
  realism: v => ({ 0: "Perfect", .5: "Very good", 1: "Good hardware", 1.5: "Average", 2: "Cheap hardware" })[v],
};
function show() {
  for (const k in fmt) $(k + "O").textContent = fmt[k]($(k).value);
  for (const g of ["arm", "pitch"]) for (const b of $(g).children) b.setAttribute("aria-pressed", b.dataset.v === S[g]);
  for (const b of $("balls").children) b.setAttribute("aria-pressed", b.dataset.v === S.delivery);
  draw();
}
function icon(d) {
  const kind = R.kind[d.name] || "pace", a = kind === "pace" ? d.seam : d.palm > 0 ? 60 : -60;
  const spin = d.palm ? `<path d="M${d.palm > 0 ? "8 40 A 26 26 0 0 0 40 46" : "44 40 A 26 26 0 0 1 12 46"}" fill="none" stroke="#f2c230" stroke-width="3" stroke-linecap="round"/>` : "";
  return `<svg viewBox="0 0 52 52" aria-hidden="true"><circle cx="26" cy="24" r="19" fill="#d2323a"/><g transform="rotate(${-a} 26 24)"><path d="M26 5V43" stroke="#f3ead6" stroke-width="2.5"/><path d="M22.5 7V41M29.5 7V41" stroke="#f3ead6" stroke-width="1.4" stroke-dasharray="3 2.4"/></g>${spin}</svg>`;
}
function pick(name, keep) {
  const d = R.repertoire[name], [lo, hi] = R.limits.speed[R.kind[name] || "pace"];
  S.delivery = name; $("speed").min = lo; $("speed").max = hi;
  if (!keep) { $("speed").value = d.speed; $("height").value = d.height; $("wear").value = d.roughness; S.length = d.length; S.line = d.line; }
  show();
}
$("balls").onclick = e => { const b = e.target.closest("button"); if (b && !busy) pick(b.dataset.v); };
for (const g of ["arm", "pitch"]) $(g).onclick = e => {
  const v = e.target.dataset.v; if (!v || busy) return;
  S[g] = v; show();
  if (g === "pitch") view.setPitch(v);
  if (g === "arm") { hist = []; loadBody(); }
};
for (const k in fmt) $(k).oninput = show;
let bodyTimer;
for (const k of ["bodyH", "bodyM"]) $(k).onchange = () => { clearTimeout(bodyTimer); bodyTimer = setTimeout(() => !busy && loadBody(), 150); };
$("say").onsubmit = e => {
  e.preventDefault();
  try {
    const { delivery: d, cond, arm } = parse(R, $("order").value);
    pick(d.name); $("speed").value = d.speed; $("height").value = d.height; $("wear").value = cond.roughness;
    S.length = d.length; S.line = d.line; S.pitch = cond.pitch; view.setPitch(cond.pitch);
    if (arm && arm !== S.arm) { S.arm = arm; hist = []; loadBody(); }
    $("humidity").value = cond.humidity; show();
    say(`Set: ${cap(d.name)}. Press Bowl.`);
  } catch (err) { say(err.message, 1); }
};
$("aboutBtn").onclick = () => $("about").showModal();

// ---------- the target map: batter's stumps at the top, off side on the left as the bowler sees it ----------
const C = $("map"), X = C.getContext("2d"), L0 = -.4, L1 = 11.6, HW = 1.0, MW = 300, MH = 520;
const px = y => MW/2 - y/HW*(MW*.43), py = l => 34 + (l - L0)/(L1 - L0)*(MH - 46);
const COL = { green: "#85975a", hard: "#bda377", dust: "#b88a5e" };
function draw() {
  X.fillStyle = "#2f5a32"; X.fillRect(0, 0, MW, MH); X.fillStyle = COL[S.pitch]; X.fillRect(20, 0, MW - 40, MH);
  const z = [[0.2, 2, "Yorker"], [2, 4.5, "Full"], [4.5, 7.5, "Good"], [7.5, 11.6, "Short"]];
  X.font = "600 15px Inter,system-ui,sans-serif"; X.textAlign = "right";
  z.forEach(([a, b, t], i) => { X.fillStyle = i % 2 ? "rgba(255,255,255,.10)" : "rgba(0,0,0,.07)"; X.fillRect(20, py(a), MW - 40, py(b) - py(a)); X.fillStyle = "rgba(20,20,10,.72)"; X.fillText(t, MW - 26, py(a) + 20); });
  X.fillStyle = "#fff"; X.fillRect(10, py(0) - 2, MW - 20, 3); X.fillRect(0, py(1.22) - 1.5, MW, 3);
  for (const y of [-.095, 0, .095]) { X.fillStyle = "#f3c873"; X.beginPath(); X.arc(px(y), py(0), 5, 0, 7); X.fill(); }
  hist.forEach((h, i) => {
    const on = i === hist.length - 1;
    X.strokeStyle = on ? "#fff" : "rgba(255,255,255,.28)"; X.lineWidth = on ? 3 : 1.5; X.beginPath();
    h.path.forEach((p, k) => { if (k % 6) return; const a = px(p[2]), b = py(18.9 - p[1]); k ? X.lineTo(a, b) : X.moveTo(a, b); }); X.stroke();
    if (!h.full_toss) { X.fillStyle = on ? "#d2323a" : "rgba(210,50,58,.45)"; X.beginPath(); X.arc(px(h.bounce[1]), py(18.9 - h.bounce[0]), on ? 7 : 4.5, 0, 7); X.fill(); }
  });
  X.strokeStyle = "#f2c230"; X.lineWidth = 3; X.beginPath(); X.arc(px(S.line), py(S.length), 14, 0, 7); X.stroke();
  X.beginPath(); X.moveTo(px(S.line) - 22, py(S.length)); X.lineTo(px(S.line) + 22, py(S.length)); X.moveTo(px(S.line), py(S.length) - 22); X.lineTo(px(S.line), py(S.length) + 22); X.stroke();
  const n = S.length < 2 ? "Yorker length" : S.length < 4.5 ? "Full" : S.length < 7.5 ? "Good length" : "Short";
  const l = S.line > .25 ? "outside off stump" : S.line > .05 ? "off stump" : S.line > -.05 ? "middle stump" : S.line > -.15 ? "leg stump" : "down the leg side";
  $("where").innerHTML = `<b>${n}</b>${S.length.toFixed(1)} m in front of the stumps, heading for ${l}.<br><br>Tap or drag on the pitch to move the target.`;
}
function move(e) {
  const r = C.getBoundingClientRect(), x = (e.clientX - r.left)/r.width*MW, y = (e.clientY - r.top)/r.height*MH;
  S.line = Math.min(.6, Math.max(-.5, (MW/2 - x)/(MW*.43)*HW)); S.length = Math.min(11, Math.max(.5, (y - 34)/(MH - 46)*(L1 - L0) + L0)); draw();
}
C.onpointerdown = e => { C.setPointerCapture(e.pointerId); move(e); C.onpointermove = move; };
C.onpointerup = C.onpointercancel = () => C.onpointermove = null;
C.onkeydown = e => {
  const k = { ArrowUp: [0, -.25], ArrowDown: [0, .25], ArrowLeft: [.02, 0], ArrowRight: [-.02, 0] }[e.key]; if (!k) return;
  e.preventDefault(); S.line = Math.min(.6, Math.max(-.5, S.line + k[0])); S.length = Math.min(11, Math.max(.5, S.length + k[1])); draw();
};

// ---------- bowling ----------
$("bowl").onclick = async () => {
  if (busy) return;
  busy = true; $("bowl").disabled = true; $("bowl").textContent = "Simulating"; say("");
  banner("Simulating the delivery", "Swing, fingers and ball, from scratch");
  try {
    await loadBody();
    const d = { ...R.repertoire[S.delivery], speed: +$("speed").value, height: +$("height").value, length: S.length, line: S.line };
    const cond = { pitch: S.pitch, roughness: +$("wear").value, temp_c: +$("temp").value, humidity: +$("humidity").value,
                   altitude: +$("altitude").value, wind_x: +$("windX").value, wind_y: +$("windY").value };
    const m = await ask({ type: "bowl", order: { delivery: d, cond, body: body(), realism: +$("realism").value, seed: (Math.random()*2**31) | 0 } });
    const r = m.result;
    if (!r.ok) throw Error(r.note === "ball stuck in the hand" || r.note.includes("slipped") ? "The ball slipped from the hand. Try a slower ball." : r.note || "The delivery failed.");
    hist.push({ path: r.flight.path, bounce: r.flight.bounce, full_toss: r.flight.full_toss }); hist = hist.slice(-12);
    results(r);
    view.setClip(r, m.frames, m.frames.length/r.times.length/7);
    view.trail.visible = true;
    clip = { r, t0: r.times[0], t1: r.flight.stumps_t + 0.9 };
    simT = clip.t0; playing = true; $("play").hidden = false; $("playBtn").innerHTML = "&#10074;&#10074;";
    if (innerWidth < 900) $("view").scrollIntoView({ behavior: "smooth", block: "start" });
    say(r.flight.hit ? "Hits the stumps." : r.flight.full_toss ? "Full toss." : "Misses the stumps.");
  } catch (err) { say(err.message, 1); }
  banner(""); busy = false; $("bowl").disabled = false; $("bowl").textContent = "Bowl"; draw();
};

function results(r) {
  const f = r.flight, side = (v, u) => Math.abs(v) < (u === "°" ? .3 : .5) ? "none" : `${Math.abs(v).toFixed(u === "°" ? 1 : 0)}${u} ${v > 0 ? "away" : "in"}`;
  $("res").hidden = false; $("rname").textContent = cap(r.delivery.name) + `, ${S.arm} arm`;
  $("rhit").textContent = f.hit ? "Hits" : f.full_toss ? "Full toss" : "Misses"; $("rhit").className = f.hit ? "hit" : "";
  const rows = [["Release speed", r.speed.toFixed(1) + " km/h"], ["Spin", Math.round(r.rpm) + " rpm"], ["Swing in the air", side(100*f.swing, " cm")],
    ["Turn off the pitch", side(f.turn, "°")], ["Pitched", f.full_toss ? "full toss" : r.length.toFixed(2) + " m out"],
    ["Passes the stumps", `${(100*f.at_stumps[1]).toFixed(0)} cm from middle, ${f.at_stumps[2].toFixed(2)} m up`], ["Release height", r.height.toFixed(2) + " m"],
    ["Shoulder motor peak", Math.round(r.peak.b_sh_pitch) + " N·m"], ["Elbow straightening", r.elbow_ext.toFixed(1) + "° (limit 15)"]];
  $("nums").innerHTML = rows.map(([a, b]) => `<dt>${a}</dt><dd>${b}</dd>`).join("");
  $("rnote").textContent = `Simulated in ${(r.compute_ms/1000).toFixed(1)} s.` + (r.notes.length ? " Note: " + r.notes.join(", ") + "." : "");
}

// ---------- playback ----------
function rate(t) {
  const v = $("rate").value;
  if (v !== "auto") return +v;
  const tr = clip.r.t_release;
  return t < tr - .035 ? .2 : t < tr + .012 ? .04 : t < clip.r.flight.stumps_t + .05 ? .4 : .2;
}
function phase(t) {
  const tr = clip.r.t_release, r = rate(t), sp = r >= 1 ? "real time" : `1/${Math.round(1/r)} speed`;
  return t < clip.r.times[0] + .1 ? `Fingers close on the ball, ${sp}` : t < tr - .012 ? `The swing, ${sp}` : t < tr + .012 ? `Release: thumb opens, ball rolls off the fingertips, ${sp}` :
    t < clip.r.flight.bounce_t || clip.r.flight.full_toss ? `In the air, ${sp}` : `Off the pitch, ${sp}`;
}
$("playBtn").onclick = () => {
  if (!clip) return;
  if (!playing && simT >= clip.t1 - 1e-3) simT = clip.t0;
  playing = !playing; $("playBtn").innerHTML = playing ? "&#10074;&#10074;" : "&#9654;";
};
$("scrub").oninput = () => { if (!clip) return; playing = false; $("playBtn").innerHTML = "&#9654;"; simT = clip.t0 + $("scrub").value/1000*(clip.t1 - clip.t0); view._lt = null; };

function loop(now) {
  const dt = Math.min(.05, (now - lastFrame)/1000); lastFrame = now;
  if (clip) {
    if (playing) { simT += dt*rate(simT); if (simT >= clip.t1) { simT = clip.t1; playing = false; $("playBtn").innerHTML = "&#9654;"; } }
    view.at(simT);
    $("scrub").value = Math.round((simT - clip.t0)/(clip.t1 - clip.t0)*1000);
    $("clock").textContent = (simT - clip.t0).toFixed(2) + " s";
    $("caption").hidden = false; $("caption").textContent = phase(simT);
  }
  view.render();
  requestAnimationFrame(loop);
}
requestAnimationFrame(t => { lastFrame = t; loop(t); });
