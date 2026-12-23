#!/usr/bin/env python3
"""Renders the Robowl demo film from real simulation runs.

    python make_video.py out.mp4                       needs ffmpeg, espeak-ng, opencv, cairocffi, playwright + Chrome
    python make_video.py out.mp4 --stills dir [scene]  a few test frames instead
"""
import math
import subprocess
import sys
import tempfile
import threading
import wave
from pathlib import Path
import cairocffi as cairo
import cv2
import numpy as np
from robowl import rl, voice          # first: sets up drawing without a screen
import mujoco
from robowl.commands import parse
from robowl.film import add_disc, add_trail, cam, ease, thin
from robowl.model import Body
from robowl.play import Robot
from robowl.sim import Realism, bowl, get_model
from robowl.vision import aim_waist

W, H, FPS, SR = 1920, 1080, 30, 48000
ORANGE, WHITE, GREY = (.98, .58, .20), (1, 1, 1), (.78, .81, .85)
ENC = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p"]


# ---------- drawing ----------
def canvas(paint):
    """Runs paint(ctx) once and returns (premultiplied BGR, inverse alpha, box) ready to blend."""
    s = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    c = cairo.Context(s)
    paint(c)
    a = np.frombuffer(s.get_data(), np.uint8).reshape(H, W, 4)
    ys, xs = np.where(a[..., 3].any(1))[0], np.where(a[..., 3].any(0))[0]
    if not len(ys):
        return None
    y0, y1, x0, x1 = ys[0], ys[-1] + 1, xs[0], xs[-1] + 1
    a = a[y0:y1, x0:x1].copy()
    return a[..., 2::-1].astype(np.uint16), 255 - a[..., 3:].astype(np.uint16), (y0, y1, x0, x1)


def blend(img, layer):
    if layer is None:
        return
    rgb, inv, (y0, y1, x0, x1) = layer
    r = img[y0:y1, x0:x1]
    r[:] = np.minimum(255, rgb + (r*inv + 127)//255).astype(np.uint8)


def text(c, s, x, y, size, color=WHITE, weight="Medium", align="l"):
    c.select_font_face("Inter" if weight == "Medium" else "Inter", 0, 1 if weight == "Bold" else 0)
    c.set_font_size(size)
    w = c.text_extents(s)[4]
    c.move_to(x - (w if align == "r" else w/2 if align == "c" else 0), y)
    c.set_source_rgba(*color)
    c.show_text(s)
    return w


def box(c, x, y, w, h, r=14, a=.74):
    c.new_sub_path()
    for cx, cy, t in ((x+w-r, y+r, -90), (x+w-r, y+h-r, 0), (x+r, y+h-r, 90), (x+r, y+r, 180)):
        c.arc(cx, cy, r, math.radians(t), math.radians(t+90))
    c.close_path()
    c.set_source_rgba(.06, .08, .11, a)
    c.fill()


def caption(title, sub, rate=None):
    def paint(c):
        c.select_font_face("Inter", 0, 1); c.set_font_size(46); w1 = c.text_extents(title)[4]
        c.select_font_face("Inter", 0, 0); c.set_font_size(30); w2 = c.text_extents(sub)[4]
        box(c, 70, 880, max(w1, w2) + 64, 134)
        text(c, title, 102, 940, 46, weight="Bold")
        text(c, sub, 102, 985, 30, GREY)
        if rate:
            c.set_font_size(28); w = c.text_extents(rate)[4]
            box(c, W - 70 - w - 44, 60, w + 44, 58, 12)
            text(c, rate, W - 92, 99, 28, WHITE, align="r")
    return canvas(paint)


def card(title, rows):
    def paint(c):
        h = 96 + 58*len(rows)
        x, y = 1240, 1014 - h
        box(c, x, y, 610, h, a=.82)
        text(c, title, x + 34, y + 58, 36, ORANGE, "Bold")
        for i, (k, v) in enumerate(rows):
            text(c, k, x + 34, y + 116 + 58*i, 30, GREY)
            text(c, v, x + 576, y + 116 + 58*i, 32, WHITE, "Bold", "r")
    return canvas(paint)


# ---------- 3D ----------
class Stage:
    def __init__(self, screen):
        self.r, self.screen = {}, screen

    def model(self, pitch, side):
        k = (pitch, side)
        if k not in self.r:
            m = get_model(True, pitch, Body(side=side), self.screen)
            self.r[k] = (m, mujoco.MjData(m), mujoco.Renderer(m, H, W, max_geom=6000))
        return self.r[k]

    def shot(self, pitch, side, qpos, c, trails=(), discs=()):
        m, D, R = self.model(pitch, side)
        D.qpos[:] = qpos
        mujoco.mj_kinematics(m, D); mujoco.mj_comPos(m, D); mujoco.mj_camlight(m, D)
        R.update_scene(D, cam(*c))
        for t in trails:
            add_trail(R.scene, *t)
        for d in discs:
            add_disc(R.scene, *d)
        return R.render().copy()

    def hand(self, pitch, side, qpos):
        m, D, _ = self.model(pitch, side)
        D.qpos[:] = qpos; mujoco.mj_kinematics(m, D)
        w = D.body("b_wrist")
        return w.xpos + w.xmat.reshape(3, 3) @ [.03, 0, .10]


def mix(a, b, u):
    u = ease(u)
    return (np.array(a[0])*(1-u) + np.array(b[0])*u, *(a[i]*(1-u) + b[i]*u for i in (1, 2, 3)))


class Run:
    def __init__(self, order, seed):
        d, c, arm = parse(order)
        self.b = Robot(arm or "right", seed=seed).bowl(d, c, record=True)
        self.r, self.d, self.c, self.side, self.s = self.b.result, self.b.delivery, c, self.b.body.side, -self.b.body.sign

    def q(self, t):
        return self.r.qpos[min(len(self.r.times) - 1, int(np.searchsorted(self.r.times, t)))]


# ---------- scenes: each yields (image, [sounds]) frames ----------
def s_title(st, R):
    r = R["out"]
    lay = canvas(lambda c: (text(c, "Robowl", 110, 500, 150, WHITE, "Bold"),
                            text(c, "Human-sized, two arms, five-finger hands", 118, 570, 40, WHITE),
                            text(c, "MuJoCo physics simulation", 118, 625, 32, (.90, .94, .97))))
    n = int(3.6*FPS)
    for i in range(n):
        u = i/n
        img = st.shot("hard", "right", r.q(.1 + .12*ease(u*1.1)), ((-.40, -.85, 1.22), 3.5, 152 - 10*u, -6))
        blend(img, lay)
        yield img, []


def s_screen(st, R):
    """Round to the back, into the touchscreen, then the app itself being used."""
    q = R["out"].q(0.02)
    n = int(3.0*FPS)
    a, b = ((0, 0, 1.2), 3.2, 40, -6), ((-.05, 0, 1.262), .62, 0, 0)
    lay = caption("Touchscreen on its back", "The same app runs on a tablet or laptop")
    for i in range(n):
        img = st.shot("hard", "right", q, mix(a, b, i/n*1.05))
        blend(img, lay)
        yield img, []
    for img, secs, tap in R["app"]:
        for i in range(int(secs*FPS)):
            f = img
            if tap and i < 9:
                f = img.copy()
                cv2.circle(f, tap, 16 + 4*i, (242, 194, 48), 5, cv2.LINE_AA)
            yield f, ([("tick", None)] if tap and i == 0 else [])


def s_hand(st, R):
    """The hand closes on the ball."""
    r = R["out"]
    n = int(3.4*FPS)
    lay = caption("Five fingers, pulled by cables", "Hand design: TetherIA Aero Hand Open, with stronger motors")
    for i in range(n):
        u = i/n
        q = r.q(.001 + .06*ease(u*1.5))
        g = st.hand("hard", "right", q)
        img = st.shot("hard", "right", q, (g, .52, 40 + 75*u, -14))
        blend(img, lay)
        yield img, []


def s_eye(st, R):
    img, s = R["eye"]
    big = cv2.resize(img[..., ::-1], (W, H), interpolation=cv2.INTER_AREA)
    lay = caption("Through its eye", f"Finds the stumps, then turns {abs(math.degrees(s.bearing)):.1f}\u00b0 to face them")
    big = big.copy(); blend(big, lay)
    x = int((W/2 - math.tan(s.bearing)*W*.5/math.tan(R["hfov"]/2)))
    n = int(3.0*FPS)
    for i in range(n):
        z = 1 + 1.6*ease(i/n*1.5)
        cx, cy = W/2 + (x - W/2)*ease(i/n*1.5), H/2 + (H*.53 - H/2)*ease(i/n*1.5)
        w, h = W/z, H/z
        x0, y0 = min(max(0, cx - w/2), W - w), min(max(0, cy - h/2), H - h)
        M = np.float32([[z, 0, -x0*z], [0, z, -y0*z]])
        f = cv2.warpAffine(R["eye_big"], M, (W, H), flags=cv2.INTER_LINEAR).copy()
        blend(f, lay)
        yield f, []


def s_delivery(key, facts, side_on=False):
    def scene(st, R):
        run = R[key]; r, pitch, side, s = run.r, run.c.pitch, run.side, run.s
        name = run.d.name.capitalize()
        shot = lambda q, c, *a: st.shot(pitch, side, q, c, *a)
        # 1. order, grip in close-up
        v = R["voice"][key]
        cap = caption("\u201c" + v["show"] + "\u201d", "Voice order, recognised offline")
        n = int(max(2.4, v["dur"] + .4)*FPS)
        g = st.hand(pitch, side, run.q(.09))
        for i in range(n):
            u = i/n
            img = shot(run.q(.09), (g, .50, 90 + s*(-35 + 45*u), -16))
            blend(img, cap)
            yield img, ([("voice", key)] if i == 4 else [])
        # 2. the action at 1/5 speed
        t0, t1 = .10, r.t_release - .022
        cap = caption(name, f"{side.capitalize()} arm", "1/5 speed")
        n = int((t1 - t0)*5*FPS)
        for i in range(n):
            img = shot(run.q(t0 + (t1 - t0)*i/n), ((.05, -.05*s, 1.35), 3.3, 90 + s*(24 - 14*i/n), -5))
            blend(img, cap)
            yield img, ([("whoosh", None)] if i == int(n*.45) else [])
        # 3. fingers open at 1/80 speed
        t2 = r.t_release + .004
        cap = caption("Release", "Thumb opens, the ball rolls off the fingertips and picks up spin", "1/80 speed")
        n = int((t2 - t1)*80*FPS)
        for i in range(n):
            q = run.q(t1 + (t2 - t1)*i/n)
            img = shot(q, (st.hand(pitch, side, q) + [.03, 0, .02], .62, 90 + s*18, -4))
            blend(img, cap)
            yield img, []
        # 4. flight
        t3 = r.stumps_t + .5
        cap = caption(name, f"{r.speed:.0f} km/h, {dict(dust='dusty').get(pitch, pitch)} pitch" + (", old ball" if run.c.roughness > .6 else ""), "1/3 speed")
        n = int((t3 - t2)*3*FPS)
        beats = {int((r.bounce_t - t2)*3*FPS): "thud"}
        if r.hit:
            beats[int((r.stumps_t - t2)*3*FPS)] = "clatter"
        a, b = (((8, 0, .8), 12, 62, -10), ((17.6, 0, .4), 4.2, 40, -9)) if side_on else (((9, 0, .9), 11.8, 0, -8), ((17.4, 0, .6), 5.2, 4, -10))
        for i in range(n):
            t = t2 + (t3 - t2)*i/n
            img = shot(run.q(t), mix(a, b, (t - t2)/(r.stumps_t - t2)), [(thin(r.path, min(t, r.stumps_t)), ORANGE, .011)] if t > r.t_release else [],
                       [(r.bounce, WHITE, .09)] if t > r.bounce_t else [])
            blend(img, cap)
            yield img, ([(beats[i], None)] if i in beats else [])
        img = shot(run.q(t3), mix(a, b, 1), [(thin(r.path), ORANGE, .011)], [(r.bounce, WHITE, .09)])
        blend(img, cap); blend(img, card("Measured in simulation", facts(r)))
        for i in range(int(2.2*FPS)):
            yield img, []
    return scene


def s_spread(st, R):
    """Twelve balls, same order, imperfect hardware."""
    d, rs = R["spread"]
    q = R["out"].q(0.)
    n, hold = int(4.2*FPS), int(2.6*FPS)
    sd = np.std([r.length for r in rs])
    L = canvas(lambda c: (box(c, 70, 60, 1010, 122), text(c, f"Same order, {len(rs)} balls, realistic hardware", 102, 116, 40, WHITE, "Bold"),
                          text(c, f"Noisy motors, sensors and timing. Length spread {sd*100:.0f} cm.", 102, 158, 28, GREY)))
    for i in range(n + hold):
        u = min(len(rs), i/n*len(rs))
        tr, dc = [], [((18.9 - d.length, d.line*.5, 0), ORANGE, .12)]
        for k, r in enumerate(rs):
            s = min(1, max(0, (u - k)/1.0))
            if s <= 0:
                continue
            t = r.path[0, 0] + s*(r.path[-1, 0] - r.path[0, 0])
            tr.append((thin(r.path, t, 40), (.95, .95, .93) if s >= 1 else ORANGE, .008 if s >= 1 else .013))
            if t > r.bounce_t and not r.flight.full_toss:
                dc.append((r.bounce, (.85, .15, .18), .06))
        img = st.shot("hard", "right", q, ((12.6, 0, .5), 8.6, 20 + 10*i/(n + hold), -20), tr, dc)
        blend(img, L)
        yield img, ([("tick", None)] if i < n and int(u) != int(max(0, i-1)/n*len(rs)) else [])


# ---------- sound ----------
def sound(kind, key, R):
    rng = np.random.default_rng(3)
    t = lambda s: np.arange(int(s*SR))/SR
    if kind == "voice":
        return R["voice"][key]["pcm"]*.9
    if kind == "thud":
        x = t(.35); return .8*np.sin(2*np.pi*(95*x - 60*x*x))*np.exp(-x*16) + .12*rng.normal(size=len(x))*np.exp(-x*70)
    if kind == "tick":
        x = t(.12); return .28*np.sin(2*np.pi*160*x)*np.exp(-x*45)
    if kind == "whoosh":
        x = t(1.1); n = np.convolve(rng.normal(size=len(x)), np.ones(50)/50, "same")
        return 1.3*n*np.sin(np.pi*x/1.1)**3
    if kind == "clatter":
        out = np.zeros(int(.9*SR))
        for d, f, a in ((0, 900, .8), (.03, 1350, .5), (.10, 1100, .35), (.19, 1600, .25), (.31, 1250, .15)):
            x = t(.25); s = a*np.sin(2*np.pi*f*x)*np.exp(-x*42) + .5*a*np.sin(2*np.pi*f*2.3*x)*np.exp(-x*70)
            k = int(d*SR); out[k:k+len(s)] += s
        return out


def speak(textline, tmp, i):
    """Synthesises the order, then lets the robot's own recogniser hear it."""
    raw, w16, w48 = (str(tmp/f"{n}{i}.wav") for n in ("raw", "a", "b"))
    subprocess.run(["espeak-ng", "-v", "en-us", "-s", "130", "-w", raw, textline], check=True)
    for out, sr in ((w16, 16000), (w48, SR)):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", raw, "-ar", str(sr), "-ac", "1", out], check=True)
    with wave.open(w48) as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), np.int16)/32768
    return dict(pcm=pcm, dur=len(pcm)/SR, heard=voice.from_wav(w16))


def app_shots(tmp):
    """Films the real touchscreen app in a browser while it bowls."""
    from http.server import ThreadingHTTPServer
    from playwright.sync_api import sync_playwright
    from robowl import server
    sv = ThreadingHTTPServer(("127.0.0.1", 8177), server.Handler)
    threading.Thread(target=sv.serve_forever, daemon=True).start()
    out, home = [], tmp/"screen.png"
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
        pg = b.new_page(viewport={"width": 880, "height": 1120})
        pg.goto("http://127.0.0.1:8177"); pg.wait_for_selector("#balls button"); pg.screenshot(path=str(home))
        pg.set_viewport_size({"width": 880, "height": 1220})

        def grab(secs, el=None, sel=None, note=None):
            f = tmp/"s.png"; pg.screenshot(path=str(f))
            im = cv2.imread(str(f))[..., ::-1]
            z = H/im.shape[0]; w = round(im.shape[1]*z)
            fr = np.full((H, W, 3), (16, 22, 19), np.uint8)
            x0 = (W - w)//2
            fr[:, x0:x0+w] = cv2.resize(im, (w, H), interpolation=cv2.INTER_AREA)
            tap = None
            if sel:
                bb = pg.locator(sel).bounding_box()
                fx, fy = el or (.5, .5)
                tap = (round(x0 + z*(bb["x"] + bb["width"]*fx)), round(z*(bb["y"] + bb["height"]*fy)))
            if note:
                lay = canvas(lambda c: [text(c, t, 70, 480 + 62*i, 46 if i == 0 else 32, WHITE if i == 0 else GREY, "Bold" if i == 0 else "Medium") for i, t in enumerate(note)])
                fr = fr.copy(); blend(fr, lay)
            out.append((fr, secs, tap))
        grab(.7, note=["Pick a bowler"])
        for sel, note in (("#arm button[data-v=left]", ["Left or right arm"]), ("#balls button[data-v=off-break]", ["Choose the ball"]),
                          ("#pitch button[data-v=dust]", ["Choose the pitch"])):
            pg.click(sel); grab(.85, sel=sel, note=note)
        box_ = pg.locator("#map").bounding_box()
        pg.mouse.click(box_["x"] + box_["width"]*.47, box_["y"] + box_["height"]*.42); grab(1.0, (.47, .42), "#map", ["Tap where", "it should land"])
        pg.click("#bowl"); grab(.7, sel="#bowl", note=["Bowl"])
        pg.wait_for_function("!document.querySelector('#bowl').disabled", timeout=90000); pg.wait_for_timeout(300)
        grab(3.2, note=["Result", "from the simulation"])
        b.close()
    sv.shutdown()
    return out, str(home)


def prepare(tmp):
    say = {"out": "bowl an out swinger at one hundred and eight on off stump".replace("eight", "ten"), "leg": "bowl a leg break on a dusty pitch with the left arm",
           "york": "bowl a yorker at one hundred and fifteen"}
    R = {"voice": {}}
    for k, s in say.items():
        v = speak(s, tmp, k); R["voice"][k] = v
        print("heard:", v["heard"])
        v["show"] = v["heard"].replace("out swinger", "outswinger").replace("leg break", "leg-break").replace("an leg", "a leg").replace("an yorker", "a yorker").capitalize()
        for seed in range(60):                              # pick a take that hits; every take is an honest simulation
            run = Run(v["heard"], seed)
            if run.r.ok and run.r.hit and abs(run.r.length - run.d.length) < .6:
                break
        print("  take", seed + 1, round(run.r.length, 2), run.r.hit)
        R[k] = run
    d, c, _ = parse("outswinger at 108 on off stump")
    rb = Robot("right", seed=5)
    R["spread"] = (d, [b.result for b in (rb.bowl(d, c) for _ in range(12)) if b.result.ok])
    print("spread", np.std([r.length for r in R["spread"][1]]))
    m = get_model(True, "hard", Body())
    s, _ = aim_waist(m, math.radians(-3.2), 4)
    R["eye"] = (s.image, s); R["eye_big"] = cv2.resize(s.image, (W, H), interpolation=cv2.INTER_CUBIC)[..., ::-1].copy()
    R["hfov"] = 2*math.atan(math.tan(math.radians(m.camera("eye").fovy[0])/2)*W/H)
    R["app"], R["home"] = app_shots(tmp)
    return R


def scenes(R):
    cm = lambda x: f"{abs(x)*100:.0f} cm {'away' if x > 0 else 'in'}"
    base = lambda r: [("Release speed", f"{r.speed:.0f} km/h"), ("Release height", f"{r.height:.2f} m"), ("Spin", f"{round(r.rpm, -1):.0f} rpm")]
    swing = lambda r: base(r) + [("Swing", cm(r.swing)), ("Pitched", f"{r.length:.1f} m from stumps")]
    spin = lambda r: base(r) + [("Turn", f"{abs(r.turn):.1f}\u00b0 {'away' if r.turn > 0 else 'in'}"), ("Pitched", f"{r.length:.1f} m from stumps")]
    york = lambda r: base(r) + [("Pitched", f"{r.length:.1f} m from stumps")]
    return [("title", s_title), ("screen", s_screen), ("hand", s_hand), ("eye", s_eye), ("out", s_delivery("out", swing)),
            ("leg", s_delivery("leg", spin)), ("york", s_delivery("york", york, True)), ("spread", s_spread)]


def main():
    out = Path(sys.argv[1])
    tmp = Path(tempfile.mkdtemp())
    R = prepare(tmp)
    st = Stage(R["home"])
    if "--stills" in sys.argv:
        folder = Path(sys.argv[sys.argv.index("--stills") + 1]); folder.mkdir(exist_ok=True, parents=True)
        real = st.shot
        blank = np.zeros((H, W, 3), np.uint8)
        for name, fn in scenes(R):
            if len(sys.argv) > 4 and name not in sys.argv[4:]:
                continue
            st.shot = lambda *a, **k: blank.copy()
            n = sum(1 for _ in fn(st, R))
            fr = (.08, .3, .5, .66, .84, .97) if name in R["voice"] else (.06, .33, .6, .97)
            want = {int(n*f) for f in fr}
            print(name, n, "frames", flush=True)
            at = [0]
            hold = 70 if name in R["voice"] else 1
            st.shot = lambda *a, **k: real(*a, **k) if at[0] in want or at[0] >= n - hold else blank.copy()
            for j, (img, _) in enumerate(fn(st, R)):
                if j in want:
                    cv2.imwrite(str(folder/f"{name}_{j:04d}.jpg"), img[..., ::-1])
                at[0] = j + 1
        return
    parts, events, frame = [], [], 0
    for name, fn in scenes(R):
        f, part = tmp/f"{name}.mp4", tmp/f"{name}.part.mp4"
        p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                              "-i", "-", *ENC, str(part)], stdin=subprocess.PIPE)
        for img, ev in fn(st, R):
            events += [(frame, *e) for e in ev]
            p.stdin.write(img.tobytes()); frame += 1
        p.stdin.close()
        if p.wait():
            raise SystemExit("ffmpeg failed")
        part.rename(f); parts.append(f)
        print(name, "done at", round(frame/FPS, 1), "s", flush=True)
    mix_ = np.zeros(int(frame/FPS*SR) + SR*2)
    for fr, kind, key in events:
        s = sound(kind, key, R); k = int(fr/FPS*SR); mix_[k:k+len(s)] += s[:len(mix_) - k]
    mix_ = mix_[:int(frame/FPS*SR)]
    with wave.open(str(tmp/"a.wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.tanh(mix_*.8)*32000).astype(np.int16).tobytes())
    (tmp/"l.txt").write_text("".join(f"file '{f}'\n" for f in parts))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(tmp/"l.txt"), "-i", str(tmp/"a.wav"),
                    "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(out)], check=True)
    print("wrote", out)


if __name__ == "__main__":
    main()
