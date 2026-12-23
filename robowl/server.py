"""The touchscreen: a small web server that runs the real simulation.

    python -m robowl.server            # then open http://localhost:8000
    python -m robowl.server --lan      # also reachable from a tablet on the same network
"""
import argparse
import io
import json
import threading
import traceback
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np
from .commands import parse
from .deliveries import REPERTOIRE
from .physics import Conditions
from .play import KIND, LIMITS, Robot

WEB = Path(__file__).resolve().parent/"web"
LOCK = threading.Lock()                              # one ball at a time, as in cricket
robots, replays, status = {}, {}, {"text": ""}


def robot(side, height, mass, realism):
    k = (side, round(height, 2), round(mass), realism)
    if k not in robots:
        robots[k] = Robot(side, k[1], float(k[2]), realism)
    return robots[k]


def num(q, k, lo, hi, default):
    v = float(q.get(k, default))
    if not np.isfinite(v):
        raise ValueError(f"{k} is not a number")
    return min(hi, max(lo, v))


def do_bowl(q):
    if q.get("delivery") not in REPERTOIRE:
        raise ValueError("unknown delivery")
    side = "left" if q.get("arm") == "left" else "right"
    d0 = REPERTOIRE[q["delivery"]]
    d = d0.with_(speed=num(q, "speed", 40, 160, d0.speed), length=num(q, "length", 0, 12, d0.length),
                 line=num(q, "line", -1, 1, d0.line), height=num(q, "height", 1.8, 2.4, d0.height))
    pitch = q.get("pitch") if q.get("pitch") in ("green", "hard", "dust") else "hard"
    c = Conditions(pitch, num(q, "wear", 0, 1, .1), num(q, "temp", -5, 48, 25), num(q, "humidity", 0, 1, .5),
                   num(q, "altitude", 0, 3000, 0), 0.0, num(q, "wind", -12, 12, 0))
    rb = robot(side, num(q, "bodyHeight", 1.55, 2.0, 1.75), num(q, "bodyMass", 50, 110, 75), num(q, "realism", 0, 2, 1))
    b = rb.bowl(d, c, record=True, log=lambda t: status.update(text=t.strip()))
    r = b.result
    if not r.ok:
        raise ValueError(r.note or "the ball slipped")
    i = len(replays) + 1
    for old in [k for k in replays if k <= i - 4]:
        replays[old] = None
    replays[i] = dict(ball=b, frames=[], done=False)
    path = r.path[::6, 1:].round(3).tolist() + [r.path[-1, 1:].round(3).tolist()]
    return dict(id=i, name=d.name, speed=round(r.speed, 1), height=round(r.height, 2), rpm=round(r.rpm), seam=round(r.seam_angle),
                swing=round(100*r.swing), turn=round(r.turn, 1), length=round(r.length, 2), line=round(float(r.at_stumps[1]), 3),
                z=round(float(r.at_stumps[2]), 2), hit=bool(r.hit), fullToss=r.flight.full_toss, bounce=r.bounce.round(3).tolist(),
                path=path, notes=b.notes, torque=round(r.peak_torque["b_sh_pitch"]), elbow=round(r.elbow_ext, 1),
                eye=None if b.sight is None else dict(found=b.sight.found, bearing=round(float(np.degrees(b.sight.bearing)), 2)))


def render(i):
    """Draws the replay frames on request, in the background."""
    import cv2
    import mujoco
    from .film import camera_for
    from .sim import get_model
    rp = replays[i]
    b = rp["ball"]; r = b.result
    with LOCK:
        m = get_model(True, b.cond.pitch, b.body)
        D, R = mujoco.MjData(m), mujoco.Renderer(m, 400, 640)
        try:
            for t, cam, trail in camera_for(b, fps=24):
                D.qpos[:] = r.qpos[min(len(r.times) - 1, int(np.searchsorted(r.times, t)))]
                mujoco.mj_kinematics(m, D); mujoco.mj_comPos(m, D); mujoco.mj_camlight(m, D)
                R.update_scene(D, cam)
                trail(R.scene)
                rp["frames"].append(cv2.imencode(".jpg", R.render()[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes())
        finally:
            rp["done"] = True
            R.close()


class Handler(BaseHTTPRequestHandler):
    def send(self, code, body, kind="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        p = self.path.split("?")[0].strip("/")
        if p == "":
            return self.send(200, (WEB/"index.html").read_bytes(), "text/html; charset=utf-8")
        if p == "api/options":
            return self.send(200, dict(deliveries=[dict(asdict(d), kind=KIND.get(d.name, "pace")) for d in REPERTOIRE.values()], limits=LIMITS))
        if p == "api/status":
            return self.send(200, status)
        a = p.split("/")
        if len(a) in (3, 4) and a[:2] == ["api", "replay"] and a[2].isdigit() and replays.get(int(a[2])):
            rp = replays[int(a[2])]
            if len(a) == 3:
                return self.send(200, dict(frames=len(rp["frames"]), done=rp["done"]))
            if a[3].isdigit() and int(a[3]) < len(rp["frames"]):
                return self.send(200, rp["frames"][int(a[3])], "image/jpeg")
        self.send(404, dict(error="not found"))

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        if n > 4_000_000:
            return self.send(413, dict(error="too large"))
        data = self.rfile.read(n)
        try:
            if self.path == "/api/bowl":
                with LOCK:
                    status["text"] = ""
                    out = do_bowl(json.loads(data))
                return self.send(200, out)
            if self.path.startswith("/api/replay/"):
                i = int(self.path.split("/")[-1])
                if replays.get(i) and not replays[i].get("started"):
                    replays[i]["started"] = True
                    threading.Thread(target=render, args=(i,), daemon=True).start()
                return self.send(200, dict(ok=True))
            if self.path in ("/api/say", "/api/voice"):
                if self.path == "/api/voice":
                    from .voice import from_wav
                    text = from_wav(io.BytesIO(data))
                    if not text:
                        raise ValueError("didn't catch that")
                else:
                    text = str(json.loads(data).get("text", ""))[:200]
                d, c, arm = parse(text)
                return self.send(200, dict(heard=text, delivery=d.name, speed=d.speed, length=d.length, line=d.line, height=d.height,
                                           wear=c.roughness, pitch=c.pitch, arm=arm))
            self.send(404, dict(error="not found"))
        except (ValueError, KeyError, RuntimeError) as e:
            self.send(400, dict(error=str(e)))
        except Exception:                                  # noqa: BLE001 - keep the robot running
            traceback.print_exc()
            self.send(500, dict(error="the simulation stopped unexpectedly"))

    def log_message(self, *a):
        pass


def main():
    a = argparse.ArgumentParser(); a.add_argument("--port", type=int, default=8000)
    a.add_argument("--lan", action="store_true", help="accept connections from other devices on this network")
    o = a.parse_args()
    s = ThreadingHTTPServer(("0.0.0.0" if o.lan else "127.0.0.1", o.port), Handler)
    print(f"Robowl touchscreen: http://localhost:{o.port}")
    s.serve_forever()


if __name__ == "__main__":
    main()
