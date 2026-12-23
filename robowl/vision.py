"""The robot's eye: find the stumps in the head camera and work out where they are.

Renders the head camera (or takes any image), finds the three wooden stumps with OpenCV,
then solves the camera pose from the known size of a wicket (0.711 m tall, 0.2286 m wide).
The answer is how far round the robot must turn its waist, and how far away the stumps are.
"""
import math
from dataclasses import dataclass
import cv2
import mujoco
import numpy as np
from .model import STUMP_H, STUMPS_X

W, H = 1280, 720


@dataclass
class Sight:
    found: bool
    bearing: float = 0.0         # rad, + means the stumps are to the robot's left
    distance: float = 0.0        # m from the camera
    error_px: float = 0.0        # reprojection error
    image: np.ndarray = None     # annotated picture


def photo(model, data, noise=4.0, seed=0, size=(W, H)):
    """What the head camera sees, with sensor noise and a little blur."""
    r = mujoco.Renderer(model, size[1], size[0])
    r.update_scene(data, camera="eye")
    img = r.render()[..., ::-1].astype(np.float32)
    r.close()
    img = cv2.GaussianBlur(img, (3, 3), .6)
    return (img + np.random.default_rng(seed).normal(0, noise, img.shape)).clip(0, 255).astype(np.uint8)


def focal(model, height=H):
    return height/2/math.tan(math.radians(model.camera("eye").fovy[0])/2)


def find_stumps(img):
    """Returns three (top, bottom) pixel pairs, left to right, or None."""
    g = cv2.GaussianBlur(img, (3, 3), 0)
    hsv = cv2.cvtColor(g, cv2.COLOR_BGR2HSV)
    # a stump is a thin bright upright line: subtract anything wider than 9 px, whatever its colour
    thin = cv2.morphologyEx(g[..., 2], cv2.MORPH_TOPHAT, np.ones((1, 9), np.uint8))
    thin = cv2.blur(thin, (1, 5))
    warm = (hsv[..., 0] > 8) & (hsv[..., 0] < 32) & (hsv[..., 1] > 60)        # wood, not white paint
    mask = ((thin > 16) & warm).astype(np.uint8)*255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 1), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((9, 1), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best = None
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if h < 18 or a < 40:
            continue
        # bails join the three stumps at the top, so look for three peaks in the lower half of the blob
        low = (lab[y + int(.35*h):y + int(.85*h), max(0, x-2):x + w + 2] == i).sum(0).astype(float)
        runs, on = [], False
        for k, v in enumerate(np.append(low > .5*max(1, .5*h), False)):
            if v and not on:
                s, on = k, True
            elif not v and on:
                runs.append((s, k)); on = False
        if len(runs) == 3:
            cx = [max(0, x-2) + np.average(np.arange(s, e), weights=low[s:e]) for s, e in runs]
            if .7 < (cx[1] - cx[0])/max(1e-6, cx[2] - cx[1]) < 1.4 and (best is None or a > best[0]):
                best = (a, cx, y, y + h)
    if best is None:
        # no bails touching: three separate thin blobs at the same height
        blobs = sorted([(st[i][0] + st[i][2]/2, st[i][1], st[i][1] + st[i][3], st[i][4]) for i in range(1, n)
                        if st[i][3] > 18 and st[i][3] > 3*st[i][2]])
        for k in range(len(blobs) - 2):
            t = blobs[k:k+3]
            if max(b[1] for b in t) - min(b[1] for b in t) < 6 and .7 < (t[1][0] - t[0][0])/max(1e-6, t[2][0] - t[1][0]) < 1.4:
                best = (0, [b[0] for b in t], float(np.mean([b[1] for b in t])), float(np.mean([b[2] for b in t])))
                break
    if best is None:
        return None
    _, cx, top, bot = best
    return [((c, top), (c, bot)) for c in cx]


def look(img, f, pitch=0.0):
    """Locates the stumps. f: focal length in pixels."""
    h, w = img.shape[:2]
    pts = find_stumps(img)
    out = img.copy()
    if pts is None:
        return Sight(False, image=out)
    px = np.array([p for pair in pts for p in pair], np.float64)
    obj = np.array([p for y in (.095, 0, -.095) for p in ((-y, -STUMP_H, 0), (-y, 0, 0))], np.float64)
    K = np.array([[f, 0, w/2 - .5], [0, f, h/2 - .5], [0, 0, 1]])
    ok, rv, tv = cv2.solvePnP(obj, px, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
    proj, _ = cv2.projectPoints(obj, rv, tv, K, None)
    err = float(np.sqrt(np.mean((proj[:, 0] - px)**2)))
    mid = np.mean([p[0][0] for p in pts])
    bearing = -math.atan2(mid - (w/2 - .5), f)
    dist = f*STUMP_H/(pts[1][1][1] - pts[1][0][1])
    for (a, b) in pts:
        cv2.line(out, (round(a[0]), round(a[1])), (round(b[0]), round(b[1])), (30, 140, 255), 2, cv2.LINE_AA)
    x0, x1 = round(pts[0][0][0]) - 14, round(pts[2][0][0]) + 14
    cv2.rectangle(out, (x0, round(pts[0][0][1]) - 12), (x1, round(pts[0][1][1]) + 12), (255, 255, 255), 2, cv2.LINE_AA)
    return Sight(True, bearing, dist, err, out)


def aim_waist(model, base_yaw_error=0.0, pitch_seed=0):
    """Stands the robot slightly crooked on its mark, looks, and returns (Sight, true bearing)."""
    d = mujoco.MjData(model)
    d.joint("waist").qpos = base_yaw_error
    d.joint("b_sh_pitch").qpos = -2.9; d.joint("o_sh_pitch").qpos = -2.9     # arms down, out of the picture
    d.joint("b_pron").qpos = 0
    mujoco.mj_forward(model, d)
    cam = d.camera("eye").xpos
    true = math.atan2(0 - cam[1], STUMPS_X - cam[0]) - base_yaw_error
    img = photo(model, d, seed=pitch_seed)
    return look(img, focal(model)), true
