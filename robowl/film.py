"""Camera work shared by the touchscreen replay and the demo film."""
import math
import mujoco
import numpy as np


def cam(look, dist, az, el):
    c = mujoco.MjvCamera()
    c.lookat[:], c.distance, c.azimuth, c.elevation = look, dist, az, el
    return c


def ease(u):
    u = min(1, max(0, u))
    return u*u*(3 - 2*u)


def add_trail(scene, pts, rgb, rad):
    for a, b in zip(pts[:-1], pts[1:]):
        if scene.ngeom >= scene.maxgeom:
            return
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array([*rgb, 1.], np.float32))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, rad, np.asarray(a, float), np.asarray(b, float))
        g.emission = .55
        scene.ngeom += 1


def add_disc(scene, p, rgb, rad):
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([rad, .002, 0]), np.array([p[0], p[1], .008]), np.eye(3).ravel(), np.array([*rgb, 1.], np.float32))
    g.emission = .4
    scene.ngeom += 1


def thin(path, t=1e9, step=12):
    p = path[path[:, 0] <= t][:, 1:]
    return np.vstack([p[::step], p[-1:]]) if len(p) else p


def camera_for(b, fps=24):
    """Replay: the swing at 1/4 speed, then the flight at 1/3. Yields (sim time, camera, trail painter)."""
    r = b.result
    s = -b.body.sign
    out = []
    t0, t1, t2 = .10, r.t_release + .01, r.stumps_t + .4
    n = int((t1 - t0)*4*fps)
    for i in range(n):
        t = t0 + (t1 - t0)*i/n
        out.append((t, cam((.05, -.1*s, 1.35), 3.4, 90 + s*28 - 10*s*i/n, -5), lambda sc: None))
    n = int((t2 - t1)*3*fps)
    for i in range(n):
        t = t1 + (t2 - t1)*i/n
        u = ease((t - t1)/(r.stumps_t - t1))
        c = cam(((1-u)*9 + u*17.4, 0, .9 - .3*u), 11.8*(1-u) + 5.2*u, 4*u, -8 - 2*u)
        def trail(sc, t=t):
            add_trail(sc, thin(r.path, min(t, r.stumps_t)), (.98, .58, .20), .011)
            if t > r.bounce_t and not r.flight.full_toss:
                add_disc(sc, r.bounce, (1, 1, 1), .09)
        out.append((t, c, trail))
    return out
