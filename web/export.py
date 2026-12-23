#!/usr/bin/env python3
"""Exports what the browser simulator (docs/) needs from the Python project.

    python web/export.py        run after changing the model, controller, deliveries or policy
"""
import json
import math
import sys
import xml.etree.ElementTree as ET
from dataclasses import asdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from robowl import hand, model as M, rl                     # noqa: E402
from robowl.deliveries import REPERTOIRE                       # noqa: E402
from robowl.model import Body                                  # noqa: E402
from robowl.mpc import MPC                                     # noqa: E402
from robowl.physics import PITCH, Conditions                   # noqa: E402
from robowl.play import KIND, LIMITS                           # noqa: E402
from robowl.sim import bowl                                    # noqa: E402

OUT = ROOT/"docs"/"data"
MESH_DIR = str(hand.DIR/"assets") + "/"


def xs(e):
    return ET.tostring(e, encoding="unicode").replace(MESH_DIR, "meshes/")


def hands():
    out = {}
    for side in ("right", "left"):
        h = {}
        for active in (True, False):
            palm, assets, cls, ten, eq, geoms = hand.load(side, active)
            k = "active" if active else "passive"
            palm.set("pos", "0 0 .004")                 # as model.build_xml mounts it
            palm.set("quat", ".70710678 0 0 .70710678" if side == "right" else ".70710678 0 0 -.70710678")
            h[k] = dict(palm=xs(palm), assets="".join(xs(a) for a in assets), cls=xs(cls),
                        tendon="".join(xs(t) for t in ten), equality="".join(xs(e) for e in eq),
                        actuators="".join(xs(a) for a in hand.actuators(side)) if active else "",
                        pairs=M._grip_pairs(geoms) if active else "")
        out[side] = h
    return out


def meshes():
    """All hand meshes in one file: fewer downloads."""
    files = sorted((hand.DIR/"assets").glob("*.STL"))
    index, blob = [], bytearray()
    for f in files:
        b = f.read_bytes()
        index.append([f"meshes/{f.name}", len(blob), len(b)])
        blob += b
    (OUT/"meshes.bin").write_bytes(bytes(blob))
    return index


def nominal():
    """Typical release state of each learned skill, for allowing for wind and weather in the browser."""
    out = {}
    for name, d in REPERTOIRE.items():
        for side in ("right", "left"):
            p = rl.policy_params(name, side, d)
            r = bowl(d, p, Conditions(roughness=d.roughness), Body(side=side))
            if r.ok:
                out[f"{name}|{side}"] = dict(x=r.path[0, 1:].tolist(), v=r.flight.vel[0].tolist(), w=r.spin.tolist(), n=r.seam_normal.tolist())
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    c = MPC(len(M.ARM), 1e-3)
    data = dict(
        version=1,
        hands=hands(), meshes=meshes(),
        ball=M._ball(), stumps=M._stumps(), ground=M._ground(),
        motor=M.MOTOR, arm=M.ARM, off=M.OFF,
        hand=dict(flex=hand.FLEX_N, ext=hand.EXT_NM, cmc=hand.CMC_NM, fingers=hand.FINGERS,
                  joints={s: {f: hand.joints(s, f) for f in hand.FINGERS} for s in ("right", "left")}),
        mpc=dict(N=c.N, F=c.F.tolist(), Hi=c.Hi.tolist(), G=c.G.tolist(), H=c.H.tolist(), r=c.r, Hnorm=float(np.linalg.norm(c.H, 2))),
        policy=rl.load(), scale=[1.0, math.radians(1), math.radians(1)], sigma=rl.SIGMA.tolist(),
        repertoire={k: {**asdict(d), "fingers": list(d.fingers)} for k, d in REPERTOIRE.items()},
        kind=KIND, limits=LIMITS, pitch=PITCH, nominal=nominal(),
    )
    (OUT/"robowl.json").write_text(json.dumps(data, separators=(",", ":")))
    print("wrote", OUT/"robowl.json", (OUT/"robowl.json").stat().st_size//1024, "kB;", (OUT/"meshes.bin").stat().st_size//1024, "kB of meshes")


if __name__ == "__main__":
    main()
