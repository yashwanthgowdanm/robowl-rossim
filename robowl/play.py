"""The whole robot in one object: take an order, look at the stumps, choose the action, bowl."""
import math
from dataclasses import dataclass, replace
import numpy as np
from . import rl
from .aim import learn
from .model import Body, STUMPS_X
from .physics import Conditions, fly
from .sim import Params, Realism, bowl, get_model

LIMITS = dict(speed={"pace": (95, 120), "cut": (80, 98), "spin": (66, 84)}, length=(0.5, 11.0), line=(-0.5, 0.6), height=(1.95, 2.25))
KIND = {"off-cutter": "cut", "leg-cutter": "cut", "off-break": "spin", "leg-break": "spin"}


def limit(d):
    """Keeps an order inside what the arm can do. Returns (delivery, notes)."""
    notes = []
    for k, unit in (("speed", "km/h"), ("length", "m"), ("line", "m"), ("height", "m")):
        lo, hi = LIMITS[k][KIND.get(d.name, "pace")] if k == "speed" else LIMITS[k]
        v = getattr(d, k)
        w = min(hi, max(lo, v))
        if abs(w - v) > 1e-9:
            notes.append(f"{k} limited to {w:g} {unit}")
            d = replace(d, **{k: w})
    return d, notes


@dataclass
class Ball:
    result: object
    delivery: object
    cond: object
    body: object
    params: Params
    notes: list
    sight: object = None


class Robot:
    def __init__(self, side="right", height=1.75, mass=75.0, realism=1.0, see=True, seed=None):
        self.body = Body(height, mass, side)
        self.realism, self.see = realism, see
        self.rng = np.random.default_rng(seed)
        self.practised = {}

    def look(self, pitch="hard"):
        """Stands on its mark a little crooked, as anyone would, and measures by how much."""
        from .vision import aim_waist
        crooked = math.radians(self.rng.normal(0, 1.5))
        s, true = aim_waist(get_model(True, pitch, self.body), crooked, int(self.rng.integers(1 << 30)))
        return s, true

    def choose(self, d, c, log=None):
        """Which action produces this ball: the learned policy, or practice if the body is unfamiliar."""
        std = Body(side=self.body.side)
        p = rl.policy_params(d.name, self.body.side, d) if self.body == std else None
        if p is None:
            key = (d.name, d.speed, d.length, d.line, d.height, self.body)
            if key not in self.practised:
                if log:
                    log("New body size or skill: practising")
                near = rl.policy_params(d.name, self.body.side, d)
                self.practised[key] = learn(d, body=self.body, log=log, max_rounds=14, start=near)[0]
            p = self.practised[key]
        # the skill was learned on a hard pitch in calm air: think the ball through in today's
        # conditions and turn the waist to cancel the difference
        base = Conditions(roughness=d.roughness)
        if c != base:
            r = bowl(d, p, base, self.body)
            if r.ok:
                q = r.path[0]
                x, v, w = q[1:], r.flight.vel[0], r.spin
                n = self._seam(r)
                a, b = fly(x, v, w, n, base), fly(x, v, w, n, c)
                p = replace(p, yaw=p.yaw - (b.at_stumps[1] - a.at_stumps[1])/(STUMPS_X - x[0]))
        return p

    @staticmethod
    def _seam(r):
        return r.seam_normal

    def bowl(self, d, c=None, record=False, log=None, tail=1.1, screen=None):
        c = c or Conditions(roughness=d.roughness)
        d, notes = limit(d)
        d = replace(d, roughness=c.roughness)
        p = self.choose(d, c, log)
        sight = None
        yaw = p.yaw
        if self.see:
            try:
                sight, true = self.look(c.pitch)
            except Exception:                          # noqa: BLE001 - no graphics on this computer
                sight, true, self.see = None, 0.0, False
                notes.append("camera off: this computer cannot draw 3D")
            if sight is None:
                pass
            elif sight.found:
                yaw += sight.bearing - true                # what is left after correcting by eye
            else:
                yaw += -true; notes.append("could not see the stumps")
        real = Realism(self.realism, int(self.rng.integers(1 << 30))) if self.realism > 0 else None
        r = bowl(d, replace(p, yaw=yaw), c, self.body, real, scenery=record, record=record, tail=tail if record else 0, screen=screen)
        return Ball(r, d, c, self.body, p, notes, sight)
