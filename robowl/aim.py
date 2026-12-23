"""Practice: bowl, look at the miss, correct, bowl again.

First the robot learns how to seat the seam for a grip, then it tunes three knobs
(shoulder speed, release angle, waist rotation) against three outcomes (ball speed, length,
line). A rough idea of how each knob moves each outcome is refined by every round (Broyden's
method). Each round is a few balls on an imperfect machine, so it learns settings that hold
up in practice, not just a lucky one. rl.py turns this into a general skill.
"""
import math
from dataclasses import dataclass, replace
import numpy as np
from .model import Body, STUMPS_X
from .sim import Params, Realism, bowl

TOL = np.array([0.8, 0.10, 0.025])              # km/h, m of length, m of line
SCALE = np.array([1.0, math.radians(1), math.radians(1)])      # knob units
PRIOR = np.array([[2.7, 0, 0], [0, 0.9, 0], [0, 0, .33]])     # rough effect of each knob


@dataclass
class Practice:
    """The average of a few balls bowled with the same settings on an imperfect machine."""
    speed: float
    length: float
    line: float
    scatter: float                             # spread in length, m
    balls: list


def practise(d, p, cond, body, seeds):
    rs = [bowl(d, p, cond, body, real=Realism(1.0, s)) for s in seeds]
    ok = [r for r in rs if r.ok and -60 < r.length < 18]
    if len(ok) < len(rs):
        return None
    # medians, so that one ball that slips does not drag the correction
    return Practice(float(np.median([r.speed for r in ok])), float(np.median([r.length for r in ok])),
                    float(np.median([r.at_stumps[1] for r in ok])), float(np.std([r.length for r in ok])), ok)


def seat_seam(d, p, cond, body, rounds=5, balls=6):
    """Learns how to hold the seam so that it comes out square to the spin axis and stays stable in the air."""
    ax, best = np.array(p.axis if p.axis is not None else (0, 1.0, 0)), (1e9, None)
    for _ in range(rounds):
        rs = [r for r in (bowl(d, replace(p, axis=tuple(ax)), cond, body, real=Realism(1.0, s)) for s in range(balls)) if r.ok]
        if not rs:
            break
        w = float(np.median([r.wobble for r in rs]))
        if w < best[0]:
            best = (w, tuple(float(v) for v in ax))
        ax = ax + .8*np.median([r.seat_error for r in rs], 0)
        ax /= np.linalg.norm(ax)
    return best[1] or tuple(ax)


def learn(d, cond=None, body=Body(), max_rounds=26, per_round=5, log=None, start=None):
    """Returns (best Params, best Practice, list of every Practice)."""
    p0 = start or Params.guess(d, body)
    axis = p0.axis if p0.axis is not None else seat_seam(d, p0, cond, body)
    x = np.array([p0.omega, p0.release, p0.yaw])/SCALE
    history = []
    want = np.array([d.speed, d.length, d.line])

    def ball(x):
        r = practise(d, Params(*(x*SCALE), axis), cond, body, range(per_round))
        if r is None:
            return None
        history.append(r)
        if log:
            log(f"  round {len(history):2d}: {r.speed:6.1f} km/h  length {r.length:6.2f} m  line {r.line:+.3f} m  (scatter {r.scatter:.2f} m)")
        return np.array([r.speed, r.length, r.line]) - want

    e = ball(x)
    if e is None:
        raise RuntimeError(f"{d.name}: the ball slips at this speed")
    best = (np.abs(e/TOL).max(), x, e, history[-1])
    B = PRIOR.copy()
    while best[0] > 1 and len(history) < max_rounds:
        step = np.clip(np.linalg.solve(B, -best[2]), [-5, -6, -4], [5, 6, 4])
        if len(history) % 5 == 4:              # stuck on a bump: look around instead
            step = step*.5 + np.random.default_rng(len(history)).normal(0, [.15, .25, .1])
        xn = best[1] + step
        en = ball(xn)
        if en is None:
            B *= 1.5
            continue
        Bn = B + .7*np.outer(en - best[2] - B @ step, step)/(step @ step)
        if np.linalg.cond(Bn) < 60 and np.all(np.diag(Bn) > .25*np.diag(PRIOR)):
            B = Bn
        s = np.abs(en/TOL).max()
        if s < best[0]:
            best = (s, xn, en, history[-1])
    return Params(*(float(v) for v in best[1]*SCALE), axis), best[3], history
