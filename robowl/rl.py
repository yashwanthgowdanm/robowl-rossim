"""Reinforcement learning of the bowling skill.

practice (aim.py) tunes one target at a time. Here the robot learns a policy: given any
speed, length, line and release height near a delivery's usual range, which shoulder speed,
release angle and waist rotation to use, first time, with no practice ball.

It is model-based RL on one-step episodes. Each iteration bowls a batch at random targets
with exploration noise on an imperfect machine (aim.Realism), fits a model of outcome against
action to everything bowled near the current policy, then improves the policy against
that model. Fitting is robust, so balls that slip do not distort it.

    python -m robowl.rl                # retrain everything (about 15 min on 2 cores)
"""
import json
import math
import sys
from dataclasses import asdict
from multiprocessing import Pool, cpu_count
from pathlib import Path
import numpy as np
from .aim import SCALE, learn, seat_seam
from .deliveries import REPERTOIRE
from .model import Body
from .sim import Params, Realism, bowl

BOOK = Path(__file__).resolve().parent.parent/"policy.json"
SPREAD = np.array([7.0, 2.0, 0.20, 0.07])           # context range: km/h, m, m, m
EXPLORE = np.array([0.35, 0.6, 0.35])               # action noise in knob units
SIGMA = np.array([1.5, 0.5, 0.08])                  # what counts as one unit of miss


def features(a, h):
    """a: action offset from base (3), h: height offset."""
    return np.array([1, a[0], a[1], a[2], h, a[1]*a[1], a[0]*a[1]])


def fit(X, Y, w0=None):
    """Robust ridge regression of outcomes on features."""
    W = np.empty((Y.shape[1], X.shape[1]))
    reg = np.diag([1e-6, .02, .02, .02, .02, .4, .4])*len(X)/50
    for j in range(Y.shape[1]):
        w = np.ones(len(X))
        for _ in range(12):
            b = np.linalg.solve(X.T*w @ X + reg, X.T*w @ Y[:, j])
            r = Y[:, j] - X @ b
            s = 1.4826*np.median(np.abs(r)) + 1e-6
            w = 1/(1 + (r/(1.5*s))**2)
        W[j] = b
    return W


def act(W, want, h, a0=None):
    """Policy: the action whose predicted outcome is the target (damped Newton)."""
    a = np.zeros(3) if a0 is None else a0.copy()
    for _ in range(25):
        e = want - W @ features(a, h)
        J = np.column_stack([W[:, 1] + W[:, 6]*a[1], W[:, 2] + 2*W[:, 5]*a[1] + W[:, 6]*a[0], W[:, 3]])
        if abs(J[1, 1]) < .25:
            J[1, 1] = .25
        a = np.clip(a + np.clip(np.linalg.solve(J/SIGMA[:, None] + 1e-6*np.eye(3), e/SIGMA), -2, 2)*.7, [-6, -9, -5], [6, 9, 5])
    return a


def reward(e):
    return float(-np.mean(np.minimum(np.abs(e/SIGMA), 4)))


def train(name, side, iters=5, batch=44, seed=0, start=None, log=None):
    rng = np.random.default_rng(seed)
    d0, b = REPERTOIRE[name], Body(side=side)
    p, _, _ = learn(d0, body=b, max_rounds=6, start=start)
    p.axis = seat_seam(d0, p, None, b)                   # fine-tune the grip at the learned action
    base = np.array([p.omega, p.release, p.yaw])/SCALE
    want0 = np.array([d0.speed, d0.length, d0.line])
    W = np.zeros((3, 7)); W[:, 0] = want0; W[0, 1], W[1, 2], W[2, 3] = 2.7, .9, .33
    X, Y, curve = [], [], []
    for it in range(iters + 1):
        R, last = [], it == iters
        for k in range(batch if not last else 30):
            ctx = rng.uniform(-1, 1, 4)*SPREAD
            want, h = want0 + ctx[:3], ctx[3]
            a = act(W, want, h) + (0 if last else 1)*EXPLORE*rng.normal(size=3)
            d = d0.with_(speed=want[0], length=want[1], line=want[2], height=d0.height + h)
            r = bowl(d, Params(*((base + a)*SCALE), p.axis), None, b, real=Realism(1, int(rng.integers(1 << 30))))
            if not r.ok or not -40 < r.length < 18.5:
                R.append(-4.0); continue
            y = np.array([r.speed, r.length, r.at_stumps[1]])
            R.append(reward(y - want))
            X.append(features(a, h)); Y.append(y)
        curve.append(float(np.mean(R)))
        if log:
            log(f"{name} {side} iteration {it}: mean reward {curve[-1]:.3f}")
        if not last:
            n = 3*batch                                  # recent balls only: they are near the current policy
            W = fit(np.array(X[-n:]), np.array(Y[-n:]))
    E = np.array(Y[-30:])
    return dict(base=base.tolist(), axis=list(p.axis), W=W.tolist(), curve=curve, balls=iters*batch)


def _job(a):
    name, side, start = a
    try:
        return name, side, train(name, side, start=start, seed=abs(hash((name, side))) % 1000)
    except Exception as e:                               # noqa: BLE001 - report and carry on with the others
        return name, side, repr(e)


def policy_params(name, side, d, book=None):
    """First-time parameters for a target, or None if this skill has not been learned."""
    book = book or load()
    k = f"{name}|{side}"
    if k not in book:
        return None
    q = book[k]
    d0 = REPERTOIRE[name]
    a = act(np.array(q["W"]), np.array([d.speed, d.length, d.line]), d.height - d0.height)
    x = (np.array(q["base"]) + a)*SCALE
    return Params(*(float(v) for v in x), tuple(q["axis"]))


_book = None


def load():
    global _book
    if _book is None:
        _book = json.loads(BOOK.read_text()) if BOOK.exists() else {}
    return _book


def main():
    starts = {}
    old = load()
    for k, q in old.items():
        n, s = k.split("|")
        starts[(n, s)] = Params(*(float(v) for v in np.array(q["base"])*SCALE), tuple(q["axis"]))
    want = sys.argv[1:] or list(REPERTOIRE)
    book = dict(old)
    with Pool(cpu_count()) as P:
        for n, s, q in P.imap_unordered(_job, [(n, s, starts.get((n, s))) for n in want for s in ("right", "left")]):
            if isinstance(q, str):
                print(n, s, "failed:", q, flush=True); continue
            book[f"{n}|{s}"] = q
            print(f"{n:14s} {s:5s} reward {q['curve'][0]:.2f} -> {q['curve'][-1]:.2f}", flush=True)
            BOOK.write_text(json.dumps(book))


if __name__ == "__main__":
    main()
