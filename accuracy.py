#!/usr/bin/env python3
"""How accurate is the robot? Bowls every delivery with each arm on an imperfect machine.

    python accuracy.py [balls per delivery] [realism 0-2]
"""
import sys
from multiprocessing import Pool
import numpy as np
from robowl.commands import parse
from robowl.deliveries import REPERTOIRE
from robowl.play import Robot


def job(a):
    name, side, n, level = a
    d, c, _ = parse(name)
    rb = Robot(side, realism=level, seed=11, see=False)
    rs = [rb.bowl(d, c).result for _ in range(n)]
    return name, side, d, [r for r in rs if r.ok], n


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    level = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    print(f"{'':16s}{'speed km/h':>14s}{'length m (wanted)':>22s}{'line cm (wanted)':>20s}{'spin rpm':>10s}{'swing cm':>10s}{'turn':>7s}{'hits':>7s}{'lost':>6s}")
    with Pool() as P:
        for name, side, d, rs, k in P.imap(job, [(x, s, n, level) for x in REPERTOIRE for s in ("right", "left")]):
            f = lambda g: np.array([g(r) for r in rs])
            v, L, Y = f(lambda r: r.speed), f(lambda r: r.length), 100*f(lambda r: r.at_stumps[1])
            mad = lambda x: 1.4826*np.median(np.abs(x - np.median(x)))
            print(f"{name:14s}{side[0].upper():2s}{np.median(v):8.1f} ±{mad(v):3.1f}{np.median(L):10.2f} ±{mad(L):4.2f} ({d.length:4.1f}){np.median(Y):+8.0f} ±{mad(Y):3.0f} ({100*d.line:+3.0f}){np.median(f(lambda r: r.rpm)):10.0f}"
                  f"{100*np.median(f(lambda r: r.swing)):+10.0f}{np.median(f(lambda r: r.turn)):+7.1f}{sum(r.hit for r in rs):4d}/{k}{k - len(rs):5d}", flush=True)
