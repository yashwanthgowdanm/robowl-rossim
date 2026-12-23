#!/usr/bin/env python3
"""Tell Robowl what to bowl.

  python bowl.py "outswinger at 108 on off stump"
  python bowl.py "leg break on a dusty pitch with the left arm" --view
  python bowl.py "yorker" --balls 10            how consistent is it?
  python bowl.py --listen                       speak the order
  python bowl.py --wav order.wav                order from a recording
  python bowl.py --list
"""
import argparse
import time
import numpy as np
from robowl.commands import parse
from robowl.deliveries import REPERTOIRE
from robowl.play import Robot
from robowl.sim import get_model


def report(b):
    r, d, c = b.result, b.delivery, b.cond
    eye = "" if b.sight is None else f"\n  by eye      stumps found, aim turned {np.degrees(b.sight.bearing):+.2f} deg" if b.sight.found else "\n  by eye      stumps not found"
    print(f"""
  {d.name}, {b.body.side} arm, {c.pitch} pitch{eye}
  release     {r.speed:6.1f} km/h at {r.height:.2f} m
  spin        {r.rpm:6.0f} rpm, seam {r.seam_angle:+.0f} deg
  pitched     {r.length:6.2f} m from the stumps (wanted {d.length:.2f}){'  full toss' if r.flight.full_toss else ''}
  swing/drift {100*r.swing:+6.1f} cm in the air   (+ away from a right-hander)
  turn        {r.turn:+6.2f} deg off the pitch
  at stumps   {100*r.at_stumps[1]:+6.1f} cm from middle (wanted {100*d.line:+.0f}), {r.at_stumps[2]:.2f} m high -> {'HITS' if r.hit else 'misses'}
  motors      shoulder {r.peak_torque['b_sh_pitch']:.0f} N·m, trunk {r.peak_torque['trunk']:.0f} N·m, grip {r.grip_force:.0f} N
  elbow       {r.elbow_ext:6.1f} deg of straightening (legal limit 15)""")


def view(b, slow=0.35):
    import mujoco
    import mujoco.viewer
    r = b.result
    m = get_model(True, b.cond.pitch, b.body)
    D = mujoco.MjData(m)
    with mujoco.viewer.launch_passive(m, D) as v:
        v.cam.lookat[:], v.cam.distance, v.cam.azimuth, v.cam.elevation = (6, 0, 1), 11, 130, -14
        while v.is_running():
            t0 = time.time()
            for t, q in zip(r.times, r.qpos):
                while (time.time() - t0)*slow < t and v.is_running():
                    time.sleep(.001)
                if (time.time() - t0)*slow - t > .01:
                    continue
                D.qpos[:] = q
                mujoco.mj_forward(m, D)
                v.sync()
            time.sleep(1)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("order", nargs="?")
    a.add_argument("--arm", choices=("left", "right")); a.add_argument("--balls", type=int, default=1)
    a.add_argument("--listen", action="store_true"); a.add_argument("--wav")
    a.add_argument("--view", action="store_true"); a.add_argument("--list", action="store_true")
    a.add_argument("--realism", type=float, default=1.0, help="0 perfect machine, 1 good hardware, 2 cheap hardware")
    a.add_argument("--height", type=float, default=1.75, help="body height in metres")
    a.add_argument("--mass", type=float, default=75.0, help="body weight in kg")
    a.add_argument("--seed", type=int)
    o = a.parse_args()
    if o.list:
        for d in REPERTOIRE.values():
            print(f"  {d.name:14s} {d.speed:4.0f} km/h  {d.blurb}")
        return
    if o.listen or o.wav:
        from robowl import voice
        o.order = voice.from_mic() if o.listen else voice.from_wav(o.wav)
        print(f'Heard: "{o.order}"')
    if not o.order:
        a.error('give an order, e.g. "bowl a yorker"')
    try:
        d, c, arm = parse(o.order)
    except ValueError as e:
        raise SystemExit(str(e))
    rb = Robot(o.arm or arm or "right", o.height, o.mass, o.realism, seed=o.seed)
    balls = []
    for _ in range(max(1, o.balls)):
        b = rb.bowl(d, c, record=o.view and o.balls == 1, log=print)
        for n in b.notes:
            print("Note:", n)
        if not b.result.ok:
            print("The ball slipped:", b.result.note)
            continue
        balls.append(b)
        report(b) if o.balls == 1 else print(f"  {b.result.speed:6.1f} km/h  length {b.result.length:5.2f} m  line {100*b.result.at_stumps[1]:+5.0f} cm  {'HITS' if b.result.hit else ''}")
    if o.balls > 1 and balls:
        L, Y = [b.result.length for b in balls], [100*b.result.at_stumps[1] for b in balls]
        print(f"\n  length {np.mean(L):.2f} m, spread {np.std(L):.2f} m   line {np.mean(Y):+.0f} cm, spread {np.std(Y):.0f} cm   hits {sum(b.result.hit for b in balls)}/{len(balls)}")
    if o.view and balls:
        view(balls[0])


if __name__ == "__main__":
    main()
