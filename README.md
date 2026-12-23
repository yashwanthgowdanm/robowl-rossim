# Robowl

A simulated robot the size of an average person that bowls a cricket ball with a real
five-finger hand. Two arms, either can bowl. Order a ball on its touchscreen, by voice, or
from the command line.

**[Try the live simulator](__PAGES__)** - it runs the real physics in your browser, nothing to install.

[![The web simulator](docs/assets/preview.jpg)](__PAGES__)

[Demo video](media/robowl_demo.mp4)

## The web simulator

`docs/` is a complete simulator that runs in any modern browser: the same MuJoCo model,
controller, learned skills and ball physics as the Python code, compiled to WebAssembly.
Pick the arm, the delivery, where it should land, speed, release height, ball wear, pitch,
weather and the robot's body size, then press Bowl. Each ball is simulated from scratch in
about 2 seconds and replayed in 3D with five camera views.

To run it on your own computer:

    python -m http.server --directory docs 8000      # then open http://localhost:8000

To publish it with GitHub Pages: Settings > Pages > Deploy from a branch > `main`, folder `/docs`.

After changing the model, controller, deliveries or training, run `python web/export.py` to
refresh `docs/data/`. `tests/test_web.py` checks that the browser builds the same robot and
gets the same ball flight and actions as Python.

The web version leaves out two things that need Python: the camera that finds the stumps
(the browser robot stands square to them) and offline voice orders (typed orders work).

## Run it

    pip install -r requirements.txt
    python -m robowl.server                 # the touchscreen app (Python version): open http://localhost:8000
    python -m robowl.server --lan           # also from a tablet on the same network (no password: home networks only)
    python bowl.py "leg break on a dusty pitch with the left arm"
    python bowl.py "outswinger at 108 on off stump" --view       # live 3D window (on a Mac use mjpython)
    python bowl.py "yorker" --balls 10      # how consistent is it?
    python accuracy.py                      # accuracy table for everything
    python -m pytest

The microphone button works at http://localhost:8000. Browsers block microphones on plain
http pages opened from another device, so on a tablet use taps.

## What is in it

| Part | File | How |
|---|---|---|
| Body | `robowl/model.py` | 1.75 m, 75 kg by default; standard human segment ratios (Winter). 7-joint arms, moving waist and trunk, standing on a fixed base |
| Hands | `robowl/hand.py` | TetherIA Aero Hand Open, left and right: 16 joints, flexor cables routed as in the real hand. Strengthened: see below |
| Control | `robowl/mpc.py`, `sim.py` | Model predictive control at 1 kHz with torque and speed limits for every motor |
| Ball physics | `robowl/physics.py` | Swing, reverse swing, lift and drag from published wind-tunnel data; air from temperature, humidity and altitude |
| Imperfect hardware | `Realism` in `sim.py` | Timing scatter, encoder noise, torque ripple, gear play, friction and ball-seating variation |
| Learning | `robowl/rl.py`, `aim.py` | Model-based reinforcement learning of a policy for any speed, length, line and height. `aim.py` practises one ball at a time, used for new body sizes |
| Eye | `robowl/vision.py` | Finds the stumps in the head camera with OpenCV and turns the waist to face them |
| Touchscreen | `robowl/server.py`, `web/` | Runs the real simulation; also shown on the robot's back |
| Voice | `robowl/voice.py` | Offline recognition with a small cricket vocabulary |
| ROS 2 | `ros2/robowl_ros` | Order topic in; joint states, ball, path and stumps out |
| Web simulator | `docs/`, `web/export.py` | MuJoCo WebAssembly and three.js; the controller, flight model and policy ported to JavaScript |

## How it bowls

The ball is held only by friction and finger force. At release the thumb opens, and the ball
rolls out under the fingertips, which spins it. Turning the forearm decides which way: palm to
the batter gives backspin, palm to the side gives off-spin or leg-spin. Nothing sets the speed
or spin directly.

## Accuracy, 30 balls each, realistic hardware

Median and typical spread. Line and swing: + is away from a right-handed batter.

```
                    speed km/h     length m (wanted)    line cm (wanted)  spin rpm  swing cm   turn   hits  lost
seam-up       R    112.1 ±0.3      5.92 ±0.73 ( 6.0)      +2 ±  9 ( +0)      1882        -2   +0.0   3/30    0
seam-up       L    112.1 ±0.4      5.73 ±0.49 ( 6.0)      +1 ±  7 ( +0)      1929        +0   +0.2   2/30    0
outswinger    R    108.1 ±0.2      4.92 ±0.90 ( 5.0)      +9 ±  6 (+10)      1801       +30   -0.4  15/30    0
outswinger    L    107.9 ±0.3      5.40 ±0.80 ( 5.0)     +13 ±  6 (+10)      1845       +26   -0.2   5/30    0
inswinger     R    108.1 ±0.3      4.71 ±1.27 ( 5.0)      -3 ±  7 ( +0)      1841       -28   +0.4  15/30    0
inswinger     L    108.1 ±0.3      4.95 ±1.23 ( 5.0)      -1 ±  5 ( +0)      1776       -30   +0.2  14/30    0
reverse swing R    118.0 ±0.5      3.42 ±0.86 ( 3.5)      -2 ±  5 ( +0)      2055       -27   -0.5  20/30    0
reverse swing L    118.0 ±0.3      3.79 ±2.32 ( 3.5)      +1 ±  4 ( +0)      2080        -6   -0.4  18/30    0
yorker        R    116.0 ±0.3      0.78 ±0.90 ( 1.0)      -0 ±  9 ( +0)      1963        -2   -0.0  29/30    0
yorker        L    116.0 ±0.3      1.14 ±1.34 ( 1.0)      -1 ±  5 ( +0)      2022        +1   +0.1  28/30    0
bouncer       R    118.1 ±0.4      9.96 ±0.22 (10.0)      -3 ± 12 ( +0)      2033        -0   +0.0   0/30    0
bouncer       L    117.9 ±0.3     10.08 ±0.39 (10.0)      -1 ±  8 ( +0)      2067        +0   -0.0   0/30    0
off-cutter    R     92.0 ±0.2      5.44 ±0.40 ( 5.5)      +2 ±  7 ( +0)      1458        +4   -3.4  10/30    0
off-cutter    L     91.9 ±0.3      5.33 ±0.88 ( 5.5)      +3 ± 10 ( +0)      1384        -2   -3.2  14/30    0
leg-cutter    R     91.9 ±0.5      5.20 ±1.24 ( 5.5)      +8 ± 20 ( +0)      1236        -3   +2.8   9/30    0
leg-cutter    L     92.1 ±0.3      5.29 ±0.92 ( 5.5)      -4 ± 11 ( +0)      1310        -9   +2.8  10/30    0
off-break     R     75.9 ±0.2      4.63 ±0.62 ( 4.5)      -1 ±  6 ( +0)      1022       +14   -3.0  28/30    0
off-break     L     76.2 ±0.4      4.71 ±0.65 ( 4.5)      +5 ± 11 ( +0)       657       +32   -1.5  23/30    0
leg-break     R     74.1 ±0.5      4.71 ±1.01 ( 4.5)      +2 ± 12 ( +0)      1042        +3   +3.5  18/30    0
leg-break     L     74.0 ±0.3      4.48 ±0.48 ( 4.5)      +4 ±  6 ( +0)      1130       +30   +3.3  25/30    0
```

## What it says about building one

* **The fingertips, not the motors, limit accuracy.** Halving or doubling the motor, sensor and
  timing noise left the length spread at about 0.8-0.9 m. The ball rolling off the fingers
  amplifies tiny differences. Fingertip shape and material is the thing to prototype first.
* **Timing:** 1 ms late lands the 116 km/h yorker 2.6 m shorter; 1 ms early, 3.5 m fuller.
* **Motors at 116 km/h:** shoulder about 130 N·m and 4 kW, trunk about 1050 N·m, waist 460 N·m.
  The arm pulls on the body hard; a real one must be bolted down.
* **Grip:** up to about 480 N at a single contact (pace) and 700 N (spin). The stock Aero Hand gives
  roughly 10 N at a fingertip, so it cannot bowl. This hand keeps its shape and cable layout but
  needs far stronger forearm motors, stronger cables, and an added extensor cable per finger.
* The elbow stays locked: under 1 degree of straightening against a limit of 15.

## Sources for the ball physics

* Review and reassessment of the aerodynamics of cricket ball swing, *Flow*, 2024 - swing
  coefficients, switch speeds, worn balls, lift (Sayers and Hill, Barton, Bentley quoted there).
  https://www.cambridge.org/core/product/389B2E66A420FF51FAB3EC2186AFE0AE/core-reader
* Wind-tunnel study of an SG Test ball, *Flow*, 2023 - drag, loss of speed. https://doi.org/10.1017/flo.2023.12
* Howard, *Cricket Ball Bounce*, Cambridge - pitch restitution and its scatter.
  https://www-geo.eng.cam.ac.uk/sites/default/files/howard.pdf

Checked by the tests: speed lost over a pitch is within 2 points of the published figures, and swing
and lift lie in the measured ranges.

## Limits

* Pitch friction, crater shape and seam movement off the pitch are estimates (marked EST in `physics.py`).
* Spin for pace balls is about 1,900 rpm. Human seamers are usually nearer 300-900 rpm.
* Left-arm reverse swing is weak (about 6 cm) and left-arm off-break turns about half as much as right-arm.
* The ROS 2 nodes have only been run against stand-ins, not on a real ROS 2 installation.
* Voice was tested with synthetic speech: US and British English 8-9 orders out of 9 fully right, Scottish 7,
  Caribbean 5. Not tested with real people or a live microphone.
* The eye has only seen simulated pictures. No batter, no run-up.
* A changed body size needs up to a minute or two of practice for each new order.

## Credits and licence

Robowl's own code is MIT licensed (`LICENSE`). Physics: MuJoCo (Apache-2.0). Graphics: three.js (MIT).
Hand model: Aero Hand Open by TetherIA (now Chestnut Robotics), from MuJoCo Menagerie, Apache-2.0; licence in
`robowl/assets/aero_hand/LICENSE`. TetherIA's printable hardware files are not included and may carry
different, non-commercial terms.
