"""The bowling repertoire: each delivery is a grip, a wrist position and a target.

palm    : which way the palm faces at release, degrees. 0 = at the batter (pure backspin),
          + towards the off side (spin turns in), - towards the leg side (spin turns away).
          One mechanism, as in a person's hand: the fingers always drag over the top of the
          ball, and turning the forearm decides which way that spins it.
seam    : seam angle in degrees, + points to the off side (bowler's left)
fingers : fingers on the ball besides the thumb (if index, mf middle, rf ring)
flick   : how hard the fingers whip through at release, 0-1
snap    : wrist flexion speed at release, rad/s
length  : distance of the bounce in front of the stumps, m
line    : y where the ball should cross the stumps, m (+ is off side)
"""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Delivery:
    name: str
    speed: float            # km/h at release
    length: float = 6.0
    line: float = 0.0
    seam: float = 0.0
    palm: float = 0.0
    fingers: tuple = ("if", "mf")
    flick: float = 0.1
    drag: float = 0.12      # fraction of finger pull kept on while the ball leaves
    drag_ms: float = 40.0   # and for how long after the thumb opens
    snap: float = 8.0
    height: float = 2.10    # release height, m
    roughness: float = 0.1
    blurb: str = ""

    def with_(self, **k):
        return replace(self, **k)


REPERTOIRE = {d.name: d for d in [
    Delivery("seam-up", 112, 6.0, blurb="seam upright, two fingers behind it"),
    Delivery("outswinger", 108, 5.0, 0.10, seam=20, blurb="seam angled to the slips"),
    Delivery("inswinger", 108, 5.0, 0.0, seam=-20, blurb="seam angled to fine leg"),
    Delivery("reverse swing", 118, 3.5, 0.0, seam=20, roughness=0.95, blurb="old ball, outswing grip, swings in"),
    Delivery("yorker", 116, 1.0, blurb="bounces at the batter's toes"),
    Delivery("bouncer", 118, 10.0, blurb="short, climbs over the stumps"),
    Delivery("off-cutter", 92, 5.5, palm=75, drag_ms=24, snap=0, blurb="fingers cut down the off side"),
    Delivery("leg-cutter", 92, 5.5, palm=-65, blurb="fingers cut down the leg side"),
    Delivery("off-break", 76, 4.5, palm=55, drag=.07, drag_ms=24, fingers=("if", "mf", "rf"), snap=0, blurb="three-finger spin, turns in"),
    Delivery("leg-break", 74, 4.5, palm=-100, drag=.04, fingers=("if", "mf", "rf"), snap=0, blurb="wrist turned over, turns away"),
]}
