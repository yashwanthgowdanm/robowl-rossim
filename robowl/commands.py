"""Plain-English bowling orders -> a Delivery and match Conditions.

    "bowl an outswinger at 110 on off stump"
    "yorker, 120 k, old ball, leg stump"
    "leg break on a dusty pitch, release at 2.2 metres"
"""
import re
from .deliveries import REPERTOIRE
from .physics import Conditions

NAMES = [                                    # first match wins, so specific names come first
    ("reverse swing", r"reverse"),
    ("outswinger", r"out\s*-?\s*swing"),
    ("inswinger", r"in\s*-?\s*swing"),
    ("off-cutter", r"off\s*-?\s*cut"),
    ("leg-cutter", r"leg\s*-?\s*cut"),
    ("off-break", r"off\s*-?\s*(break|spin)"),
    ("leg-break", r"leg\s*-?\s*(break|spin)"),
    ("bouncer", r"bouncer|short ball"),
    ("yorker", r"yorker"),
    ("seam-up", r"seam|straight|stock|fast ball|pace"),
]
LENGTHS = [("yorker", 1.0), ("full", 3.5), ("good length", 6.0), ("back of a length", 7.5), ("short", 9.5)]


def parse(text):
    """Returns (Delivery, Conditions, arm) where arm is "left", "right" or None. Raises ValueError if no delivery is recognised."""
    t = text.lower()
    name = next((n for n, rx in NAMES if re.search(rx, t)), None)
    if name is None:
        raise ValueError(f"no delivery recognised in {text!r}. Known: {', '.join(REPERTOIRE)}")
    d = REPERTOIRE[name]
    m = re.search(r"\b(left|right)[- ]?(?:arm|hand|handed)?\b(?!\s*stump)", t)
    arm = m[1] if m else None

    m = re.search(r"(?:height|release\w*(?: at)?|from)\s*(?:of |at )?(\d\.\d+|\d)\s*m?", t)
    if m:
        d = d.with_(height=float(m[1]))
        t = t[:m.start()] + t[m.end():]
    m = re.search(r"(\d{2,3}(?:\.\d+)?)\s*(mph|miles)?", t)
    if m:
        d = d.with_(speed=float(m[1])*(1.609 if m[2] else 1))
    for key, L in LENGTHS:
        if re.search(rf"\b{key}\b", t) and not (key == "short" and name == "bouncer"):
            d = d.with_(length=L)
            break
    if re.search(r"outside off", t):
        d = d.with_(line=0.30)
    elif re.search(r"off[- ]stump", t):
        d = d.with_(line=0.095)
    elif re.search(r"leg[- ]stump", t):
        d = d.with_(line=-0.095)
    elif re.search(r"middle[- ]stump|at the stumps", t):
        d = d.with_(line=0.0)
    if re.search(r"\b(old|worn|rough|scuffed)\b", t):
        d = d.with_(roughness=0.95)
    elif re.search(r"\bnew ball\b", t):
        d = d.with_(roughness=0.05)
    pitch = "green" if re.search(r"\bgreen", t) else "dust" if re.search(r"\b(dust|dry|turning|crack)", t) else "hard"
    c = Conditions(pitch=pitch, roughness=d.roughness)
    if re.search(r"\bhumid|\bmuggy", t):
        c.humidity = 0.9
    return d, c, arm
