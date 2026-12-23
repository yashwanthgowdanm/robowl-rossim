"""The five-finger hand: TetherIA's Aero Hand Open (Apache-2.0), strengthened for bowling.

Kept from the open-source hand: bones, meshes, joint layout and the flexor cable routing.
Changed ("strengthened"): flexor motors are far stronger and sit in the forearm as
quasi-direct drives (low reflected inertia), and each finger gains an extensor cable,
as in a human hand, because the stock return springs open much too slowly to let go of
a ball in a few milliseconds.
"""
import copy
import math
import xml.etree.ElementTree as ET
from pathlib import Path

DIR = Path(__file__).resolve().parent/"assets"/"aero_hand"
FINGERS = ["if", "mf", "rf", "pf", "th"]
LONG = {"if": "index", "mf": "middle", "rf": "ring", "pf": "pinky"}
# peak cable pull, N (stock hand: roughly 10 N at the fingertip)
FLEX_N = {"if": 700., "mf": 700., "rf": 700., "pf": 500., "th": 900.}
EXT_NM = 3.0                       # extensor torque per joint, N·m
CMC_NM = 6.0                       # thumb opposition motor, N·m
ROTOR = 3e-5                       # reflected inertia per joint (stock: 1.6e-3)
FLEXOR = {"if": "if_tendon0", "mf": "mf_tendon0", "rf": "rf_tendon0", "pf": "pf_tendon0", "th": "th_tendon2"}


def joints(side, f):
    if f == "th":
        return [f"{side}_thumb_{j}" for j in ("cmc_flex", "mcp", "ip")]
    return [f"{side}_{LONG[f]}_{j}" for j in ("mcp_flex", "pip", "dip")]


def load(side, active):
    """Returns (palm element, asset elements, default class element, tendons, equalities, contact geom names).

    An inactive hand keeps its looks but loses its joints, tendons and contacts.
    """
    root = ET.parse(DIR/f"{side}_hand.xml").getroot()
    p = side[0] + "h_"
    for e in root.iter():                            # both hands share class names; make them unique
        for a in ("class", "childclass"):
            if e.get(a):
                e.set(a, p + e.get(a))
    cls = [d for d in root.find("default")][0]
    for g in cls.iter('geom'):
        g.attrib.pop('material', None)
    assets = []
    for m in root.find("asset").findall("mesh"):
        m = copy.deepcopy(m)
        m.set("name", p + m.get("name"))
        m.set("file", str(DIR/"assets"/m.get("file")))
        m.attrib.pop("content_type", None)
        assets.append(m)
    palm = next(b for b in root.iter("body") if b.get("name") == "palm")
    palm.set("childclass", cls.get("class"))
    tips = []
    for b in palm.iter("body"):
        b.set("name", p + b.get("name"))
        k = 0
        for g in list(b.findall("geom")):
            vis = g.get("class") == p + "visual"
            if g.get("mesh"):
                g.set("mesh", p + g.get("mesh"))
                tip = "tip_link" in g.get("mesh")
                g.set("material", "pad" if tip else "shell" if "proximal" in g.get("mesh") or "frame" in g.get("mesh") else "joint")
                g.set("group", "0")
            elif vis:                                # cable pulleys: needed for routing, hidden
                g.set("group", "4")
                g.set("name", p + g.get("name"))
            else:
                g.set("name", p + (g.get("name") or f"{b.get('name')}_c{k}")); k += 1
                g.set("group", "4"); g.set("contype", "0"); g.set("conaffinity", "0")
                g.set("density", "0")
                tips.append(g.get("name"))
        for s in b.findall("site"):
            s.set("name", p + s.get("name")); s.set("group", "5")
        for j in list(b.findall("joint")):
            if active:
                j.set("armature", str(ROTOR)); j.set("damping", "0.004"); j.set("frictionloss", "0.02")
                j.set("solreflimit", ".0008 1"); j.set("solimplimit", ".98 .999 .001")
            else:
                b.remove(j)
                if "mcp_flex" in j.get("name") or "pip" in j.get("name") or "dip" in j.get("name"):
                    a = math.radians(16)             # relaxed curl
                    q = [float(x) for x in (b.get("quat") or "1 0 0 0").split()]
                    c, s_ = math.cos(a/2), math.sin(a/2)
                    b.set("quat", " ".join(f"{v:.6f}" for v in (q[0]*c - q[1]*s_, q[0]*s_ + q[1]*c, q[2]*c + q[3]*s_, q[3]*c - q[2]*s_)))
    palm.insert(0, ET.fromstring('<inertial pos="0 0 .05" mass=".30" diaginertia="4.2e-4 4.6e-4 1.6e-4"/>'))
    ten, eq = [], []
    if active:
        for t in root.find("tendon"):
            t.set("name", p + t.get("name"))
            for e in t:
                for a in ("site", "geom", "sidesite"):
                    if e.get(a):
                        e.set(a, p + e.get(a))
            t.set("group", "4")
            ten.append(t)
        for f in FINGERS:
            fx = ET.Element("fixed", name=f"{p}{f}_ext")
            for j in joints(side, f):
                ET.SubElement(fx, "joint", joint=j, coef="-1")
            ten.append(fx)
        eq = [copy.deepcopy(e) for e in root.find("equality")]
        for e in eq:
            e.set("solref", "0.002 1")
    return palm, assets, cls, ten, eq, (tips if active else [])


def actuators(side):
    p = side[0] + "h_"
    out = []
    for f in FINGERS:
        out.append(ET.Element("motor", name=f"{f}_flex", tendon=p + FLEXOR[f], ctrlrange=f"{-FLEX_N[f]} 0", ctrllimited="true"))
        out.append(ET.Element("motor", name=f"{f}_ext", tendon=f"{p}{f}_ext", ctrlrange=f"0 {EXT_NM}", ctrllimited="true"))
    out.append(ET.Element("motor", name="th_mcpflex", tendon=p + "th_tendon1", ctrlrange=f"{-FLEX_N['th']} 0", ctrllimited="true"))
    out.append(ET.Element("motor", name="th_cmc", joint=f"{side}_thumb_cmc_abd", ctrlrange=f"{-CMC_NM} {CMC_NM}", ctrllimited="true"))
    return out
