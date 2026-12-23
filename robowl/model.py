"""Builds the MuJoCo model: an average-sized person's upper body, two arms, two hands.

World axes: x runs down the pitch from bowler to batter, y is to the bowler's
left (the off side for a right-handed batter), z is up.

Body proportions use the standard segment ratios from Winter's "Biomechanics and Motor
Control of Human Movement" (lengths as a fraction of height, masses as a fraction of weight).
With every arm joint at zero the arm points straight up with the palm facing the batter.
Joints of the bowling arm are named b_*, of the other arm o_*, whichever side each is on.
"""
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
import numpy as np
from . import hand

BALL_R, BALL_M = 0.036, 0.160
STUMPS_X = 18.90                                # release is above the popping crease
STUMP_H, STUMP_HALF_W = 0.711, 0.1143
BALL_IN_HAND = (0.050, 0.015, 0.112)            # seated ball centre from the wrist, palm forward (right hand)


@dataclass(frozen=True)
class Body:
    """A person's size. Defaults: an average adult, 1.75 m and 75 kg."""
    height: float = 1.75
    mass: float = 75.0
    side: str = "right"                          # bowling arm

    hip = property(lambda s: 0.530*s.height)
    shoulder = property(lambda s: 0.818*s.height)
    half_width = property(lambda s: 0.129*s.height)
    upper = property(lambda s: 0.186*s.height)
    fore = property(lambda s: 0.146*s.height)
    head_top = property(lambda s: s.height)
    m_upper = property(lambda s: 0.028*s.mass)
    m_fore = property(lambda s: 0.016*s.mass)
    m_trunk = property(lambda s: 0.50*s.mass)
    sign = property(lambda s: -1 if s.side == "right" else 1)     # y side of the bowling shoulder

    @property
    def reach(self):
        return self.upper + self.fore + BALL_IN_HAND[2]


ARM = ["lift", "waist", "trunk", "b_sh_yaw", "b_sh_roll", "b_sh_pitch", "b_elbow", "b_pron", "b_wr_dev", "b_wr_flex"]
OFF = ["o_sh_roll", "o_sh_pitch", "o_elbow", "o_pron"]
# joint: (peak torque N·m, no-load speed rad/s). Peak torque falls linearly to zero at no-load speed.
MOTOR = {"lift": (6000, 3), "waist": (600, 25), "trunk": (1800, 25), "b_sh_yaw": (400, 40), "b_sh_roll": (400, 40),
         "b_sh_pitch": (260, 95), "b_elbow": (170, 60), "b_pron": (45, 90), "b_wr_dev": (60, 80), "b_wr_flex": (60, 80),
         "o_sh_roll": (120, 40), "o_sh_pitch": (120, 40), "o_elbow": (60, 40), "o_pron": (20, 40)}


def _ball():
    """Sphere plus a raised, grippier stitched seam (ring of small capsules in the ball's x-y plane)."""
    n, rr, s = 24, BALL_R - 0.0007, []
    for k in range(n):
        a, b = 2*math.pi*k/n, 2*math.pi*(k+1)/n
        s.append(f'<geom name="seam{k}" type="capsule" fromto="{rr*math.cos(a):.5f} {rr*math.sin(a):.5f} 0 '
                 f'{rr*math.cos(b):.5f} {rr*math.sin(b):.5f} 0" size=".0015" class="seam"/>')
    for z in (-.0045, .0045):
        rv = math.sqrt(BALL_R**2 - z*z) - .0004
        for k in range(36):
            a, b = 2*math.pi*(k+.2)/36, 2*math.pi*(k+.7)/36
            s.append(f'<geom type="capsule" fromto="{rv*math.cos(a):.5f} {rv*math.sin(a):.5f} {z} '
                     f'{rv*math.cos(b):.5f} {rv*math.sin(b):.5f} {z}" size=".0008" class="vis" mass="0" material="stitch"/>')
    I = 0.4*BALL_M*BALL_R**2
    return f"""<body name="ball" pos="0 0 3"><freejoint name="ball"/>
      <inertial pos="0 0 0" mass="{BALL_M}" diaginertia="{I} {I} {I}"/>
      <geom name="ball" type="sphere" size="{BALL_R}" class="ball"/>{''.join(s)}</body>"""


def _grip_pairs(geoms, mu=1.0):
    """Hand-ball contacts, declared explicitly so friction can have its own reference.

    MuJoCo's friction constraint regulates J*qacc and drops the Jdot*qvel term. In a
    hand swinging at 35+ rad/s that term is ~100 g, and with ordinary contact settings the
    ball creeps out of the fingers however hard they squeeze. A very stiff friction
    damping (solreffriction) cuts that artefact to a millimetre or two.
    """
    out = []
    for f in geoms:
        seam = [f"seam{k}" for k in range(24)] if f.endswith("tip") else []
        for g, m in [("ball", mu)] + [(s, mu*1.2) for s in seam]:
            out.append(f'<pair geom1="{f}" geom2="{g}" condim="4" friction="{m} {m} .006 .0002 .0002" '
                       f'solref=".0006 1" solreffriction=".0002 1" solimp=".98 .998 .0002"/>')
    return "".join(out)


def _stumps():
    out = []
    for k, y in enumerate((-.095, 0, .095)):
        out.append(f"""<body name="stump{k}" pos="{STUMPS_X} {y} 0">
          <joint type="ball" stiffness="60" damping=".35"/>
          <geom type="capsule" fromto="0 0 .03 0 0 {STUMP_H-.018}" size=".0178" mass=".35" class="stump"/></body>""")
    for k, y in enumerate((-.0475, .0475)):
        out.append(f"""<body name="bail{k}" pos="{STUMPS_X} {y} {STUMP_H+.0075}"><freejoint/>
          <geom type="capsule" fromto="0 -.036 0 0 .036 0" size=".0065" mass=".02" class="stump"/></body>""")
    return "".join(out) + "".join(
        f'<geom type="capsule" fromto="-1.22 {y} 0 -1.22 {y} .69" size=".0178" class="vis" material="wood"/>' for y in (-.095, 0, .095))


PITCH_RGB = {"green": ".52 .60 .33", "hard": ".74 .64 .45", "dust": ".72 .55 .38"}


def _ground():
    ln = []
    def line(x, y, hx, hy):
        ln.append(f'<geom type="box" pos="{x} {y} .0035" size="{hx} {hy} .001" class="vis" material="line"/>')
    for s, sx in ((1, STUMPS_X), (-1, -1.22)):
        line(sx, 0, .025, 1.32)
        line(sx - s*1.22, 0, .025, 1.83)
        for y in (-1.32, 1.32):
            line(sx, y, 1.22, .025)
    return f"""<geom type="plane" size="80 80 1" material="grass" contype="8" conaffinity="0" friction=".6"/>
      <geom type="box" pos="{STUMPS_X/2-.6} 0 .001" size="11.4 1.53 .0015" class="vis" material="strip"/>{''.join(ln)}"""


def _arm(b, pre, sgn, hand_slot):
    """One 7-joint arm: shoulder 3, elbow 1, forearm roll 1, wrist 2 - the same set as a person's."""
    U, F = b.upper, b.fore
    full = pre == "b_"
    j = lambda n, axis, arm, extra="": f'<joint name="{pre}{n}" type="hinge" axis="{axis}" armature="{arm}" damping=".05" {extra}/>'
    yaw = j("sh_yaw", "0 0 1", ".05") if full else ""
    wr = (j("wr_dev", f"{-sgn} 0 0", ".002") + j("wr_flex", "0 1 0", ".002")) if full else ""
    return f"""
    <body name="{pre}sh" pos="0 {sgn*b.half_width} {b.shoulder-b.hip}">
      <inertial pos="0 0 0" mass="1.2" diaginertia=".003 .003 .003"/>{yaw}
      <geom type="sphere" size=".058" class="vis" material="joint"/>
      <body name="{pre}sh2"><inertial pos="0 0 0" mass=".5" diaginertia=".001 .001 .001"/>
        {j("sh_roll", f"{-sgn} 0 0", ".05")}
        <body name="{pre}upper">
          <inertial pos="0 0 {.436*U}" mass="{b.m_upper}" diaginertia="{b.m_upper*(.322*U)**2} {b.m_upper*(.322*U)**2} {b.m_upper*.04**2/2}"/>
          {j("sh_pitch", "0 1 0", ".04")}
          <geom type="cylinder" fromto="0 -.045 0 0 .045 0" size=".052" class="vis" material="joint"/>
          <geom type="cylinder" fromto="0 -.049 0 0 .049 0" size=".030" class="vis" material="accent"/>
          <geom type="ellipsoid" pos="0 0 {.46*U}" size=".047 .047 {.46*U}" class="vis" material="shell"/>
          <geom type="capsule" fromto="0 0 .03 0 0 {U-.02}" size=".030" class="vis" material="joint"/>
          <body name="{pre}fore" pos="0 0 {U}">
            <inertial pos="0 0 {.43*F}" mass="{b.m_fore*.75}" diaginertia="{b.m_fore*.75*(.303*F)**2} {b.m_fore*.75*(.303*F)**2} {b.m_fore*.03**2/2}"/>
            {j("elbow", "0 1 0", ".02")}
            <geom type="cylinder" fromto="0 -.036 0 0 .036 0" size=".036" class="vis" material="joint"/>
            <geom type="cylinder" fromto="0 -.039 0 0 .039 0" size=".019" class="vis" material="accent"/>
            <geom type="ellipsoid" pos="0 0 {.40*F}" size=".040 .040 {.40*F}" class="vis" material="shell"/>
            <body name="{pre}fore2" pos="0 0 {.55*F}">
              <inertial pos="0 0 {.2*F}" mass="{b.m_fore*.25}" diaginertia="2e-4 2e-4 1.2e-4"/>
              {j("pron", "0 0 1", ".002")}
              <geom type="capsule" fromto="0 0 0 0 0 {.45*F-.012}" size=".027" class="vis" material="shell"/>
              <body name="{pre}wrist" pos="0 0 {.45*F}">
                <inertial pos="0 0 0" mass=".06" diaginertia="2e-5 2e-5 2e-5"/>{wr}
                <geom type="sphere" size=".025" class="vis" material="joint"/>{hand_slot}
              </body></body></body></body></body></body>"""


def build_xml(scenery=True, pitch="hard", body=Body(), grip_mu=1.0, timestep=1e-4, screen=None):
    b, s = body, body.sign
    other = "left" if b.side == "right" else "right"
    hip, sh = b.hip, b.shoulder
    T = sh - hip                                 # trunk length, hip to shoulder line
    act = "".join(f'<motor name="{j}" joint="{j}" ctrlrange="-{t} {t}" ctrllimited="true"/>' for j, (t, _) in MOTOR.items())
    scr = f'<texture name="screen" type="2d" file="{screen}"/>' if screen else \
          '<texture name="screen" type="2d" builtin="flat" rgb1=".08 .10 .13" width="640" height="800"/>'
    hw = b.half_width
    xml = f"""<mujoco model="robowl">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{timestep}" integrator="implicitfast" cone="elliptic" impratio="20" density="0" iterations="50"/>
  <statistic extent="5" center="1 0 1"/>
  <visual><global offwidth="1920" offheight="1080" fovy="40"/><quality shadowsize="4096" offsamples="4"/>
    <map znear=".01" zfar="40" shadowclip="2.6"/><headlight ambient=".38 .38 .40" diffuse=".30 .30 .30" specular=".1 .1 .1"/></visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1=".83 .89 .93" rgb2=".30 .50 .70" width="256" height="1536"/>
    <texture name="grass" type="2d" builtin="checker" rgb1=".27 .45 .22" rgb2=".31 .50 .25" width="256" height="256" mark="random" markrgb=".24 .41 .2" random=".05"/>
    <texture name="strip" type="2d" builtin="flat" rgb1="{PITCH_RGB[pitch]}" rgb2="{PITCH_RGB[pitch]}" width="512" height="512" mark="random" markrgb=".62 .52 .36" random=".06"/>
    {scr}
    <material name="screen" texture="screen" emission=".8" specular="0"/>
    <material name="grass" texture="grass" texrepeat="18 18" specular="0" shininess="0"/>
    <material name="strip" texture="strip" texrepeat="6 1" specular="0"/>
    <material name="line" rgba=".97 .97 .95 1"/>
    <material name="shell" rgba=".93 .94 .95 1" specular=".5" shininess=".6"/>
    <material name="accent" rgba=".95 .50 .12 1" specular=".4" shininess=".5"/>
    <material name="joint" rgba=".16 .18 .21 1" specular=".5" shininess=".6"/>
    <material name="steel" rgba=".55 .58 .62 1" specular=".8" shininess=".8"/>
    <material name="pad" rgba=".10 .42 .62 1" specular=".1"/>
    <material name="leather" rgba=".62 .07 .07 1" specular=".7" shininess=".75"/>
    <material name="stitch" rgba=".96 .93 .85 1"/>
    <material name="wood" rgba=".90 .74 .46 1" specular=".2"/>
    <mesh name="panel" vertex="0 -.11 -.14  0 .11 -.14  0 .11 .14  0 -.11 .14  .002 -.11 -.14  .002 .11 -.14  .002 .11 .14  .002 -.11 .14"
      texcoord="1 1  0 1  0 0  1 0  1 1  0 1  0 0  1 0" face="0 2 1  0 3 2  4 5 6  4 6 7  0 1 5  0 5 4  1 2 6  1 6 5  2 3 7  2 7 6  3 0 4  3 4 7"/>
  </asset>
  <default>
    <geom contype="0" conaffinity="0"/>
    <default class="vis"><geom contype="0" conaffinity="0" group="0"/></default>
    <default class="ball"><geom contype="4" conaffinity="1" condim="4" material="leather" friction=".6 .004 .0002" solref=".001 1" mass="0"/></default>
    <default class="seam"><geom material="stitch" mass="0"/></default>
    <default class="stump"><geom contype="1" conaffinity="13" material="wood" friction=".4" solref=".003 .6"/></default>
  </default>
  <worldbody>
    <light pos="-7 -9 16" dir=".5 .55 -1" directional="true" diffuse=".75 .72 .66" specular=".3 .3 .3" castshadow="true"/>
    {_ground() + _stumps() if scenery else ""}
    <geom type="cylinder" pos="0 0 .03" size=".38 .03" class="vis" material="joint"/>
    <geom type="cylinder" pos="0 0 {hip/2-.05}" size=".085 {hip/2-.05}" class="vis" material="joint"/>
    <body name="pelvis" pos="0 0 {hip}">
      <inertial pos="0 0 0" mass="12" diaginertia=".12 .12 .12"/>
      <joint name="lift" type="slide" axis="0 0 1" range="-.25 .25" damping="800"/>
      <geom type="cylinder" fromto="0 0 -.30 0 0 -.02" size=".06" class="vis" material="steel"/>
      <geom type="ellipsoid" pos="0 0 0" size=".105 .155 .085" class="vis" material="joint"/>
      <body name="waist">
        <inertial pos="0 0 0" mass="2" diaginertia=".02 .02 .02"/>
        <joint name="waist" type="hinge" axis="0 0 1" armature=".2" damping="2"/>
        <body name="torso">
          <inertial pos="0 0 {.52*T}" mass="{b.m_trunk*.8}" diaginertia="{b.m_trunk*.8*.16**2} {b.m_trunk*.8*.15**2} {b.m_trunk*.8*.11**2}"/>
          <joint name="trunk" type="hinge" axis="0 1 0" armature=".3" damping="2"/>
          <geom type="ellipsoid" pos="0 0 {.22*T}" size=".098 .140 {.30*T}" class="vis" material="joint"/>
          <geom type="ellipsoid" pos="0 0 {.70*T}" size=".118 {.80*hw} {.40*T}" class="vis" material="shell"/>
          <geom type="capsule" fromto="0 {-.62*hw} {T-.01} 0 {.62*hw} {T-.01}" size=".055" class="vis" material="shell"/>
          <geom type="capsule" fromto="0 {-.95*hw} {T} 0 {.95*hw} {T}" size=".034" class="vis" material="joint"/>
          <geom type="cylinder" fromto="0 0 {T+.02} 0 0 {T+.13}" size=".045" class="vis" material="joint"/>
          <geom type="box" pos=".112 0 {.74*T}" size=".008 .035 .035" class="vis" material="accent"/>
          <body name="head" pos="0 0 {b.height-hip-.115}">
            <inertial pos="0 0 0" mass="4.5" diaginertia=".02 .02 .015"/>
            <geom type="ellipsoid" size=".095 .077 .115" class="vis" material="shell"/>
            <geom type="box" pos=".080 0 .012" size=".016 .058 .020" class="vis" material="joint"/>
            <geom type="sphere" pos=".097 0 .012" size=".010" class="vis" material="steel"/>
            <camera name="eye" pos=".11 0 .012" xyaxes="0 -1 0 .06 0 1" fovy="24"/>
          </body>
          <geom type="box" pos="-.128 0 {.66*T}" size=".014 .120 .150" class="vis" material="joint"/>
          <geom type="mesh" mesh="panel" pos="-.1435 0 {.66*T}" class="vis" material="screen"/>
          <geom type="box" pos="-.105 0 {.66*T}" size=".02 .05 .06" class="vis" material="steel"/>
          {_arm(b, "b_", s, '<body name="SLOT_b"/>')}
          {_arm(b, "o_", -s, '<body name="SLOT_o"/>')}
        </body></body></body>
    {_ball()}
  </worldbody>
  <contact/><equality/><tendon/>
  <actuator>{act}</actuator>
</mujoco>"""
    root = ET.fromstring(xml)
    parents = {c: p for p in root.iter() for c in p}
    for slot, side, active in (("SLOT_b", b.side, True), ("SLOT_o", other, False)):
        palm, assets, cls, ten, eq, geoms = hand.load(side, active)
        # arm up, palm towards the batter: fingers along z, palm normal along x
        palm.set("pos", "0 0 .004")
        palm.set("quat", ".70710678 0 0 .70710678" if side == "right" else ".70710678 0 0 -.70710678")
        el = next(e for e in root.iter("body") if e.get("name") == slot)
        par = parents[el]
        par.remove(el); par.append(palm)
        root.find("asset").extend(assets)
        root.find("default").append(cls)
        root.find("tendon").extend(ten)
        root.find("equality").extend(eq)
        if active:
            root.find("actuator").extend(hand.actuators(side))
            for p in ET.fromstring("<c>" + _grip_pairs(geoms, grip_mu) + "</c>"):
                root.find("contact").append(p)
    return ET.tostring(root, encoding="unicode")
