// Builds the MuJoCo model in the browser. A port of robowl/model.py build_xml(); keep the two in step
// (tests/test_web.py compiles both and compares them).
export const BALL_R = 0.036, BALL_M = 0.160, STUMPS_X = 18.90, STUMP_H = 0.711, STUMP_HALF_W = 0.1143;
export const BALL_IN_HAND = [0.050, 0.015, 0.112];
export const PITCH_RGB = { green: ".52 .60 .33", hard: ".74 .64 .45", dust: ".72 .55 .38" };

export class Body {
  constructor(height = 1.75, mass = 75, side = "right") { Object.assign(this, { height, mass, side }); }
  get hip() { return 0.530*this.height; }
  get shoulder() { return 0.818*this.height; }
  get half_width() { return 0.129*this.height; }
  get upper() { return 0.186*this.height; }
  get fore() { return 0.146*this.height; }
  get m_upper() { return 0.028*this.mass; }
  get m_fore() { return 0.016*this.mass; }
  get m_trunk() { return 0.50*this.mass; }
  get sign() { return this.side === "right" ? -1 : 1; }
  get reach() { return this.upper + this.fore + BALL_IN_HAND[2]; }
}

function arm(b, pre, sgn, hand_slot) {
  const U = b.upper, F = b.fore, full = pre === "b_";
  const j = (n, axis, arm, extra = "") => `<joint name="${pre}${n}" type="hinge" axis="${axis}" armature="${arm}" damping=".05" ${extra}/>`;
  const yaw = full ? j("sh_yaw", "0 0 1", ".05") : "";
  const wr = full ? j("wr_dev", `${-sgn} 0 0`, ".002") + j("wr_flex", "0 1 0", ".002") : "";
  return `"
    <body name="${pre}sh" pos="0 ${sgn*b.half_width} ${b.shoulder-b.hip}">
      <inertial pos="0 0 0" mass="1.2" diaginertia=".003 .003 .003"/>${yaw}
      <geom type="sphere" size=".058" class="vis" material="joint"/>
      <body name="${pre}sh2"><inertial pos="0 0 0" mass=".5" diaginertia=".001 .001 .001"/>
        ${j("sh_roll", `${-sgn} 0 0`, ".05")}
        <body name="${pre}upper">
          <inertial pos="0 0 ${.436*U}" mass="${b.m_upper}" diaginertia="${b.m_upper*(.322*U)**2} ${b.m_upper*(.322*U)**2} ${b.m_upper*.04**2/2}"/>
          ${j("sh_pitch", "0 1 0", ".04")}
          <geom type="cylinder" fromto="0 -.045 0 0 .045 0" size=".052" class="vis" material="joint"/>
          <geom type="cylinder" fromto="0 -.049 0 0 .049 0" size=".030" class="vis" material="accent"/>
          <geom type="ellipsoid" pos="0 0 ${.46*U}" size=".047 .047 ${.46*U}" class="vis" material="shell"/>
          <geom type="capsule" fromto="0 0 .03 0 0 ${U-.02}" size=".030" class="vis" material="joint"/>
          <body name="${pre}fore" pos="0 0 ${U}">
            <inertial pos="0 0 ${.43*F}" mass="${b.m_fore*.75}" diaginertia="${b.m_fore*.75*(.303*F)**2} ${b.m_fore*.75*(.303*F)**2} ${b.m_fore*.03**2/2}"/>
            ${j("elbow", "0 1 0", ".02")}
            <geom type="cylinder" fromto="0 -.036 0 0 .036 0" size=".036" class="vis" material="joint"/>
            <geom type="cylinder" fromto="0 -.039 0 0 .039 0" size=".019" class="vis" material="accent"/>
            <geom type="ellipsoid" pos="0 0 ${.40*F}" size=".040 .040 ${.40*F}" class="vis" material="shell"/>
            <body name="${pre}fore2" pos="0 0 ${.55*F}">
              <inertial pos="0 0 ${.2*F}" mass="${b.m_fore*.25}" diaginertia="2e-4 2e-4 1.2e-4"/>
              ${j("pron", "0 0 1", ".002")}
              <geom type="capsule" fromto="0 0 0 0 0 ${.45*F-.012}" size=".027" class="vis" material="shell"/>
              <body name="${pre}wrist" pos="0 0 ${.45*F}">
                <inertial pos="0 0 0" mass=".06" diaginertia="2e-5 2e-5 2e-5"/>${wr}
                <geom type="sphere" size=".025" class="vis" material="joint"/>${hand_slot}
              </body></body></body></body></body></body>`;
}

export function buildXml(D, body = new Body(), pitch = "hard") {
  const b = body, s = b.sign, hip = b.hip, sh = b.shoulder, T = sh - hip, hw = b.half_width;
  const other = b.side === "right" ? "left" : "right";
  const H = { b: D.hands[b.side].active, o: D.hands[other].passive };
  const act = Object.entries(D.motor).map(([j, [t]]) => `<motor name="${j}" joint="${j}" ctrlrange="-${t} ${t}" ctrllimited="true"/>`).join("");
  const timestep = 1e-4;
  return `<mujoco model="robowl">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="${timestep}" integrator="implicitfast" cone="elliptic" impratio="20" density="0" iterations="50"/>
  <statistic extent="5" center="1 0 1"/>
  <visual><global offwidth="1920" offheight="1080" fovy="40"/><quality shadowsize="4096" offsamples="4"/>
    <map znear=".01" zfar="40" shadowclip="2.6"/><headlight ambient=".38 .38 .40" diffuse=".30 .30 .30" specular=".1 .1 .1"/></visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1=".83 .89 .93" rgb2=".30 .50 .70" width="256" height="1536"/>
    <texture name="grass" type="2d" builtin="checker" rgb1=".27 .45 .22" rgb2=".31 .50 .25" width="256" height="256" mark="random" markrgb=".24 .41 .2" random=".05"/>
    <texture name="strip" type="2d" builtin="flat" rgb1="${PITCH_RGB[pitch]}" rgb2="${PITCH_RGB[pitch]}" width="512" height="512" mark="random" markrgb=".62 .52 .36" random=".06"/>
    <texture name="screen" type="2d" builtin="flat" rgb1=".08 .10 .13" width="64" height="80"/>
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
    ${H.b.assets}${H.o.assets}
  </asset>
  <default>
    <geom contype="0" conaffinity="0"/>
    <default class="vis"><geom contype="0" conaffinity="0" group="0"/></default>
    <default class="ball"><geom contype="4" conaffinity="1" condim="4" material="leather" friction=".6 .004 .0002" solref=".001 1" mass="0"/></default>
    <default class="seam"><geom material="stitch" mass="0"/></default>
    <default class="stump"><geom contype="1" conaffinity="13" material="wood" friction=".4" solref=".003 .6"/></default>
    ${H.b.cls}${H.o.cls}
  </default>
  <worldbody>
    <light pos="-7 -9 16" dir=".5 .55 -1" directional="true" diffuse=".75 .72 .66" specular=".3 .3 .3" castshadow="true"/>
    ${D.ground + D.stumps}
    <geom type="cylinder" pos="0 0 .03" size=".38 .03" class="vis" material="joint"/>
    <geom type="cylinder" pos="0 0 ${hip/2-.05}" size=".085 ${hip/2-.05}" class="vis" material="joint"/>
    <body name="pelvis" pos="0 0 ${hip}">
      <inertial pos="0 0 0" mass="12" diaginertia=".12 .12 .12"/>
      <joint name="lift" type="slide" axis="0 0 1" range="-.25 .25" damping="800"/>
      <geom type="cylinder" fromto="0 0 -.30 0 0 -.02" size=".06" class="vis" material="steel"/>
      <geom type="ellipsoid" pos="0 0 0" size=".105 .155 .085" class="vis" material="joint"/>
      <body name="waist">
        <inertial pos="0 0 0" mass="2" diaginertia=".02 .02 .02"/>
        <joint name="waist" type="hinge" axis="0 0 1" armature=".2" damping="2"/>
        <body name="torso">
          <inertial pos="0 0 ${.52*T}" mass="${b.m_trunk*.8}" diaginertia="${b.m_trunk*.8*.16**2} ${b.m_trunk*.8*.15**2} ${b.m_trunk*.8*.11**2}"/>
          <joint name="trunk" type="hinge" axis="0 1 0" armature=".3" damping="2"/>
          <geom type="ellipsoid" pos="0 0 ${.22*T}" size=".098 .140 ${.30*T}" class="vis" material="joint"/>
          <geom type="ellipsoid" pos="0 0 ${.70*T}" size=".118 ${.80*hw} ${.40*T}" class="vis" material="shell"/>
          <geom type="capsule" fromto="0 ${-.62*hw} ${T-.01} 0 ${.62*hw} ${T-.01}" size=".055" class="vis" material="shell"/>
          <geom type="capsule" fromto="0 ${-.95*hw} ${T} 0 ${.95*hw} ${T}" size=".034" class="vis" material="joint"/>
          <geom type="cylinder" fromto="0 0 ${T+.02} 0 0 ${T+.13}" size=".045" class="vis" material="joint"/>
          <geom type="box" pos=".112 0 ${.74*T}" size=".008 .035 .035" class="vis" material="accent"/>
          <body name="head" pos="0 0 ${b.height-hip-.115}">
            <inertial pos="0 0 0" mass="4.5" diaginertia=".02 .02 .015"/>
            <geom type="ellipsoid" size=".095 .077 .115" class="vis" material="shell"/>
            <geom type="box" pos=".080 0 .012" size=".016 .058 .020" class="vis" material="joint"/>
            <geom type="sphere" pos=".097 0 .012" size=".010" class="vis" material="steel"/>
            <camera name="eye" pos=".11 0 .012" xyaxes="0 -1 0 .06 0 1" fovy="24"/>
          </body>
          <geom type="box" pos="-.128 0 ${.66*T}" size=".014 .120 .150" class="vis" material="joint"/>
          <geom type="mesh" mesh="panel" pos="-.1435 0 ${.66*T}" class="vis" material="screen"/>
          <geom type="box" pos="-.105 0 ${.66*T}" size=".02 .05 .06" class="vis" material="steel"/>
          ${arm(b, "b_", s, H.b.palm)}
          ${arm(b, "o_", -s, H.o.palm)}
        </body></body></body>
    ${D.ball}
  </worldbody>
  <contact>${H.b.pairs}</contact><equality>${H.b.equality}</equality><tendon>${H.b.tendon}</tendon>
  <actuator>${act}${H.b.actuators}</actuator>
</mujoco>`;
}
