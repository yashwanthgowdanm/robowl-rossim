"""The browser simulator builds its robot in JavaScript. Check it is the same robot as the Python one."""
import json
import shutil
import subprocess
from pathlib import Path
import mujoco
import numpy as np
import pytest
from robowl.model import Body, build_xml

ROOT = Path(__file__).resolve().parent.parent
if not shutil.which("node"):
    pytest.skip("node not installed", allow_module_level=True)


def js_xml(h, m, side):
    code = f"""import {{ buildXml, Body }} from "{ROOT/'docs/js/model.js'}";
import fs from "fs"; const D = JSON.parse(fs.readFileSync("{ROOT/'docs/data/robowl.json'}"));
process.stdout.write(buildXml(D, new Body({h}, {m}, "{side}")));"""
    x = subprocess.run(["node", "--input-type=module", "-e", code], capture_output=True, text=True, check=True).stdout
    return x.replace('file="meshes/', f'file="{ROOT}/robowl/assets/aero_hand/assets/')


@pytest.mark.parametrize("h,m,side", [(1.75, 75, "right"), (1.75, 75, "left"), (1.62, 58, "right"), (1.93, 104, "left")])
def test_same_robot(h, m, side):
    a = mujoco.MjModel.from_xml_string(build_xml(True, "hard", Body(h, m, side)))
    b = mujoco.MjModel.from_xml_string(js_xml(h, m, side))
    for f in ("nq", "nv", "nu", "nbody", "ngeom", "ntendon", "npair", "neq"):
        assert getattr(a, f) == getattr(b, f), f
    for f in ("body_pos", "body_quat", "body_mass", "body_inertia", "jnt_axis", "jnt_range", "geom_size", "geom_pos",
              "actuator_ctrlrange", "pair_friction", "dof_armature"):
        assert np.allclose(getattr(a, f), getattr(b, f), atol=1e-9), f
    assert [a.body(i).name for i in range(a.nbody)] == [b.body(i).name for i in range(b.nbody)]


def node(code):
    return json.loads(subprocess.run(["node", "--input-type=module", "-e", code], capture_output=True, text=True, check=True).stdout)


def test_same_ball_flight():
    """The browser's flight model gives the same answer as the Python one."""
    from robowl.physics import Conditions, fly
    cases = [([0, 0, 2.1], [30, 0, -1.6], [0, -190, 0], [-.34, .94, 0], dict(roughness=.1)),
             ([0, .1, 2.0], [33, 0, -1.2], [0, -200, 30], [.34, .94, 0], dict(roughness=.95, pitch="green", wind_y=4)),
             ([0, 0, 2.1], [21, 0, .6], [-190, 0, 0], [1, 0, 0], dict(pitch="dust", temp_c=38, altitude=1600))]
    js = node(f"""import {{ fly, Conditions }} from "{ROOT/'docs/js/physics.js'}";
console.log(JSON.stringify({json.dumps(cases)}.map(([x, v, w, n, c]) => {{ const f = fly(x, v, w, n, new Conditions(c));
  return [f.bounce, f.at_stumps, f.swing, f.turn, f.hit]; }})));""")
    for (x, v, w, n, c), j in zip(cases, js):
        f = fly(x, v, w, n, Conditions(**c))
        assert np.allclose(f.bounce, j[0], atol=1e-6) and np.allclose(f.at_stumps, j[1], atol=1e-6)
        assert abs(f.swing - j[2]) < 1e-6 and abs(f.turn - j[3]) < 1e-6 and f.hit == j[4]


def test_same_policy_and_orders():
    """The browser picks the same action for an order as the Python robot does."""
    from robowl import rl
    from robowl.commands import parse
    orders = ["outswinger at 104 on off stump", "leg break 70 full", "yorker left arm", "bouncer at 120 release at 2.2"]
    js = node(f"""import {{ parse, policyParams }} from "{ROOT/'docs/js/robot.js'}"; import fs from "fs";
const D = JSON.parse(fs.readFileSync("{ROOT/'docs/data/robowl.json'}"));
console.log(JSON.stringify({json.dumps(orders)}.map(o => {{ const {{ delivery: d, arm }} = parse(D, o); const p = policyParams(D, d, arm || "right");
  return [d.name, d.speed, d.length, d.line, d.height, arm, p.omega, p.release, p.yaw]; }})));""")
    for o, j in zip(orders, js):
        d, c, arm = parse(o)
        p = rl.policy_params(d.name, arm or "right", d)
        assert [d.name, d.speed, d.length, d.line, d.height, arm] == j[:6]
        assert np.allclose([p.omega, p.release, p.yaw], j[6:], atol=1e-6)
