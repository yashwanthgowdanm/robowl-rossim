"""Runs the ROS 2 nodes against minimal stand-ins for rclpy. This checks their logic, NOT that they
work on a real ROS 2 installation."""
import json
import sys
import time
import types
from pathlib import Path
import numpy as np


class Msg:
    def __init__(self, **k):
        self.__dict__.update(k)

    def __getattr__(self, k):
        if k.startswith("__"):
            raise AttributeError(k)
        v = [] if k in ("poses", "name", "position_list") else Msg()
        self.__dict__[k] = v
        return v


class Node:
    def __init__(self, n):
        self.params, self.out, self.subs, self.timers = {}, {}, {}, []
    def declare_parameter(self, n, v): self.params[n] = v
    def get_parameter(self, n): return Msg(value=self.params[n])
    def create_publisher(self, t, topic, q):
        self.out[topic] = []; return Msg(publish=self.out[topic].append)
    def create_subscription(self, t, topic, cb, q): self.subs[topic] = cb
    def create_timer(self, dt, cb):
        t = Msg(cb=cb, alive=True); t.cancel = lambda: setattr(t, "alive", False); self.timers.append(t); return t
    def get_clock(self):
        n = time.time_ns(); return Msg(now=lambda: Msg(nanoseconds=n, to_msg=lambda: n))
    def get_logger(self): return Msg(info=print, warning=lambda *a, **k: print(*a), error=print)


def install(monkeypatch):
    mods = {"rclpy": dict(), "rclpy.node": dict(Node=Node), "std_msgs": {}, "std_msgs.msg": dict(String=Msg), "sensor_msgs": {},
            "sensor_msgs.msg": dict(JointState=Msg, Image=Msg), "geometry_msgs": {}, "nav_msgs": {}, "nav_msgs.msg": dict(Path=Msg),
            "geometry_msgs.msg": dict(PointStamped=Msg, PoseStamped=Msg, Vector3Stamped=Msg)}
    for n, a in mods.items():
        m = types.ModuleType(n); m.__dict__.update(a); monkeypatch.setitem(sys.modules, n, m)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent.parent/"ros2"/"robowl_ros"))


def test_bowler_node(monkeypatch):
    install(monkeypatch)
    from robowl_ros.bowler import Bowler
    n = Bowler(); n.params["rate"] = 4.0
    n.subs["/robowl/order"](Msg(data="yorker with the left arm"))
    for _ in range(600):
        time.sleep(.05)
        if n.timer is not None:
            break
    while n.timer.alive:
        n.timer.cb(); time.sleep(.005)
    res = json.loads(n.out["/robowl/result"][0].data)
    assert res["arm"] == "left" and res["delivery"] == "yorker"
    js = n.out["/joint_states"][-1]
    assert len(js.name) == len(js.position) > 25 and len(n.out["/robowl/path"][0].poses) > 10
    assert not n.busy.locked()


def test_eye_node(monkeypatch):
    install(monkeypatch)
    import mujoco
    from robowl_ros.eye import Eye
    from robowl.model import Body
    from robowl.sim import get_model
    from robowl.vision import focal, photo
    m = get_model(True, "hard", Body()); d = mujoco.MjData(m)
    d.joint("b_sh_pitch").qpos = -2.9; d.joint("o_sh_pitch").qpos = -2.9; d.joint("waist").qpos = .04
    mujoco.mj_forward(m, d)
    img = photo(m, d); n = Eye(); n.params["focal_px"] = focal(m)
    n.subs["/camera/image_raw"](Msg(encoding="bgr8", height=img.shape[0], width=img.shape[1], step=img.shape[1]*3, data=img.tobytes(), header=Msg()))
    v = n.out["/robowl/stumps"][0].vector
    assert abs(v.x + .04) < .01 and 17 < v.y < 21
