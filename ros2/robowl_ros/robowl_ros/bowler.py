"""Bowler node.

Subscribes  /robowl/order         std_msgs/String        "bowl an outswinger at 108 on off stump"
Publishes   /joint_states         sensor_msgs/JointState  the whole swing, replayed at `rate` speed
            /robowl/ball          geometry_msgs/PointStamped
            /robowl/path          nav_msgs/Path          ball flight
            /robowl/result        std_msgs/String        JSON summary
Parameters  arm (left|right), realism (0-2), rate (1.0 = real time)
"""
import json
import threading
import rclpy
from geometry_msgs.msg import PointStamped, PoseStamped
from nav_msgs.msg import Path
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from robowl.commands import parse
from robowl.play import Robot
from robowl.sim import get_model


class Bowler(Node):
    def __init__(self):
        super().__init__("bowler")
        self.declare_parameter("arm", "right")
        self.declare_parameter("realism", 1.0)
        self.declare_parameter("rate", 0.25)
        self.joints = self.create_publisher(JointState, "/joint_states", 10)
        self.ball = self.create_publisher(PointStamped, "/robowl/ball", 10)
        self.path = self.create_publisher(Path, "/robowl/path", 1)
        self.result = self.create_publisher(String, "/robowl/result", 10)
        self.create_subscription(String, "/robowl/order", self.on_order, 1)
        self.busy = threading.Lock()
        self.robots, self.timer = {}, None
        self.get_logger().info("Ready. Publish an order on /robowl/order")

    def on_order(self, msg):
        if not self.busy.acquire(blocking=False):
            self.get_logger().warning("Still bowling the last ball; order ignored")
            return
        threading.Thread(target=self.work, args=(msg.data,), daemon=True).start()

    def work(self, text):
        try:
            d, c, arm = parse(text)
            arm = arm or self.get_parameter("arm").value
            rb = self.robots.setdefault(arm, Robot(arm, realism=float(self.get_parameter("realism").value)))
            b = rb.bowl(d, c, record=True, tail=0.5)
        except (ValueError, RuntimeError) as e:
            self.get_logger().error(str(e))
            self.busy.release()
            return
        r = b.result
        if not r.ok:
            self.get_logger().error(r.note)
            self.busy.release()
            return
        self.result.publish(String(data=json.dumps(dict(
            delivery=d.name, arm=arm, speed_kmh=round(r.speed, 1), spin_rpm=round(r.rpm), length_m=round(r.length, 2),
            swing_m=round(r.swing, 3), turn_deg=round(r.turn, 2), hit=bool(r.hit), notes=b.notes))))
        p = Path(); p.header.frame_id = "pitch"; p.header.stamp = self.get_clock().now().to_msg()
        for q in r.path[::10]:
            s = PoseStamped(); s.header = p.header
            s.pose.position.x, s.pose.position.y, s.pose.position.z = (float(v) for v in q[1:])
            s.pose.orientation.w = 1.0
            p.poses.append(s)
        self.path.publish(p)
        m = get_model(True, c.pitch, b.body)
        hinge = [(m.joint(j).name, m.jnt_qposadr[j]) for j in range(m.njnt) if m.jnt_type[j] in (2, 3) and m.joint(j).name]
        adr = m.joint("ball").qposadr[0]
        rate = max(0.01, float(self.get_parameter("rate").value))
        start = self.get_clock().now().nanoseconds

        def tick():
            t = (self.get_clock().now().nanoseconds - start)*1e-9*rate
            k = min(len(r.times) - 1, int(r.times.searchsorted(t)))
            js = JointState(); js.header.stamp = self.get_clock().now().to_msg()
            js.name = [n for n, _ in hinge]; js.position = [float(r.qpos[k][a]) for _, a in hinge]
            self.joints.publish(js)
            q = PointStamped(); q.header.frame_id = "pitch"; q.header.stamp = js.header.stamp
            q.point.x, q.point.y, q.point.z = (float(v) for v in r.qpos[k][adr:adr+3])
            self.ball.publish(q)
            if k == len(r.times) - 1:
                self.timer.cancel()
                self.busy.release()
        self.timer = self.create_timer(0.01, tick)


def main():
    rclpy.init()
    n = Bowler()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    n.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
