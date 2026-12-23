"""Eye node: finds the stumps in any camera image.

Subscribes  /camera/image_raw     sensor_msgs/Image (bgr8 or rgb8)
Publishes   /robowl/stumps        geometry_msgs/Vector3Stamped   x = bearing (rad), y = distance (m), z = fit error (px)
Parameter   focal_px              focal length of your camera in pixels (from camera calibration)
"""
import numpy as np
import rclpy
from geometry_msgs.msg import Vector3Stamped
from rclpy.node import Node
from sensor_msgs.msg import Image
from robowl.vision import look


class Eye(Node):
    def __init__(self):
        super().__init__("eye")
        self.declare_parameter("focal_px", 1694.0)
        self.pub = self.create_publisher(Vector3Stamped, "/robowl/stumps", 5)
        self.create_subscription(Image, "/camera/image_raw", self.on_image, 1)

    def on_image(self, msg):
        if msg.encoding not in ("bgr8", "rgb8"):
            self.get_logger().warning(f"unsupported image encoding {msg.encoding}", once=True)
            return
        img = np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.step)[:, :msg.width*3].reshape(msg.height, msg.width, 3)
        if msg.encoding == "rgb8":
            img = img[..., ::-1]
        s = look(np.ascontiguousarray(img), float(self.get_parameter("focal_px").value))
        if s.found:
            o = Vector3Stamped(); o.header = msg.header
            o.vector.x, o.vector.y, o.vector.z = float(s.bearing), float(s.distance), float(s.error_px)
            self.pub.publish(o)


def main():
    rclpy.init()
    n = Eye()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    n.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
