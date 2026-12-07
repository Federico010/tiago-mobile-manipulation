#!/usr/bin/env python3

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from utils.action import load_robot_config


class DepthCleanerNode(Node):
    def __init__(self):
        super().__init__("depth_cleaner_node")

        config = load_robot_config("topics")
        self.input_topic = config["depth"]
        self.output_topic = config["depth_clean"]
        self.min_depth = 0.3
        self.max_depth = 8.0

        self.pub = self.create_publisher(Image, self.output_topic, 10)
        self.sub = self.create_subscription(Image, self.input_topic, self.depth_callback, 10)

        self.get_logger().info(f"Subscribing depth: {self.input_topic}")
        self.get_logger().info(f"Publishing clean depth: {self.output_topic}")
        self.get_logger().info(f"Valid depth range: [{self.min_depth}, {self.max_depth}] m")

    def depth_callback(self, msg: Image):
        if msg.encoding != "32FC1":
            self.get_logger().warn(f"Unsupported depth encoding: {msg.encoding}")
            return

        depth = np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.width).copy()

        invalid = ~np.isfinite(depth)
        invalid |= depth < self.min_depth
        invalid |= depth > self.max_depth

        depth[invalid] = 0.0

        out = Image()
        out.header = msg.header
        out.height = msg.height
        out.width = msg.width
        out.encoding = "32FC1"
        out.is_bigendian = msg.is_bigendian
        out.step = msg.width * 4
        out.data = depth.astype(np.float32).tobytes()

        self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = DepthCleanerNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()