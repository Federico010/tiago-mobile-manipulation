#!/usr/bin/env python3

from rclpy.node import Node
import rclpy
from geometry_msgs.msg import Twist
import select
import sys
import termios
import tty
from utils.action import load_robot_config


class Teleop(Node):
    def __init__(self):
        super().__init__('teleop')

        self.DELAY = 0.1
        
        # Acceleration Parameters
        self.declare_parameter('delta_v', 0.1)
        self.declare_parameter('delta_w', 0.1)
        
        # Decaying Parameters (Linear Braking when Keys are Released)
        self.declare_parameter('decay_v', 0.05)
        self.declare_parameter('decay_w', 0.05)
        
        self.current_v = 0.0
        self.current_w = 0.0
        
        self.topics = load_robot_config('topics')

        self.pub = self.create_publisher(
            Twist,
            self.topics['base_cmd'],
            10
        )

        self.timer = self.create_timer(self.DELAY, self.pub_key)

    def pub_key(self):
        key = self.get_key(self.DELAY)

        # Flag to understand on which axes we are providing input
        input_v = False
        input_w = False

        match key:
            case '\x1b[A':  # UP Arrow 
                self.current_v += self.get_parameter("delta_v").value
                input_v = True
            case '\x1b[B':  # DOWN Arrow
                self.current_v -= self.get_parameter("delta_v").value
                input_v = True
            case '\x1b[D':  # LEFT Arrow
                self.current_w += self.get_parameter("delta_w").value
                input_w = True
            case '\x1b[C':  # RIGHT Arrow
                self.current_w -= self.get_parameter("delta_w").value
                input_w = True
            case 'q' | '\x03':  # 'q' or Ctrl+C to exit
                rclpy.shutdown()
                return
            case _:
                pass 
        
        # --- LINEAR DECAY ---
        decay_v = self.get_parameter("decay_v").value
        decay_w = self.get_parameter("decay_w").value

        # Linear axis decay (if not input_v)
        if not input_v:
            if self.current_v > 0:
                self.current_v = max(0.0, self.current_v - decay_v)
            elif self.current_v < 0:
                self.current_v = min(0.0, self.current_v + decay_v)

        # Angular axis decay (if not input_w)
        if not input_w:
            if self.current_w > 0:
                self.current_w = max(0.0, self.current_w - decay_w)
            elif self.current_w < 0:
                self.current_w = min(0.0, self.current_w + decay_w)

        # Cleanup to avoid infinitesimally small floating-point numbers
        if abs(self.current_v) < 1e-4:
            self.current_v = 0.0
        
        if abs(self.current_w) < 1e-4:
            self.current_w = 0.0

        # Message Publishing
        msg = Twist()
        msg.linear.x = self.current_v
        msg.angular.z = self.current_w

        self.get_logger().info(
            f"Current velocity v: {self.current_v:.2f} m/s - w: {self.current_w:.2f} rad/s"
        )
        
        self.pub.publish(msg)

    def get_key(self, timeout=0.1):
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        key = None

        try:
            tty.setraw(fd)
            # Wait for input with a timeout
            rlist, _, _ = select.select([sys.stdin], [], [], timeout)

            if rlist:
                key = sys.stdin.read(1)
                # If the first character is an escape character, read the next two characters
                if key == '\x1b':
                    # Wait for the next two characters with a short timeout
                    rlist2, _, _ = select.select([sys.stdin], [], [], 0.05)
                    if rlist2:
                        key += sys.stdin.read(2)  # Reads the opening bracket '[' and the letter 'A', 'B', 'C' or 'D'
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)

        return key


def main(args=None):
    rclpy.init()
    
    node = Teleop()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()