#!/usr/bin/env python3

from __future__ import annotations
import time
import json
import math
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.duration import Duration
from std_msgs.msg import String
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image
from tiago.msg import VLMRequest
from pathlib import Path
from utils.action import load_robot_config


class ControllerNode(Node):
    """Controller node"""

    def __init__(self) -> None:
        super().__init__("controller")

        #############################
        # QualityOfService
        #############################
        qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )
        
        #################
        # Callback Groups
        #################
        self.cb_group_audio = MutuallyExclusiveCallbackGroup()
        self.cb_group_graph = ReentrantCallbackGroup()
        self.cb_group_sensors = ReentrantCallbackGroup()
        self.cb_group_planner = ReentrantCallbackGroup()
        self.cb_group_pub = MutuallyExclusiveCallbackGroup()

        ###################
        # Parameters
        ###################
        config = load_robot_config("vlm_call")["vlm_call_node"]
        self.latest_camera_frame = None
        self.robot_moved = False    
        self.perception_path = Path(config["perception_path"]).expanduser().resolve()
        self.graph = None

        ##############################
        # Subscribers  
        ##############################
        self.subscriber_audio = self.create_subscription(
            String, "/transcription", self.process_callback, 1, callback_group=self.cb_group_audio)
        self.subscriber_planner = self.create_subscription(
            String, "/hrai/executor/status", self.planner_callback, 1, callback_group=self.cb_group_planner)
        self.subscriber_video = self.create_subscription(
            Image, "/head_front_camera/rgb/image_raw", self.video_callback, 1, callback_group=self.cb_group_sensors)
        self.subscriber_odom = self.create_subscription(
            Odometry, "/mobile_base_controller/odom", self.odom_callback, 1, callback_group=self.cb_group_sensors)
        self.subscriber_graph = self.create_subscription(
            String, "/db/response", self.graph_callback, 1, callback_group=self.cb_group_graph)
        
        ##############################
        # Public System Request
        ##############################
        self.publisher_request = self.create_publisher(
            VLMRequest,
            '/sys_request',
            qos,
            callback_group=self.cb_group_pub
        )

        self.dsql_request = self.create_publisher(
            String,
            '/controller/query',
            qos,
            callback_group=self.cb_group_pub
        )

        self.get_logger().info("[Controller] - Ready")
    
    def graph_callback(self, msg):
        """
        update semantic graph response 
        """
        self.graph = msg.data
        
    def video_callback(self, msg):
        """
        update video stream"""
        self.latest_camera_frame = msg
    
    def odom_callback(self, msg):
        """Update odometry according with differential drive model"""
        threshold=0.05
        vel_x = msg.twist.twist.linear.x
        vel_y = msg.twist.twist.linear.y  # Relevant for TIAGo OMNI
        vel_theta = msg.twist.twist.angular.z
        
        linear_speed = math.sqrt(vel_x**2 + vel_y**2)
        angular_speed = abs(vel_theta)
        
        robot_moved = linear_speed >= threshold or angular_speed >= threshold
        self.robot_moved = robot_moved
    
    def process_callback(self, msg):
        """
        process and prepare data for VLLM request, then publish it to the /sys_request topic
        """
        self.get_logger().info("[Controller] - Accepted request")
        self.destroy_audio_sub()
        nquery = String()
        
        transcription = msg.data
        nquery.data = transcription
        self.dsql_request.publish(nquery)

        current_time = self.get_clock().now()
        timeout = Duration(seconds=30.0)

        # syncronize database response
        while self.graph is None and (self.get_clock().now() - current_time) < timeout:
            self.get_logger().warning("[Controller] - Waiting for the response from the database")
            time.sleep(2)

        # obtain observation
        scena = self.latest_camera_frame

        # check if all data for VLM are available
        if scena == None or self.graph == None:
            self.get_logger().warning("[Controller] - Some topics are not available")
            self.release_audio_sub()
            return
        
        # wait for robot to stay still before sending request to VLLM
        while self.robot_moved:
            self.get_logger().info("[Controller] - Wait robot stay for 1s")
            time.sleep(1.0)
        
        # prepare and send request to VLLM
        vllm_prompt = VLMRequest()

        vllm_prompt.img = scena
        vllm_prompt.prompt = f"<transcription>{transcription}</transcription>\n<semantic_graph>{self.graph}</semantic_graph>\n"
        self.publisher_request.publish(vllm_prompt)
        self.graph = None
        self.get_logger().info("[Controller] - Request sent to VLLM")

    def planner_callback(self, msg):
        """
        Check planner status 
        """
        data_dict = json.loads(msg.data)
        # Extract the 'state' field from the received message
        stat = data_dict.get("state")

        match stat:
            # Final Status: Robot has finished (or failed), we return to listening
            case "plan_succeeded" | "plan_failed" | "rejected":
                self.get_logger().info(f"[Controller] - Execution finished: {stat}. Returning to listening.")
                self.release_audio_sub()
                
            # Intermediate Status: Robot is working. Do not reactivate subscribers, wait.
            case "queued" | "accepted" | "running" | "action_succeeded":
                self.get_logger().debug(f"[Controller] - Action plan running: ({stat})...")
                pass
                
            # Unknown Status: Log a warning and wait for supervisor intervention
            case _:
                self.get_logger().warning(f"[Controller] - Stalled, unknown status '{stat}', supervisor intervention required.")

    def destroy_audio_sub(self):
        """
        cleaner methods
        """
        if self.subscriber_audio is not None:
            self.destroy_subscription(self.subscriber_audio)
            self.subscriber_audio = None
            self.get_logger().info("[Controller] - Disabled (Subscribers destroyed)")

    def release_audio_sub(self):
        """
        restart communication after planner finished
        """
        if self.subscriber_audio is None:
            self.subscriber_audio = self.create_subscription(
                String, "/transcription", self.process_callback, 1, callback_group=self.cb_group_audio)
            self.get_logger().info("[Controller] - Enabled (Subscribers created)")
    

def main():
    rclpy.init()
    node = ControllerNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)

    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally: 
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()