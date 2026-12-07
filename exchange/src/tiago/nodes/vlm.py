#!/usr/bin/env python3

from __future__ import annotations
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from std_msgs.msg import String
from ament_index_python.packages import get_package_share_directory
from openai import OpenAI
from pathlib import Path
from cv_bridge import CvBridge
from tiago.msg import VLMRequest
from vlm_format import ActionPlan
from utils.action import load_robot_config, numpy_to_base64


class VLLMNode(Node):
    """Node to interact with the available VLMM model"""

    def __init__(self) -> None:
        super().__init__("vllm_node")

        self.bridge = CvBridge()

        #############################
        # QualityOfService
        #############################
        qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        #################
        # Callback Groups
        #################
        self.cb_group_sub = MutuallyExclusiveCallbackGroup()
        self.cb_group_pub = MutuallyExclusiveCallbackGroup()

        ###################
        # Parameters
        ###################
        config = load_robot_config("vlm_call")["vlm_call_node"]
        config_dir = Path(get_package_share_directory("tiago")) / "config"
        
        sys_prompt_path = Path(config_dir / config["prompt_path"]).resolve()
        
        self.declare_parameter("log_dir", "vlm_output")
        self.declare_parameter("model_id", "qwen2.5vl:7b")

        # Open and read file
        with open(sys_prompt_path) as f:
            self.sys_prompt = f.read()

        self.bridge = CvBridge()
        
        self.current_model = self.get_parameter("model_id").value
        self.log_dir = Path(self.get_parameter("log_dir").value)

        if not self.log_dir.exists():
            self.log_dir.mkdir()

        n = len( [p for p in self.log_dir.glob("history_*")] ) + 1
        self.history_file = self.log_dir.joinpath(f"history_{n}")
        self.history_stream = open(self.history_file, mode='w')
        self.call_counter = 1
        
        ##############################
        # Publish vllm response
        ##############################
        self.publisher_response = self.create_publisher(
            String,
            "/vllm_response",
            qos,
            callback_group=self.cb_group_pub
        )

        ##############################
        # Listen system request
        ##############################
        self.subscriber_prompt = self.create_subscription(
            VLMRequest,
            '/sys_request',
            self.prompt_callback,
            10,
            callback_group=self.cb_group_sub
        )

        ################################################
        # Standard OpenAI client for server interaction
        ################################################
        self.client = OpenAI(
            base_url="http://localhost:11434/v1",
            api_key="ollama",  # random str
        )

        self.get_logger().info(f"[VLM] - model {self.current_model} ready to respond")
    
    def log_response(self, r):
        """Log the response to the history file.
        Args:
            r (str): The response string to log.
        """
        if self.history_stream.writable():

            self.history_stream.write(f"[Response call n.{self.call_counter}]\n")
            self.history_stream.write(r.model_dump_json(indent=2))
            self.history_stream.write(f"\n[End response call n.{self.call_counter}]")
            self.history_stream.flush()
        else:
            self.get_logger().warning("[VLM] - impossible to write log file")
        self.call_counter += 1

    def prompt_callback(self, msg):
        """Callback function to handle incoming VLMRequest messages.
        Args:
            msg (VLMRequest): The incoming message containing the prompt and image.
        """
        prompt = msg.prompt
        cv_img = self.bridge.imgmsg_to_cv2(msg.img, "bgr8")
        encoded_image = numpy_to_base64(cv_img)
        r = self.vllm_query(prompt, encoded_image)
        self.get_logger().info("[VLM] - request fulfilled")
        
        vllm_response = String()
        vllm_response.data = r.model_dump_json()
        self.publisher_response.publish(vllm_response)
        
        self.log_response(r)
        
        return 
    
    def vllm_query(self, prompt, encoded_image):
        """ Perform a query to the VLLM model with the given prompt and encoded image. 
        Args:
            prompt (str): The text prompt to send to the model.
            encoded_image (str): The base64-encoded image to send to the model.
        Returns:
            str: The model's response as a string.
        """
        try:
            response = self.client.chat.completions.parse(
                model=self.current_model,
                messages=[
                    {
                        "role"    : "system",
                        "content" : self.sys_prompt 
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{encoded_image}"}
                            }
                        ],
                    }
                ],
                max_completion_tokens=4_028, # increase generation time
                extra_body={
                    "options": {
                        "num_ctx": 16_192, # increase context and VRAM use
                    }
                },
                response_format=ActionPlan,
                temperature=0.0
            )
        except Exception as e:
            self.get_logger().error(f"[VLM][Ollama] - error occured {e}, JSON empty schema will be return")
            return ActionPlan.model_json_schema()
        
        return response.choices[0].message.parsed
    
    def close_log(self):
        """flush the buffer and close current log file"""
        self.history_stream.close()
    

def main():
    rclpy.init()
    node = VLLMNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)

    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.close_log()
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()