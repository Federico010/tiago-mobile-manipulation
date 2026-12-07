#!/usr/bin/env python3
import rclpy
import torch
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy

from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import ReentrantCallbackGroup 
from rclpy.parameter import Parameter
from std_msgs.msg import String
from pathlib import Path
from transformers import pipeline
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


class ASRNode(Node):
    """
    Wrapper node-class for Automatic Speek Recognition system 
    """
    def __init__(self):
        super().__init__("automatic_speach_recognition_node")
        
        # -------------------------------
        # QoS Profile 
        # -------------------------------
        qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        qos_sub = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        # -------------------------------
        # Publisher
        # -------------------------------
        self.publisher = self.create_publisher(
            String,
            "/transcription",
            qos
        )

        # -------------------------------
        # Subscriber
        # -------------------------------
        self.sub_cb_group = ReentrantCallbackGroup()
        self.subscription = self.create_subscription(
            String,
            "/recording",
            self.on_message_received,
            qos_sub,
            callback_group=self.sub_cb_group
        )

        # -------------------------------
        # Dynamic parameters
        # -------------------------------
        self.declare_parameter("verbose", True)
        self.declare_parameter("model_size", "base")
        self.declare_parameter("device", None)
        self.declare_parameter("online_src", True)

        self.add_on_set_parameters_callback(self.on_param_update)

        # Parameters available in the node
        self.verbose: bool = self.get_parameter("verbose").value
        self.model_size: str = self.get_parameter("model_size").value
        self.device: str = self.get_parameter("device").value
        self.online_src: bool = self.get_parameter("online_src").value

        if not self.device:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
       
        self.model = pipeline(
            "automatic-speech-recognition",
            model=f"UsefulSensors/moonshine-{self.model_size}",
            device=self.device,
            trust_remote_code=True 
        )

        self.get_logger().info("ASRNode initialized, ready to receive Wav file")


    # ============================================================
    # Update script parameters
    # ============================================================
    def on_param_update(self, params):
        for param in params:

            if param.name == "verbose" and param.type_ == Parameter.Type.BOOL:
                self.verbose = param.value
                self.get_logger().info(f"[ASR] Verbose - {self.verbose}")
            
        return rclpy.parameter.SetParametersResult(successful=True)


    # ============================================================
    # Subscriber callback
    # ============================================================
    def on_message_received(self, msg):
        path_audio_f = Path(msg.data)
        if self.verbose:
            self.get_logger().info(f"[ASR] - Wav path received: {msg.data}")
        
        if not self.online_src and not path_audio_f.exists():
            self.get_logger().warning("[ASR] - Audio not present in the system")
            return None 
        
        processed = self.process_message(path_audio_f)

        out_msg = String()
        out_msg.data = processed
        self.publisher.publish(out_msg)
        if self.verbose:
            self.get_logger().info(f"[ASR][Transcription] - {processed}\n")


    # ============================================================
    # Pipeline work
    # ============================================================
    def process_message(self, data: Path) -> str:
        try:
            decoded_txt = self.model(str(data)).get("text", "")

            if decoded_txt == "":
                self.get_logger().warning(f"[ASR][transformers] - Empty response")

        except Exception as e:
            self.get_logger().error(f"[ASR][transformers] - Error occured in model code {e}")
            return ""
        return decoded_txt


def main():
    rclpy.init()
    node = ASRNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally: 
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()