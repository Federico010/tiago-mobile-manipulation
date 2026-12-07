#!/usr/bin/env python3

from __future__ import annotations
from pathlib import Path
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import rclpy
from std_msgs.msg import String
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from openai import OpenAI
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from utils.sql_utils import *
from ament_index_python.packages import get_package_share_directory


class DSQLNode(Node):
    """Dynamic query language power by QwenCode 1.5b"""

    def __init__(self) -> None:
        super().__init__("DSQL_node")

        #############################
        # QualityOfService
        #############################
        qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_ALL,
            depth=10
        )
        
        #################
        # Callback Groups
        #################
        self.cb_group_sub = ReentrantCallbackGroup()
        self.cb_group_pub = MutuallyExclusiveCallbackGroup()

        ###################
        # Parameters
        ###################
        self.declare_parameter("model_name", "qwen2.5-coder:3b")
        self.declare_parameter("log_file", ".log_dsql")
        
        config_dir = Path(get_package_share_directory("tiago")) / "config"
        
        self.model = self.get_parameter("model_name").value
        self.log_stream = Path(self.get_parameter("log_file").value).expanduser().resolve().open("w")
        self.prompt = Path(config_dir / "dsql_prompt.txt").resolve().open().read()
        
        ##############################
        # Subscribers  
        ##############################
        self.subs_controller = self.create_subscription(
            String,
            "/controller/query",
            self.callback_query,
            10,
            callback_group=self.cb_group_sub
        )
        
        ##############################
        # Publisher
        ##############################
        self.pub_query = self.create_publisher(
            String,
            "/dsql/query",
            qos,
            callback_group=self.cb_group_pub
        )

        ###############################
        # LLMs
        ###############################
        self.client =  OpenAI(
            base_url="http://localhost:11434/v1",
            api_key="ollama",  # random str
        )

        self.get_logger().info("[DSQL] - Translation service started")
        self.check_timer = self.create_timer(2.0, self.check_connection)

    def check_connection(self):
        """Check if the graph node is active"""
        topics = self.get_topic_names_and_types()
        self.conn_active = any(t[0] == "/db/response" for t in topics)
        
        if not self.conn_active:
            self.get_logger().warn("[DSQL] - Warning, db not active, launch db node and retry")
        else:
            self.get_logger().info("[DSQL] - DB node detected! Ready to go.")
            self.check_timer.cancel()

    def log_string(self, s):
        self.log_stream.write(s)
        self.log_stream.flush()
        self.get_logger().info(f"[DSQL] - log string in {self.log_stream.name}")
    
    def callback_query(self, msg):
        """Traduce natural query in msg into SQL
        Args:
            msg (String): natural query to translate
        """
        natural_query = msg.data

        prompt = r""+self.prompt  
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role" : "system","content" : prompt},
                {"role" : "user",  "content" : natural_query}],
            temperature=0.0,
            max_tokens=1028,
        )
        
        sql = String()
        sql.data = response.choices[0].message.content
        sql.data = sql_sanitization(sql.data)

        log = f"<naturalPrompt>{natural_query}</naturalPrompt>\n<sqlQuery>{sql.data}</sqlQuery>"
        self.log_string(log)
        self.get_logger().info("[DSQL] - Natural query successfully translated")
        self.pub_query.publish(sql)
    
    def close_log(self):
        self.log_stream.close()
        
                
def main():
    rclpy.init()
    node = DSQLNode()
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