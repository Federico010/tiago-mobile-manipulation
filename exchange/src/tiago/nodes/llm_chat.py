#!/usr/bin/env python3

import threading
import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class LlmPromptGateway(Node):
    def __init__(self):
        super().__init__('llm_prompt_gateway')
        
        self.publisher_ = self.create_publisher(String, '/transcription', 10)
        
        self.subscriber_ = self.create_subscription(
            String,
            '/vllm_response',
            self.response_callback,
            10
        )
        
        self.get_logger().info('LLM Prompt Node + Response Gateway initialized.')
        self.get_logger().info('Publisher: /controller/query | Subscriber: /sys_request')
        self.get_logger().info('Write "exit" or "quit" to exit.\n' + '-'*40)
        
        # Separate thread for the input to avoid blocking the incoming messages
        self.input_thread = threading.Thread(target=self.prompt_loop, daemon=True)
        self.input_thread.start()

    def prompt_loop(self):
        try:
            while rclpy.ok():
                user_input = input("\n🤖 User > ")
                
                if user_input.strip().lower() in ['exit', 'quit']:
                    self.get_logger().info('Shutting down...')
                    break
                
                if not user_input.strip():
                    continue
                
                msg = String()
                msg.data = user_input
                self.publisher_.publish(msg)
                
        except (KeyboardInterrupt, EOFError):
            pass
        finally:
            rclpy.shutdown()

    def response_callback(self, msg):
        """Callback function to handle incoming LLM responses."""
        print(f"\n🧠 LLM System (/sys_request) > {msg.data}")
        print("\n🤖 User > ", end="", flush=True)


def main(args=None):
    rclpy.init(args=args)
    node = LlmPromptGateway()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()
        print("\nGateway successfully closed.")

if __name__ == '__main__':
    main()