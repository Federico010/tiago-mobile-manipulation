#!/usr/bin/env python3

from __future__ import annotations
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import threading
import os
import json
import torch 
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from audio_common_msgs.msg import AudioDataStamped
from std_msgs.msg import Bool, String
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup 
from rclpy.executors import MultiThreadedExecutor
from utils.wave_utils import bytes_to_wav, bytes_to_torch


class MicrophoneNode(Node):
    """Node handling Voice Activity Detection with Silero VAD."""

    def __init__(self) -> None:
        super().__init__("microphone")

        # -------------------------------
        # Dynamic parameters
        # -------------------------------
        self.declare_parameter("sample_rate", 16_000)
        self.declare_parameter("sample_bytes", 2)
        self.declare_parameter("frame_size", 512)
        self.declare_parameter("model_name", 'snakers4/silero-vad')

        self.sample_rate : int = self.get_parameter("sample_rate").value
        self.bytes_per_sample : int = self.get_parameter("sample_bytes").value
        self.samples_per_frame : int = self.get_parameter("frame_size").value
        model_repo : str = self.get_parameter("model_name").value

        self.required_frame_size = self.samples_per_frame * self.bytes_per_sample # seconds x nbytes
        self.state_lock = threading.Lock()
        self.get_logger().info("[Microphone] - Loading Silero VAD model")
        self.model, _ = torch.hub.load(
            repo_or_dir=model_repo, 
            model='silero_vad', 
            trust_repo=True,
        )
        self.get_logger().info("[Microphone] - Silero model load")

        torch.set_num_threads(1)
    
        # Node state
        self.threshold = 0.5
        self.counter = 0

        self.audio_buffer = bytearray()      
        self.recording_buffer = bytearray()  
        self._tmp = []
        self.tmp = ""
        self.voice_active = False 
        self.done = False
        self.patience = 30        

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        self.publisher_voice_active = self.create_publisher(Bool, "/voice_active", qos)
        self.publisher_voice = self.create_publisher(String, "/recording", qos)

        ##################
        # Subscribers
        ##################
        self.vad_cb_group = MutuallyExclusiveCallbackGroup()
        self.recorder_cb_group = MutuallyExclusiveCallbackGroup()

        self.create_subscription(
            AudioDataStamped, '/audio_stamped', self.sense_voice_callback, qos,
            callback_group=self.vad_cb_group
        )
        self.create_subscription(
            AudioDataStamped, '/audio_stamped', self.listner_voice_callback, qos,
            callback_group=self.recorder_cb_group
        )

        self.is_paused = False
        self.create_subscription(String, "/hrai/executor/status", self.status_callback, 10)
        
        self.get_logger().info("[Microphone] - Microphone ready, listen on /audio_stamped")

    def pub_state(self, state):
        """Public speech detection"""
        status_msg = Bool()
        status_msg.data = state
        self.publisher_voice_active.publish(status_msg)
    
    def pub_voice(self, wav_path):
        """Public sound recorded by microphone"""
        voice_msg = String()
        voice_msg.data = wav_path
        self.publisher_voice.publish(voice_msg)

    def status_callback(self, msg):
        """Pauses the microphone based on the state of the robot's action."""
        try:
            data = json.loads(msg.data)
            stat = data.get("state")
            
            if stat in ["plan_succeeded", "plan_failed", "rejected"]:
                self.is_paused = False
            elif stat in ["queued", "accepted", "running", "action_succeeded"]:
                self.is_paused = True
                # Empty the buffers and reset the state when pausing to avoid stale data
                with self.state_lock:
                    self.voice_active = False
                    self.done = False
                    del self.audio_buffer[:]
                    del self.recording_buffer[:]
        except Exception as e:
            pass
    
    def listner_voice_callback(self, msg):
        """Recording Thread (Group B)"""
        # Check if the node is paused, if so, skip processing
        if getattr(self, 'is_paused', False):
            return
        
        with self.state_lock:
            is_active = self.voice_active
            is_done = self.done

        if is_active:
            self.recording_buffer.extend(msg.audio.data)
            return 
        
        if is_done:
            self.tmp = bytes_to_wav(self.recording_buffer, sample_rate=self.sample_rate)
            del self.recording_buffer[:]
            
            with self.state_lock:
                self.done = False # reset safety state
            
            self.pub_voice(self.tmp)
            self.get_logger().info("[Microphone] - New .wav file ready")
            self._tmp.append(self.tmp)

            if len(self._tmp) > 100:
                self.clean_callback()
    
    def clean_callback(self, all=False):
        """Clean temp file old recording"""
        last = 0 if all else 1 
        for tmp_name in self._tmp[:len(self._tmp)-last]:
            try:
                os.unlink(tmp_name)
            except FileNotFoundError:
                pass
        
        self._tmp.clear()
        self.get_logger().info(f"[Microphone] - Old .wav file deleted")
    
    def sense_voice_callback(self, msg):
        """VAD Detector Thread (Group A)"""
        # Check if the node is paused, if so, skip processing
        if getattr(self, 'is_paused', False):
            return
        
        self.audio_buffer.extend(msg.audio.data)
        
        if len(self.audio_buffer) >= self.required_frame_size:
            frame = bytes(self.audio_buffer[:self.required_frame_size])
            del self.audio_buffer[:self.required_frame_size]

            voice_detect = False
            try:
                with torch.no_grad():
                    voice_tensor = bytes_to_torch(frame)
                    speech_prob = self.model(voice_tensor, self.sample_rate).item()
                voice_detect = speech_prob >= self.threshold
            except Exception as e:
                self.get_logger().warning(f"[Microphone][Torch] - VAD runtime error: {e}")
            
            with self.state_lock:
                if not self.voice_active and voice_detect:
                    self.voice_active = True
                    self.get_logger().info(f"[Microphone] - Start recording")
                
                if self.voice_active and not voice_detect:
                    self.counter += 1
                    self.get_logger().info(f"[Microphone] - Patience {self.counter}")
                
                if self.voice_active and voice_detect:
                    self.counter = 0
                    
                if self.counter == self.patience:
                    self.voice_active = False
                    self.counter = 0
                    self.done = True
                    self.get_logger().info(f"[Microphone] - Done recording")
                    del self.audio_buffer[:]

        with self.state_lock:
            current_state = self.voice_active

        self.pub_state(current_state)
        
        
def main():
    rclpy.init()
    node = MicrophoneNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.clean_callback(True)
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()