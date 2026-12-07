#!/usr/bin/env python3
"""Microphone, VAD and automatic speech-detection pipeline."""

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription(
        [
            Node(
                package="audio_capture",
                executable="audio_capture_node",
                name="audio_capture_node",
                output="screen",
                parameters=[
                    {
                        "format": "wave",
                        "channels": 1,
                        "sample_rate": 16000,
                    }
                ],
            ),
            Node(
                package="tiago",
                executable="microphone",
                name="microphone",
                output="screen",
                parameters=[
                    {
                        "sample_rate": 16000,
                        "sample_bytes": 2,
                        "frame_size": 512,
                        "model_name": "snakers4/silero-vad",
                    }
                ],
            ),
            Node(
                package="tiago",
                executable="automatic_speak_detection",
                name="automatic_speech_recognition_node",
                output="screen",
            ),
        ]
    )