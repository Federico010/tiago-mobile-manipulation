#!/usr/bin/env python3

import json
import time
from pathlib import Path
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
from std_msgs.msg import Bool, String

FINAL_STATES = ("plan_failed", "plan_succeeded", "rejected")


class EventNode(Node):
    def __init__(self):
        super().__init__("event_node")

        self.declare_parameter("event_name", "fire")
        self.event_name = str(self.get_parameter("event_name").value)

        config = self.load_config(self.event_name)

        self.enabled = bool(config.get("enabled", True))
        self.start_delay_s = float(config.get("start_delay_s", 80.0))
        self.injection_time_s = float(config.get("injection_time_s", 5.0))
        self.repeat_count = int(config.get("repeat_count", 2))
        self.post_stop_delay_s = float(config.get("post_stop_delay_s", 0.8))
        self.stop_repeat_count = int(config.get("stop_repeat_count", 3))

        self.stop_topic = str(config.get("stop_topic", "/hrai/executor/stop"))
        self.status_topic = str(config.get("executor_status_topic", "/hrai/executor/status"))
        self.transcription_topic = str(config.get("transcription_topic", "/transcription"))

        self.play_audio = bool(config.get("play_audio", True))
        self.audio_reply_topic = str(config.get("audio_reply_topic", "/audio_reply"))
        self.transcript = str(config["transcript"])
        self.audio_text = str(config.get("audio_text", self.transcript))

        self.stop_pub = self.create_publisher(Bool, self.stop_topic, 10)
        self.transcription_pub = self.create_publisher(String, self.transcription_topic, 10)
        self.audio_reply_pub = self.create_publisher(String, self.audio_reply_topic, 10)

        self.status_sub = self.create_subscription(
            String,
            self.status_topic,
            self.status_callback,
            10,
        )

        self.started_at = time.monotonic()
        self.stop_sent = False
        self.plan_stopped = False
        self.inject_started_at = None
        self.inject_count = 0
        self.done = not self.enabled

        self.timer = self.create_timer(0.05, self.tick)

        if self.enabled:
            self.get_logger().info(
                f"Event '{self.event_name}' ready. Stop after {self.start_delay_s:.1f}s; "
                f"inject {self.repeat_count} transcript(s) in {self.injection_time_s:.1f}s."
            )
        else:
            self.get_logger().info(f"Event '{self.event_name}' is disabled.")

    def load_config(self, event_name):
        candidates = [
            Path(get_package_share_directory("tiago")) / "config" / "event.yaml",
            Path("/root/exchange/exchange/src/tiago/config/event.yaml"),
        ]

        for path in candidates:
            if not path.exists():
                continue

            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            events = data.get("event", {})
            defaults = events.get("defaults", {})

            if event_name not in events:
                raise ValueError(f"Event '{event_name}' not found in {path}")

            config = dict(defaults)
            config.update(events[event_name])
            return config

        raise FileNotFoundError("event.yaml not found")

    def stop_plan(self):
        msg = Bool(data=True)

        for _ in range(self.stop_repeat_count):
            self.stop_pub.publish(msg)

        self.stop_sent = True
        self.get_logger().warning(
            f"Event '{self.event_name}' requested current plan stop on {self.stop_topic}."
        )

    def status_callback(self, msg):
        if not self.stop_sent or self.plan_stopped:
            return

        try:
            state = json.loads(msg.data).get("state")
        except Exception:
            return

        if state not in FINAL_STATES:
            return

        self.plan_stopped = True
        self.inject_started_at = time.monotonic() + self.post_stop_delay_s

        self.get_logger().warning(
            f"Executor is no longer busy, status={state!r}. "
            f"Starting '{self.event_name}' transcript injection."
        )

    def tick(self):
        if self.done:
            return

        now = time.monotonic()

        if not self.stop_sent and now - self.started_at >= self.start_delay_s:
            self.stop_plan()
            return

        if not self.plan_stopped or self.inject_started_at is None:
            return

        if now < self.inject_started_at:
            return

        if self.inject_count >= self.repeat_count:
            self.done = True
            self.get_logger().info(f"Event '{self.event_name}' completed.")
            return

        if self.repeat_count <= 1:
            next_time = self.inject_started_at
        else:
            step = self.injection_time_s / (self.repeat_count - 1)
            next_time = self.inject_started_at + self.inject_count * step

        if now < next_time:
            return

        if self.play_audio:
            self.audio_reply_pub.publish(String(data=self.audio_text))

        self.transcription_pub.publish(String(data=self.transcript))
        self.inject_count += 1

        self.get_logger().warning(
            f"Injected '{self.event_name}' transcript "
            f"{self.inject_count}/{self.repeat_count}: {self.transcript!r}"
        )


def main(args=None):
    rclpy.init(args=args)
    node = EventNode()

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