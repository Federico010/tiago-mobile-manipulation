#!/usr/bin/env python3

from __future__ import annotations

import json
import math
import os
import subprocess
import threading
import time
from pathlib import Path
import rclpy
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
from std_msgs.msg import Bool
from tiago.msg import GraspTarget


class GraspBridge(Node):
    """Minimal bridge: goal -> target_refiner -> grasp_object -> result."""

    def __init__(self) -> None:
        super().__init__("grasp_bridge")

        share = Path(get_package_share_directory("tiago"))

        self.declare_parameter("goal_topic", "/hrai/grasp_object/goal")
        self.declare_parameter("result_topic", "/hrai/grasp_object/result")
        self.declare_parameter(
            "grasping_config",
            str(share / "config" / "grasping.yaml"),
        )
        self.declare_parameter(
            "refiner_input_json_path",
            "/tmp/tiago_planner_target.json",
        )
        self.declare_parameter(
            "refined_target_json_path",
            "/tmp/tiago_refined_target.json",
        )
        self.declare_parameter(
            "refiner_trigger_topic",
            "/hrai/grasp_refiner/start",
        )
        self.declare_parameter("refiner_warmup_sec", 3.0)
        self.declare_parameter("refiner_timeout_sec", 35.0)
        self.declare_parameter("refiner_tf_timeout_sec", 2.0)
        self.declare_parameter("lost_input_frame", "base_footprint")
        self.declare_parameter("target_output_frame", "base_footprint")
        self.declare_parameter("target_purpose_override", "pick")
        self.declare_parameter("execute", True)
        self.declare_parameter("preflight_only", False)
        self.declare_parameter("pregrasp_only", False)
        self.declare_parameter("open_gripper_at_max_before_approach", False)
        self.declare_parameter("dry_run", False)

        if not self.has_parameter("use_sim_time"):
            self.declare_parameter("use_sim_time", True)

        self.goal_topic = self._str("goal_topic")
        self.result_topic = self._str("result_topic")
        self.refiner_trigger_topic = self._str("refiner_trigger_topic")

        self.result_pub = self.create_publisher(Bool, self.result_topic, 10)
        self.refiner_trigger_pub = self.create_publisher(
            Bool,
            self.refiner_trigger_topic,
            10,
        )
        self.create_subscription(
            GraspTarget,
            self.goal_topic,
            self._on_goal,
            10,
        )

        self.lock = threading.Lock()
        self.busy = False

        self.get_logger().info(
            f"[grasp_bridge] ready: {self.goal_topic} -> "
            f"target_refiner -> grasp_object -> {self.result_topic}"
        )

    def _bool(self, name: str) -> str:
        """Return the string representation of a boolean parameter value."""
        return str(bool(self.get_parameter(name).value)).lower()

    def _str(self, name: str) -> str:
        """Return the string representation of a parameter value."""
        return str(self.get_parameter(name).value)

    def _float(self, name: str) -> float:
        """Return the float representation of a parameter value."""
        return float(self.get_parameter(name).value)

    @staticmethod
    def _validate_target(target: GraspTarget) -> None:
        """Validate the grasp target message."""

        if not target.label.strip():
            raise ValueError("Empty target label.")

        if target.frame_id.strip().lstrip("/") != "map":
            raise ValueError("Grasp target frame must be 'map'.")

        values = (
            target.x,
            target.y,
            target.z,
            target.x_min,
            target.x_max,
            target.y_min,
            target.y_max,
            target.z_min,
            target.z_max,
        )
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("Invalid grasp target coordinates.")

        if not (
            target.x_min < target.x_max
            and target.y_min < target.y_max
            and target.z_min < target.z_max
        ):
            raise ValueError("Invalid grasp target bbox.")

        bbox_center = (
            0.5 * (target.x_min + target.x_max),
            0.5 * (target.y_min + target.y_max),
            0.5 * (target.z_min + target.z_max),
        )
        centroid_error = math.dist(
            (target.x, target.y, target.z),
            bbox_center,
        )
        if centroid_error > 0.05:
            raise ValueError(
                "The grasp centroid is inconsistent with its bbox: "
                f"error={centroid_error:.3f} m."
            )

    def _on_goal(self, msg: GraspTarget) -> None:
        """Handle incoming grasp target messages."""

        try:
            self._validate_target(msg)
        except ValueError as error:
            self.get_logger().error(f"[grasp_bridge] {error}")
            self.result_pub.publish(Bool(data=False))
            return

        with self.lock:
            if self.busy:
                self.get_logger().warning(
                    f"[grasp_bridge] Busy. Ignoring request for {msg.label!r}."
                )
                self.result_pub.publish(Bool(data=False))
                return
            self.busy = True

        threading.Thread(
            target=self._run_pipeline,
            args=(msg,),
            daemon=True,
        ).start()

    def _run_pipeline(self, target: GraspTarget) -> None:
        """Run the grasp pipeline for a given target."""

        label = target.label.strip().lower()
        object_id = f"grasp_{label}"

        try:
            if bool(self.get_parameter("dry_run").value):
                self.get_logger().warning(
                    f"[grasp_bridge] DRY RUN for target={label!r}."
                )
                self.result_pub.publish(Bool(data=True))
                return

            self._write_refiner_input(target, object_id, label)

            if not self._run_refiner(object_id, label):
                self.result_pub.publish(Bool(data=False))
                return

            success = self._run_grasp_object(object_id, label)
            self.result_pub.publish(Bool(data=success))

            log = self.get_logger().info if success else self.get_logger().error
            state = "completed" if success else "failed"
            log(
                f"[grasp_bridge] grasp pipeline {state} "
                f"for target={label!r}."
            )
        except Exception as error:
            self.get_logger().error(f"[grasp_bridge] Pipeline error: {error}")
            self.result_pub.publish(Bool(data=False))
        finally:
            with self.lock:
                self.busy = False

    def _write_refiner_input(
        self,
        target: GraspTarget,
        object_id: str,
        label: str,
    ) -> None:
        """Write the input JSON for the target_refiner node."""

        output = Path(self._str("refiner_input_json_path")).expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)

        document = [{
            "id": object_id,
            "label": label,
            "frame_id": target.frame_id.strip().lstrip("/"),
            "centroid": [target.x, target.y, target.z],
            "bbox": {
                "x_min": target.x_min,
                "x_max": target.x_max,
                "y_min": target.y_min,
                "y_max": target.y_max,
                "z_min": target.z_min,
                "z_max": target.z_max,
            },
            "yaw": 0.0,
        }]

        temporary = output.with_suffix(output.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(document, stream, indent=2)
            stream.write("\n")
        os.replace(temporary, output)

    def _run_refiner(self, object_id: str, label: str) -> bool:
        """Run the target_refiner node as a subprocess and wait for it to complete."""

        output_json = self._str("refined_target_json_path")
        command = [
            "ros2", "run", "tiago", "target_refiner",
            "--ros-args",
            "--params-file", self._str("grasping_config"),
            "-p", f"use_sim_time:={self._bool('use_sim_time')}",
            "-p", f"target_json_path:={self._str('refiner_input_json_path')}",
            "-p", f"target_label:={label}",
            "-p", f"target_id:={object_id}",
            "-p", f"output_json_path:={output_json}",
            "-p", f"navigation_result_topic:={self.refiner_trigger_topic}",
            "-p", f"base_frame:={self._str('target_output_frame')}",
            "-p", f"tf_timeout_sec:={self._float('refiner_tf_timeout_sec')}",
        ]

        self.get_logger().info("[grasp_bridge] Running target_refiner.")
        self.get_logger().info("[grasp_bridge] " + " ".join(command))
        process = subprocess.Popen(command)

        ready_deadline = time.time() + 5.0
        while time.time() < ready_deadline:
            if process.poll() is not None:
                self.get_logger().error(
                    "[grasp_bridge] target_refiner exited early with code "
                    f"{process.returncode}."
                )
                return False
            if self.refiner_trigger_pub.get_subscription_count() > 0:
                break
            time.sleep(0.1)

        warmup = self._float("refiner_warmup_sec")
        if warmup > 0.0:
            self.get_logger().info(
                f"[grasp_bridge] Waiting {warmup:.1f}s before triggering refiner."
            )
            end = time.time() + warmup
            while time.time() < end:
                if process.poll() is not None:
                    self.get_logger().error(
                        "[grasp_bridge] target_refiner exited during warmup "
                        f"with code {process.returncode}."
                    )
                    return False
                time.sleep(0.1)

        self.get_logger().info(
            f"[grasp_bridge] Triggering target_refiner on "
            f"{self.refiner_trigger_topic}."
        )
        for _ in range(3):
            self.refiner_trigger_pub.publish(Bool(data=True))
            time.sleep(0.15)

        try:
            return_code = process.wait(
                timeout=self._float("refiner_timeout_sec")
            )
        except subprocess.TimeoutExpired:
            self.get_logger().error("[grasp_bridge] target_refiner timed out.")
            process.terminate()
            try:
                process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                process.kill()
            return False

        if return_code != 0:
            self.get_logger().error(
                f"[grasp_bridge] target_refiner failed with code {return_code}."
            )
            return False

        if not Path(output_json).is_file():
            self.get_logger().error(
                f"[grasp_bridge] target_refiner did not create {output_json}."
            )
            return False

        self.get_logger().info(
            f"[grasp_bridge] target_refiner completed: {output_json}"
        )
        return True

    def _run_grasp_object(self, object_id: str, label: str) -> bool:
        """Run the grasp_object node as a subprocess and wait for it to complete."""

        command = [
            "ros2", "run", "tiago", "grasp_object",
            "--ros-args",
            "--params-file", self._str("grasping_config"),
            "-p", f"use_sim_time:={self._bool('use_sim_time')}",
            "-p", f"execute:={self._bool('execute')}",
            "-p", f"preflight_only:={self._bool('preflight_only')}",
            "-p", f"pregrasp_only:={self._bool('pregrasp_only')}",
            "-p", f"target_json_path:={self._str('refined_target_json_path')}",
            "-p", f"lost_input_frame:={self._str('lost_input_frame')}",
            "-p", f"target_output_frame:={self._str('target_output_frame')}",
            "-p", f"target_label:={label}",
            "-p", f"target_id:={object_id}",
            "-p", f"target_purpose_override:={self._str('target_purpose_override')}",
            "-p",
            (
                "open_gripper_at_max_before_approach:="
                f"{self._bool('open_gripper_at_max_before_approach')}"
            ),
        ]

        self.get_logger().info("[grasp_bridge] Running grasp_object.")
        self.get_logger().info("[grasp_bridge] " + " ".join(command))
        result = subprocess.run(command, check=False)
        return result.returncode == 0


def main(args=None) -> None:
    rclpy.init(args=args)
    node = GraspBridge()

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