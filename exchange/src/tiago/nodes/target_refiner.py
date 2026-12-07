#!/usr/bin/env python3
"""
Post-navigation local target refinement.

Waits for /hrai/navigation/result == True, lowers the head, reads a few
PointCloud2 samples around the expected target, removes the support surface,
writes a target expressed in base_footprint, restores the head, then exits.

No VLM, YOLO, Open3D or extra packages.
"""

import copy
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import rclpy
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration as MsgDuration
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Bool
from tf2_ros import Buffer, TransformException, TransformListener
from trajectory_msgs.msg import JointTrajectoryPoint

from utils.action import *
Vec3 = Tuple[float, float, float]


@dataclass
class Target:
    raw: Dict
    frame: str
    center: Vec3
    size: Vec3
    yaw: float


class TargetRefiner(Node):
    def __init__(self) -> None:
        super().__init__("target_refiner")

        # ---------- Input / output ----------
        self.declare_parameter(
            "target_json_path",
            "/root/exchange/exchange/src/tiago/config/semantic_graph.json",
        )
        self.declare_parameter("target_label", "bottle")
        self.declare_parameter("target_id", "")
        self.declare_parameter(
            "output_json_path",
            "/tmp/tiago_refined_target.json",
        )

        # ---------- ROS interfaces ----------
        self.declare_parameter(
            "navigation_result_topic",
            "/hrai/navigation/result",
        )
        self.declare_parameter(
            "pointcloud_topic",
            "/head_front_camera/depth/points",
        )
        self.declare_parameter(
            "head_action",
            "/head_controller/follow_joint_trajectory",
        )
        self.declare_parameter("base_frame", "base_footprint")

        # ---------- Head ----------
        self.declare_parameter("head_pan_rad", 0.0)
        self.declare_parameter("head_pitch_rad", -0.55)
        self.declare_parameter("head_motion_sec", 1.0)
        self.declare_parameter("head_settle_sec", 1.0)
        self.declare_parameter("restore_head_after_refinement", True)
        self.declare_parameter("head_action_timeout_sec", 5.0)

        # ---------- Geometry ----------
        self.declare_parameter("roi_xy_radius_m", 0.30)
        self.declare_parameter("bottom_clearance_m", 0.08)
        self.declare_parameter("upper_margin_m", 0.10)
        self.declare_parameter("point_stride", 4)
        self.declare_parameter("voxel_size_m", 0.012)
        self.declare_parameter("min_roi_points", 40)
        self.declare_parameter("min_component_points", 30)
        self.declare_parameter("min_component_voxels", 4)
        self.declare_parameter("max_component_extent_m", 0.25)
        self.declare_parameter("max_correction_m", 0.30)
        self.declare_parameter("fallback_xy_radius_m", 0.45)
        self.declare_parameter("fallback_max_correction_m", 0.50)
        self.declare_parameter("fallback_z_min_m", 0.20)
        self.declare_parameter("fallback_z_max_m", 1.10)
        self.declare_parameter("implausible_prior_center_z_m", 0.20)
        self.declare_parameter("implausible_prior_xy_extent_m", 0.30)
        self.declare_parameter("support_z_min_m", 0.25)
        self.declare_parameter("support_z_max_m", 0.85)
        self.declare_parameter("support_histogram_bin_m", 0.015)
        self.declare_parameter("support_clearance_m", 0.018)
        self.declare_parameter("min_object_height_m", 0.05)
        self.declare_parameter("max_object_height_m", 0.45)
        self.declare_parameter("min_object_xy_extent_m", 0.010)
        self.declare_parameter("bbox_padding_m", 0.006)
        self.declare_parameter("refinement_samples", 3)
        self.declare_parameter("refinement_timeout_sec", 8.0)
        self.declare_parameter("tf_timeout_sec", 0.30)

        self.target_json_path = Path(
            str(self.get_parameter("target_json_path").value)
        ).expanduser()

        self.target_label = str(
            self.get_parameter("target_label").value
        ).strip().lower()

        self.target_id = str(
            self.get_parameter("target_id").value
        ).strip()

        self.output_json_path = Path(
            str(self.get_parameter("output_json_path").value)
        ).expanduser()

        self.base_frame = clean_frame(
            self.get_parameter("base_frame").value
        )

        self.head_pan = float(
            self.get_parameter("head_pan_rad").value
        )
        self.head_pitch = float(
            self.get_parameter("head_pitch_rad").value
        )
        self.head_motion_sec = float(
            self.get_parameter("head_motion_sec").value
        )
        self.head_settle_sec = float(
            self.get_parameter("head_settle_sec").value
        )
        self.restore_head = bool(
            self.get_parameter(
                "restore_head_after_refinement"
            ).value
        )
        self.head_action_timeout = float(
            self.get_parameter(
                "head_action_timeout_sec"
            ).value
        )

        self.roi_radius = float(
            self.get_parameter("roi_xy_radius_m").value
        )
        self.bottom_clearance = float(
            self.get_parameter("bottom_clearance_m").value
        )
        self.upper_margin = float(
            self.get_parameter("upper_margin_m").value
        )
        self.point_stride = max(
            1,
            int(self.get_parameter("point_stride").value),
        )
        self.voxel_size = float(
            self.get_parameter("voxel_size_m").value
        )
        self.min_roi_points = int(
            self.get_parameter("min_roi_points").value
        )
        self.min_component_points = int(
            self.get_parameter("min_component_points").value
        )
        self.min_component_voxels = int(
            self.get_parameter("min_component_voxels").value
        )
        self.max_component_extent = float(
            self.get_parameter(
                "max_component_extent_m"
            ).value
        )
        self.max_correction = float(
            self.get_parameter("max_correction_m").value
        )
        self.fallback_radius = float(self.get_parameter("fallback_xy_radius_m").value)
        self.fallback_max_correction = float(
            self.get_parameter("fallback_max_correction_m").value
        )
        self.fallback_z_min = float(self.get_parameter("fallback_z_min_m").value)
        self.fallback_z_max = float(self.get_parameter("fallback_z_max_m").value)
        self.implausible_prior_center_z = float(
            self.get_parameter("implausible_prior_center_z_m").value
        )
        self.implausible_prior_xy_extent = float(
            self.get_parameter("implausible_prior_xy_extent_m").value
        )
        self.support_z_min = float(self.get_parameter("support_z_min_m").value)
        self.support_z_max = float(self.get_parameter("support_z_max_m").value)
        self.support_bin_size = float(
            self.get_parameter("support_histogram_bin_m").value
        )
        self.support_clearance = float(
            self.get_parameter("support_clearance_m").value
        )
        self.min_object_height = float(
            self.get_parameter("min_object_height_m").value
        )
        self.max_object_height = float(
            self.get_parameter("max_object_height_m").value
        )
        self.min_object_xy_extent = float(
            self.get_parameter("min_object_xy_extent_m").value
        )
        self.bbox_padding = float(self.get_parameter("bbox_padding_m").value)
        self.required_samples = max(
            1,
            int(
                self.get_parameter(
                    "refinement_samples"
                ).value
            ),
        )
        self.refinement_timeout = float(
            self.get_parameter(
                "refinement_timeout_sec"
            ).value
        )
        self.tf_timeout = float(
            self.get_parameter("tf_timeout_sec").value
        )

        try:
            self.output_json_path.unlink(missing_ok=True)
        except OSError as error:
            self.get_logger().warning(
                f"Could not remove stale refined target: {error}"
            )

        self.tf_buffer = Buffer(node=self)
        self.tf_listener = TransformListener(
            self.tf_buffer,
            self,
            spin_thread=False,
        )

        cloud_qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )

        self.head_client = ActionClient(
            self,
            FollowJointTrajectory,
            str(self.get_parameter("head_action").value),
        )

        self.create_subscription(
            Bool,
            str(
                self.get_parameter(
                    "navigation_result_topic"
                ).value
            ),
            self.on_navigation_result,
            10,
        )

        self.create_subscription(
            PointCloud2,
            str(
                self.get_parameter(
                    "pointcloud_topic"
                ).value
            ),
            self.on_cloud,
            cloud_qos,
        )

        self.create_timer(0.10, self.tick)

        self.state = "waiting_navigation"
        self.finished = False
        self.exit_code = 1

        self.collect_after_ns = 0
        self.deadline_ns = 0

        self.prior_in_base: Optional[Target] = None
        self.refined_samples: List[Target] = []
        self.latest_cloud: Optional[PointCloud2] = None
        self.latest_cloud_received_ns = 0
        self.cloud_messages = 0
        self.cloud_errors = 0
        self.last_cloud_detail = "no cloud processed"

        self.get_logger().info(
            "READY: waiting for Nav2 success. "
            "Then I lower the head and refine the target."
        )

    # --------------------------------------------------------------
    # Target parsing
    # --------------------------------------------------------------

    def read_target(self) -> Target:
        """Read the target from the JSON file and return it as a Target object."""
        with self.target_json_path.open(
            "r",
            encoding="utf-8",
        ) as stream:
            document = json.load(stream)

        root_frame = ""

        if isinstance(document, dict):
            root_frame = clean_frame(
                document.get("frame_id", "")
            )
            nodes = document.get("objects", [document])

        elif isinstance(document, list):
            nodes = document

        else:
            raise RuntimeError(
                "Target JSON must be an object or an array."
            )

        selected = None

        for node in nodes:
            if not isinstance(node, dict):
                continue

            node_id = str(
                node.get(
                    "id",
                    node.get(
                        "object_id",
                        node.get("uuid", ""),
                    ),
                )
            ).strip()
            label = str(
                node.get("label", "")
            ).strip().lower()

            if self.target_id and node_id == self.target_id:
                selected = node
                break

            if not self.target_id and label == self.target_label:
                selected = node
                break

        if selected is None:
            raise RuntimeError(
                f"Target not found: "
                f"id={self.target_id!r}, "
                f"label={self.target_label!r}."
            )

        bbox = selected.get("bbox")

        if not isinstance(bbox, dict):
            raise RuntimeError("Target has no valid bbox.")

        x_min = float(bbox["x_min"])
        x_max = float(bbox["x_max"])
        y_min = float(bbox["y_min"])
        y_max = float(bbox["y_max"])
        z_min = float(bbox["z_min"])
        z_max = float(bbox["z_max"])

        centroid = selected.get("centroid")

        if isinstance(centroid, (list, tuple)) and len(centroid) == 3:
            center = (
                float(centroid[0]),
                float(centroid[1]),
                float(centroid[2]),
            )
        else:
            center = (
                0.5 * (x_min + x_max),
                0.5 * (y_min + y_max),
                0.5 * (z_min + z_max),
            )

        frame = clean_frame(
            selected.get("frame_id", root_frame)
        )

        if not frame:
            raise RuntimeError("Target frame_id is empty.")

        return Target(
            raw=copy.deepcopy(selected),
            frame=frame,
            center=center,
            size=(
                x_max - x_min,
                y_max - y_min,
                z_max - z_min,
            ),
            yaw=float(selected.get("yaw", 0.0)),
        )

    def target_to_base(self, target: Target) -> Target:
        """Transform the target to the base frame and return a new Target object."""
        if target.frame == self.base_frame:
            return target

        transform = self.tf_buffer.lookup_transform(
            self.base_frame,
            target.frame,
            Time(),
            timeout=Duration(seconds=self.tf_timeout),
        ).transform

        return Target(
            raw=target.raw,
            frame=self.base_frame,
            center=transform_point(target.center, transform),
            size=target.size,
            yaw=wrap(
                target.yaw
                + yaw_from_quaternion(transform.rotation)
            ),
        )

    # --------------------------------------------------------------
    # Navigation and head
    # --------------------------------------------------------------

    def on_navigation_result(self, message: Bool) -> None:
        """Handle the navigation result message, triggering head 
        movement and target refinement if successful."""
        if self.state != "waiting_navigation":
            return

        if not message.data:
            self.finish(False, "Nav2 reported failure.")
            return

        try:
            target = self.read_target()
            self.prior_in_base = self.target_to_base(target)
        except Exception as error:
            self.finish(
                False,
                f"Could not prepare target prior: {error}",
            )
            return

        prior = self.prior_in_base

        self.get_logger().info(
            "NAV2 SUCCESS. Prior in base_footprint: "
            f"x={prior.center[0]:.3f}, "
            f"y={prior.center[1]:.3f}, "
            f"z={prior.center[2]:.3f}."
        )

        if self._use_fallback(prior):
            self.get_logger().warning(
                "Implausible planner bbox: using its XY center only as a rough prior."
            )

        self.state = "lowering_head"
        self.move_head(
            self.head_pan,
            self.head_pitch,
            self.after_head_down,
        )

    def move_head(self, pan: float, pitch: float, done) -> None:
        """Send a head motion goal to the action server and call 'done' when finished."""
        if not self.head_client.wait_for_server(
            timeout_sec=self.head_action_timeout
        ):
            done(False, "head action server unavailable")
            return

        seconds = int(self.head_motion_sec)
        nanoseconds = int(
            (self.head_motion_sec - seconds)
            * 1_000_000_000
        )

        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = [
            "head_1_joint",
            "head_2_joint",
        ]

        goal.trajectory.points = [
            JointTrajectoryPoint(
                positions=[pan, pitch],
                time_from_start=MsgDuration(
                    sec=seconds,
                    nanosec=nanoseconds,
                ),
            )
        ]

        self.get_logger().info(
            f"Move head: pan={pan:.2f}, pitch={pitch:.2f}."
        )

        future = self.head_client.send_goal_async(goal)

        future.add_done_callback(
            lambda result: self.on_head_goal_response(
                result,
                done,
            )
        )

    def on_head_goal_response(self, future, done) -> None:
        """Handle the response from the head action server and call 'done' when finished."""
        try:
            handle = future.result()
        except Exception as error:
            done(False, f"Head goal send failed: {error}")
            return

        if handle is None or not handle.accepted:
            done(False, "Head goal rejected.")
            return

        result_future = handle.get_result_async()

        result_future.add_done_callback(
            lambda result: self.on_head_result(
                result,
                done,
            )
        )

    @staticmethod
    def on_head_result(future, done) -> None:
        """Handle the result from the head action server and call 'done' when finished."""
        try:
            result = future.result()

            success = (
                result is not None
                and result.status
                == GoalStatus.STATUS_SUCCEEDED
            )

        except Exception as error:
            done(False, f"Head result failed: {error}")
            return

        done(
            success,
            "" if success else "Head motion failed.",
        )

    def after_head_down(self, success: bool, detail: str) -> None:
        """Handle the completion of the head-down motion, starting the cloud collection if successful."""
        if not success:
            self.finish(False, detail)
            return

        now = self.get_clock().now().nanoseconds

        self.collect_after_ns = now + int(
            self.head_settle_sec * 1_000_000_000
        )

        self.deadline_ns = self.collect_after_ns + int(
            self.refinement_timeout * 1_000_000_000
        )

        self.state = "settling"

        self.get_logger().info(
            "Head is down. Waiting for cloud stabilization."
        )

    def after_head_restore(self, success: bool, detail: str) -> None:
        """Handle the completion of the head restore motion, finishing the refinement process."""
        if not success:
            self.get_logger().warning(
                "Target refinement succeeded but head restore "
                f"failed: {detail}"
            )

        self.finish(True, "Target refinement complete.")

    # --------------------------------------------------------------
    # Point-cloud refinement
    # --------------------------------------------------------------

    def tick(self) -> None:
        """Periodic tick to check for state transitions and timeouts."""
        if self.finished:
            return

        now = self.get_clock().now().nanoseconds

        if (
            self.state == "settling"
            and now >= self.collect_after_ns
        ):
            self.state = "collecting"

            self.get_logger().info(
                "Collecting local PointCloud2 samples."
            )

            # Process a cloud received during the final part of head settling.
            # This avoids depending on the exact DDS callback scheduling instant.
            max_cached_age_ns = 500_000_000
            if (
                self.latest_cloud is not None
                and now - self.latest_cloud_received_ns
                <= max_cached_age_ns
            ):
                cached = self.latest_cloud
                self.latest_cloud = None
                self.get_logger().info(
                    "Using a fresh PointCloud2 cached during head settling."
                )
                self.process_cloud(cached)

        if (
            self.state in {"settling", "collecting"}
            and self.deadline_ns
            and now > self.deadline_ns
        ):
            if self.cloud_messages == 0:
                detail = "No PointCloud2 received."
            elif self.cloud_errors == self.cloud_messages:
                detail = f"Every PointCloud2 sample failed: {self.last_cloud_detail}"
            else:
                detail = (
                    "Cloud received, but no stable graspable component passed "
                    f"the filters. Last sample: {self.last_cloud_detail}"
                )
            self.finish(
                False,
                detail,
            )

    def on_cloud(self, cloud: PointCloud2) -> None:
        """Handle incoming PointCloud2 messages, processing them if in the collecting state."""
        self.latest_cloud = cloud
        self.latest_cloud_received_ns = self.get_clock().now().nanoseconds

        if self.state != "collecting" or self.finished:
            return

        self.latest_cloud = None
        self.process_cloud(cloud)

    def process_cloud(self, cloud: PointCloud2) -> None:
        """Process a PointCloud2 message, refining the target if in the collecting state."""
        if self.state != "collecting" or self.finished:
            return

        self.cloud_messages += 1

        try:
            refined = self.refine_cloud(cloud)
        except Exception as error:
            self.cloud_errors += 1
            self.last_cloud_detail = str(error)
            self.get_logger().warning(
                f"Cloud sample skipped: {error}"
            )
            return

        if refined is None:
            return

        self.refined_samples.append(refined)

        self.get_logger().info(
            f"Valid local sample "
            f"{len(self.refined_samples)}/"
            f"{self.required_samples}: "
            f"x={refined.center[0]:.3f}, "
            f"y={refined.center[1]:.3f}."
        )

        if len(self.refined_samples) < self.required_samples:
            return

        final_target = self.median_target(
            self.refined_samples
        )

        self.write_target(final_target)

        prior = self.prior_in_base
        dx = final_target.center[0] - prior.center[0]
        dy = final_target.center[1] - prior.center[1]

        self.get_logger().info("=" * 72)
        self.get_logger().info("REFINEMENT SUCCESS")
        self.get_logger().info(
            "Prior   : "
            f"x={prior.center[0]:.3f}, "
            f"y={prior.center[1]:.3f}, "
            f"z={prior.center[2]:.3f}"
        )
        self.get_logger().info(
            "Refined : "
            f"x={final_target.center[0]:.3f}, "
            f"y={final_target.center[1]:.3f}, "
            f"z={final_target.center[2]:.3f}"
        )
        self.get_logger().info(
            "Correction: "
            f"dx={dx * 100.0:+.1f} cm, "
            f"dy={dy * 100.0:+.1f} cm, "
            f"|d|={math.hypot(dx, dy) * 100.0:.1f} cm"
        )
        self.get_logger().info(
            f"Saved: {self.output_json_path}"
        )
        self.get_logger().info("=" * 72)

        if self.restore_head:
            self.state = "restoring_head"
            self.move_head(
                0.0,
                0.0,
                self.after_head_restore,
            )
        else:
            self.finish(True, "Target refinement complete.")

    def refine_cloud(self, cloud: PointCloud2) -> Optional[Target]:
        """Refine the target using a single PointCloud2 sample, 
        returning a new Target object or None if refinement fails."""
        if self.prior_in_base is None:
            raise RuntimeError("Target prior is not ready.")

        cloud_frame = clean_frame(cloud.header.frame_id)

        if not cloud_frame:
            raise RuntimeError("PointCloud2 has no frame_id.")

        transform = self.tf_buffer.lookup_transform(
            self.base_frame,
            cloud_frame,
            Time(),
            timeout=Duration(seconds=self.tf_timeout),
        ).transform

        points: List[Vec3] = []
        raw_count = 0

        for index, raw in enumerate(
            point_cloud2.read_points(
                cloud,
                field_names=("x", "y", "z"),
                skip_nans=True,
            )
        ):
            raw_count += 1
            if index % self.point_stride:
                continue

            points.append(
                transform_point(
                    (float(raw[0]), float(raw[1]), float(raw[2])),
                    transform,
                )
            )

        if not points:
            self.last_cloud_detail = f"raw={raw_count}, after_stride=0"
            return None

        target = self.prior_in_base
        x0, y0, z0 = target.center
        sx, sy, sz = target.size
        fallback = self._use_fallback(target)
        radius = max(self.roi_radius, self.fallback_radius) if fallback else self.roi_radius
        max_correction = (
            max(self.max_correction, self.fallback_max_correction)
            if fallback
            else self.max_correction
        )
        x_min, x_max = x0 - radius, x0 + radius
        y_min, y_max = y0 - radius, y0 + radius
        support_z = None

        if fallback:
            support_z = self._support_height(points, x_min, x_max, y_min, y_max)
            if support_z is None:
                self.last_cloud_detail = (
                    f"mode=fallback raw={raw_count}, after_stride={len(points)}, "
                    "support_plane=not_found"
                )
                return None

            z_min = max(self.fallback_z_min, support_z + self.support_clearance)
            z_max = min(self.fallback_z_max, support_z + self.max_object_height)
        else:
            z_min = z0 - 0.5 * sz + self.bottom_clearance
            z_max = z0 + 0.5 * sz + self.upper_margin

        # count, sums XYZ, min/max XYZ. XY voxels keep vertical object shape
        # statistics while preserving the original lightweight clustering.
        cells: Dict[Tuple[int, int], List[float]] = {}
        inside_xy = 0
        inside_xyz = 0

        for x, y, z in points:
            if not (
                x_min <= x <= x_max
                and y_min <= y <= y_max
            ):
                continue

            inside_xy += 1
            if not z_min <= z <= z_max:
                continue

            inside_xyz += 1

            key = (
                math.floor((x - x_min) / self.voxel_size),
                math.floor((y - y_min) / self.voxel_size),
            )
            cell = cells.get(key)

            if cell is None:
                cells[key] = [
                    1.0, x, y, z,
                    x, x, y, y, z, z,
                ]
            else:
                cell[0] += 1.0
                cell[1] += x
                cell[2] += y
                cell[3] += z
                cell[4] = min(cell[4], x)
                cell[5] = max(cell[5], x)
                cell[6] = min(cell[6], y)
                cell[7] = max(cell[7], y)
                cell[8] = min(cell[8], z)
                cell[9] = max(cell[9], z)

        if inside_xyz < self.min_roi_points:
            self.last_cloud_detail = (
                f"mode={'fallback' if fallback else 'narrow'} raw={raw_count}, "
                f"after_stride={len(points)}, inside_xy={inside_xy}, "
                f"inside_xyz={inside_xyz}, cells={len(cells)}"
            )
            return None

        best = None
        components = self.connected_components(cells)
        valid_components = 0

        for component in components:
            if len(component) < self.min_component_voxels:
                continue

            count = sum_x = sum_y = sum_z = 0.0
            min_x = min_y = min_z = float("inf")
            max_x = max_y = max_z = float("-inf")

            for key in component:
                cell = cells[key]
                count += cell[0]
                sum_x += cell[1]
                sum_y += cell[2]
                sum_z += cell[3]
                min_x, max_x = min(min_x, cell[4]), max(max_x, cell[5])
                min_y, max_y = min(min_y, cell[6]), max(max_y, cell[7])
                min_z, max_z = min(min_z, cell[8]), max(max_z, cell[9])

            if count < self.min_component_points:
                continue

            extent_x = max_x - min_x
            extent_y = max_y - min_y
            extent_z = max_z - min_z

            if (
                extent_x > self.max_component_extent
                or extent_y > self.max_component_extent
                or max(extent_x, extent_y) < self.min_object_xy_extent
                or extent_z < self.min_object_height
                or extent_z > self.max_object_height
            ):
                continue

            center_x = sum_x / count
            center_y = sum_y / count
            center_z = 0.5 * (min_z + max_z)
            distance = math.hypot(center_x - x0, center_y - y0)

            if distance > max_correction:
                continue
            
            # Score the candidate component based on distance, size, and aspect ratio
            if fallback:
                max_xy = max(extent_x, extent_y, self.min_object_xy_extent)
                aspect = extent_z / max_xy
                if self.target_label in {"bottle", "bottles"} and aspect < 1.25:
                    continue

                score = (
                    distance / max(max_correction, 1e-6)
                    + 0.15 * max_xy / max(self.max_component_extent, 1e-6)
                    - 0.20 * min(extent_z / self.max_object_height, 1.0)
                )
                if self.target_label in {"bottle", "bottles"}:
                    score += 0.20 * abs(math.log(max(aspect, 1e-6) / 3.0))
            else:
                size_error = (
                    abs(extent_x - sx) / max(sx, 0.03)
                    + abs(extent_y - sy) / max(sy, 0.03)
                    + abs(extent_z - sz) / max(sz, 0.05)
                )
                score = 2.0 * distance / radius + 0.20 * size_error

            score -= 0.05 * min(count / 100.0, 1.0)
            min_xy_size = self.min_object_xy_extent + 2.0 * self.bbox_padding

            candidate = {
                "score": score,
                "center": (center_x, center_y, center_z),
                "size": (
                    max(extent_x + 2.0 * self.bbox_padding, min_xy_size),
                    max(extent_y + 2.0 * self.bbox_padding, min_xy_size),
                    extent_z + 2.0 * self.bbox_padding,
                ),
            }
            valid_components += 1

            if (
                best is None
                or candidate["score"] < best["score"]
            ):
                best = candidate

        if best is None:
            self.last_cloud_detail = (
                f"mode={'fallback' if fallback else 'narrow'} raw={raw_count}, "
                f"after_stride={len(points)}, inside_xy={inside_xy}, "
                f"inside_xyz={inside_xyz}, cells={len(cells)}, "
                f"components={len(components)}, valid_components=0"
            )
            return None

        # Report support height details if available
        support_detail = "" if support_z is None else f", support_z={support_z:.3f}"
        self.last_cloud_detail = (
            f"mode={'fallback' if fallback else 'narrow'} raw={raw_count}, "
            f"after_stride={len(points)}, inside_xy={inside_xy}, "
            f"inside_xyz={inside_xyz}, cells={len(cells)}, "
            f"components={len(components)}, valid_components={valid_components}"
            f"{support_detail}"
        )
        self.get_logger().info("Cloud filtering: " + self.last_cloud_detail)

        return Target(
            raw=target.raw,
            frame=self.base_frame,
            center=best["center"],
            size=best["size"],
            yaw=target.yaw,
        )

    def _use_fallback(self, target: Target) -> bool:
        """Determine whether to use fallback mode based on the target's center and size."""
        return (
            target.center[2] < self.implausible_prior_center_z
            or max(target.size[:2]) > self.implausible_prior_xy_extent
        )

    def _support_height(self, points: List[Vec3], x_min: float, x_max: float, y_min: float, y_max: float) -> Optional[float]:
        """Estimate the support height (Z) from the given points within the specified XY bounds."""
        if self.support_bin_size <= 0.0:
            raise RuntimeError("support_histogram_bin_m must be positive.")

        values = [
            z
            for x, y, z in points
            if x_min <= x <= x_max
            and y_min <= y <= y_max
            and self.support_z_min <= z <= self.support_z_max
        ]
        if len(values) < self.min_roi_points:
            return None

        bins: Dict[int, int] = {}
        for z in values:
            key = math.floor(z / self.support_bin_size)
            bins[key] = bins.get(key, 0) + 1

        key = max(
            bins,
            key=lambda item: sum(bins.get(item + offset, 0) for offset in (-1, 0, 1)),
        )
        center = (key + 0.5) * self.support_bin_size
        inliers = [z for z in values if abs(z - center) <= 1.5 * self.support_bin_size]
        return median(inliers) if len(inliers) >= self.min_roi_points else None

    @staticmethod
    def connected_components(cells: Dict[Tuple[int, int], List[float]]) -> List[List[Tuple[int, int]]]:
        """Find connected components in the given cells dictionary, returning a list of components."""
        unvisited = set(cells)
        components = []

        while unvisited:
            seed = unvisited.pop()
            stack = [seed]
            component = [seed]

            while stack:
                x, y = stack.pop()

                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue

                        neighbour = (x + dx, y + dy)

                        if neighbour in unvisited:
                            unvisited.remove(neighbour)
                            stack.append(neighbour)
                            component.append(neighbour)

            components.append(component)

        return components

    @staticmethod
    def median_target(samples: List[Target]) -> Target:
        """Compute the median target from a list of Target samples."""
        first = samples[0]

        return Target(
            raw=first.raw,
            frame=first.frame,
            center=(
                median(
                    [sample.center[0] for sample in samples]
                ),
                median(
                    [sample.center[1] for sample in samples]
                ),
                median(
                    [sample.center[2] for sample in samples]
                ),
            ),
            size=(
                median([sample.size[0] for sample in samples]),
                median([sample.size[1] for sample in samples]),
                median([sample.size[2] for sample in samples]),
            ),
            yaw=first.yaw,
        )

    def write_target(self, target: Target) -> None:
        """Write the refined target to the output JSON file."""
        sx, sy, sz = target.size
        x, y, z = target.center

        output = copy.deepcopy(target.raw)

        output["frame_id"] = self.base_frame
        output["centroid"] = [x, y, z]
        output["yaw"] = target.yaw

        output["bbox"] = {
            "x_min": x - 0.5 * sx,
            "x_max": x + 0.5 * sx,
            "y_min": y - 0.5 * sy,
            "y_max": y + 0.5 * sy,
            "z_min": z - 0.5 * sz,
            "z_max": z + 0.5 * sz,
        }

        output["refinement"] = {
            "method": "pointcloud_roi_cluster",
            "samples": len(self.refined_samples),
            "base_frame": self.base_frame,
            "source_target_json": str(self.target_json_path),
        }

        self.output_json_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temporary = self.output_json_path.with_suffix(
            self.output_json_path.suffix + ".tmp"
        )

        with temporary.open(
            "w",
            encoding="utf-8",
        ) as stream:
            json.dump([output], stream, indent=2)
            stream.write("\n")

        os.replace(temporary, self.output_json_path)

    # --------------------------------------------------------------
    # Exit
    # --------------------------------------------------------------

    def finish(self, success: bool, message: str) -> None:
        """Finish the node's operation, logging the result and setting the exit code."""
        if self.finished:
            return

        self.finished = True
        self.exit_code = 0 if success else 1

        if success:
            self.get_logger().info(message)
        else:
            self.get_logger().error(message)


def main(args=None) -> int:
    rclpy.init(args=args)
    node = TargetRefiner()

    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.20)

        return node.exit_code

    except KeyboardInterrupt:
        return 130

    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()

if __name__ == "__main__":
    sys.exit(main())