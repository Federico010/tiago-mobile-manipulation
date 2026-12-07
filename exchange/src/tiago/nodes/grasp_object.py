#!/usr/bin/env python3
"""ROS orchestration for JSON-driven, collision-aware TIAGo grasping.

Reusable logic in:
- utils.grasp_math: Target, Vec3 and 3D math.
- utils.target: JSON reading, TF conversion, selection and validation.
- utils.grasp_geometry: policy, poses, candidate generation and scoring.
"""

import math
import sys
import time
import subprocess
from dataclasses import dataclass
from typing import List, Optional

import rclpy
import tf2_ros
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from control_msgs.msg import JointTrajectoryControllerState
from geometry_msgs.msg import Pose, PoseStamped
from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.msg import (
    BoundingVolume,
    CollisionObject,
    Constraints,
    MotionPlanRequest,
    RobotState,
    OrientationConstraint,
    PlanningScene,
    PositionConstraint,
)
from moveit_msgs.srv import ApplyPlanningScene, GetCartesianPath
from rclpy.action import ActionClient
from rclpy.duration import Duration as RclpyDuration
from rclpy.node import Node
from rclpy.time import Time
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import Header

from utils.grasp_math import Target, Vec3, dot, norm, scale, sub, unit
from utils.grasp_geometry import (
    ApproachGeometryConfig,
    CandidateScoreConfig,
    GeometricGraspPlanner,
    GeometryConfig,
    GraspCandidate,
    GraspPolicyConfig,
    GripperGeometryConfig,
)
from utils.target import (
    JsonTargetProvider,
    TargetConfig,
    TargetFrameConfig,
    TargetPurposeConfig,
    TargetSelectionConfig,
    TargetSourceConfig,
    TargetValidationConfig,
    normalise_purpose,
)


@dataclass(frozen=True)
class FingerState:
    left: float
    right: float


def ros_duration(seconds: float) -> Duration:
    sec = int(seconds)
    nanosec = round((seconds - sec) * 1e9)

    return Duration(
        sec=sec + nanosec // 1_000_000_000,
        nanosec=nanosec % 1_000_000_000,
    )


class TiagoGrasper(Node):
    """Connect target acquisition, geometry, MoveIt, scene and gripper."""

    def __init__(self) -> None:
        super().__init__(
            "grasp_object",
            automatically_declare_parameters_from_overrides=True,
        )

        def p(name: str) -> object:
            value = self.get_parameter(name).value

            if value is None:
                raise ValueError(f"Missing YAML parameter: {name}")

            return value

        def axis(name: str) -> Vec3:
            values = p(name)

            if not isinstance(values, (list, tuple)) or len(values) != 3:
                raise ValueError(
                    f"{name} must be a YAML list [x, y, z]"
                )

            return (
                float(values[0]),
                float(values[1]),
                float(values[2]),
            )

        # ---------- Execution and ROS interfaces ----------

        self.execute = bool(p("execute"))
        self.pregrasp_only = bool(p("pregrasp_only"))
        self.preflight_only = bool(p("preflight_only"))
        self.tf_cache_time = float(p("tf_buffer_cache_time_sec"))

        self.group = str(p("planning_group"))
        self.eef = str(p("end_effector_link"))
        self.move_action = str(p("move_action"))
        self.cartesian_service = str(p("cartesian_service"))
        self.execute_trajectory_action = str(
            p("execute_trajectory_action")
        )

        self.plan_time = float(p("planning_time_sec"))
        self.planning_attempts = int(p("planning_attempts"))
        self.velocity = float(p("velocity_scaling"))
        self.acceleration = float(p("acceleration_scaling"))
        self.position_tolerance = float(p("position_tolerance_m"))
        self.orientation_tolerance = float(
            p("orientation_tolerance_rad")
        )
        self.cartesian_step = float(p("cartesian_max_step_m"))
        self.cartesian_fraction = float(p("cartesian_min_fraction"))
        self.jump_threshold = float(p("cartesian_jump_threshold"))
        self.action_timeout = float(p("action_server_timeout_sec"))
        self.cartesian_timeout = float(
            p("cartesian_service_timeout_sec")
        )

        # ---------- Gripper state, command and calibration ----------

        self.gripper_max = float(p("gripper_max_finger_position_m"))
        self.gripper_min = float(p("gripper_min_finger_position_m"))
        self.gripper_clearance = float(p("gripper_open_clearance_m"))
        self.open_gripper_at_max_before_approach = bool(
            p("open_gripper_at_max_before_approach")
        )
        self.gripper_close = float(p("gripper_close_position_m"))
        self.gripper_duration = float(
            p("gripper_motion_duration_sec")
        )
        self.gripper_action = str(p("gripper_action"))
        self.dynamic_joint_states_topic = str(
            p("dynamic_joint_states_topic")
        )
        self.gripper_state_topic = str(
            p("gripper_state_topic")
        )

        self.left_finger_joint = str(p("left_finger_joint"))
        self.right_finger_joint = str(p("right_finger_joint"))

        self.finger_samples = int(p("finger_samples"))
        self.min_finger_samples = int(p("min_finger_samples"))
        self.finger_poll_period = float(
            p("finger_state_poll_period_sec")
        )
        self.sensor_timeout = float(p("sensor_timeout_sec"))
        self.finger_margin = float(p("finger_position_margin_m"))
        self.joint_state_qos = int(
            p("dynamic_joint_state_qos_depth")
        )

        self.auto_calibrate = bool(
            p("auto_calibrate_gripper_axes")
        )
        self.calibration_required = bool(
            p("calibration_required_for_execution")
        )

        self.gripper_link = str(p("gripper_link_frame"))
        self.left_finger_frame = str(p("left_finger_frame"))
        self.right_finger_frame = str(p("right_finger_frame"))

        self.min_finger_separation = float(
            p("calibration_min_finger_separation_m")
        )
        self.min_closing_axis_norm = float(
            p("calibration_min_closing_axis_norm")
        )
        self.closing_reference = axis("closing_axis_reference")
        self.calibration_tf_timeout = float(
            p("calibration_tf_lookup_timeout_sec")
        )
        self.calibration_settle_time = float(
            p("calibration_settle_after_open_sec")
        )

        # ---------- Planning scene ----------

        self.scene_topic = str(p("planning_scene_topic"))
        self.apply_scene_service = str(
            p("apply_planning_scene_service")
        )
        self.scene_qos = int(p("planning_scene_qos_depth"))
        self.scene_apply_timeout = float(
            p("apply_planning_scene_timeout_sec")
        )
        self.scene_sync = float(p("planning_scene_sync_sec"))

        self.use_table = bool(p("add_support_surface"))
        self.table_id = str(p("support_surface_id"))
        self.table_half = float(p("support_surface_half_extent_m"))
        self.table_thickness = float(
            p("support_surface_thickness_m")
        )
        self.table_gap = float(p("support_surface_gap_m"))

        self.target_collision_id = str(p("target_collision_id"))
        self.target_padding = float(
            p("target_collision_padding_m")
        )
        self.remove_target_before_approach = bool(
            p("remove_target_collision_before_approach")
        )

        self._validate_configuration()

        self.tf_buffer = tf2_ros.Buffer(
            cache_time=RclpyDuration(seconds=self.tf_cache_time)
        )
        self.tf_listener = tf2_ros.TransformListener(
            self.tf_buffer,
            self,
        )

        # ---------- Geometry module configuration ----------

        self.geometry = GeometricGraspPlanner(
            GeometryConfig(
                approach=ApproachGeometryConfig(
                    side_pregrasp_distance_m=float(
                        p("side_pregrasp_distance_m")
                    ),
                    guard_backoff_m=float(p("guard_backoff_m")),
                    top_pregrasp_distance_m=float(
                        p("top_pregrasp_distance_m")
                    ),
                    top_grasp_offset_m=float(
                        p("top_grasp_offset_m")
                    ),
                    side_grasp_height_ratio=float(
                        p("side_grasp_height_ratio")
                    ),
                    grasp_offset_along_approach_m=float(
                        p("grasp_offset_along_approach_m")
                    ),
                    lift_distance_m=float(p("lift_distance_m")),
                ),
                policy=GraspPolicyConfig(
                    tall_object_ratio=float(p("tall_object_ratio")),
                    thin_object_ratio=float(p("thin_object_ratio")),
                    asymmetric_box_ratio_threshold=float(
                        p("asymmetric_box_ratio_threshold")
                    ),
                ),
                score=CandidateScoreConfig(
                    thin_side_base=float(
                        p("score_thin_side_base")
                    ),
                    thin_top_base=float(
                        p("score_thin_top_base")
                    ),
                    upright_side_base=float(
                        p("score_upright_side_base")
                    ),
                    upright_top_base=float(
                        p("score_upright_top_base")
                    ),
                    generic_side_base=float(
                        p("score_generic_side_base")
                    ),
                    generic_top_base=float(
                        p("score_generic_top_base")
                    ),
                    side_direction_score_step=float(
                        p("score_side_direction_step")
                    ),
                    top_direction_score_step=float(
                        p("score_top_direction_step")
                    ),
                    robot_side_score_weight=float(
                        p("robot_side_score_weight")
                    ),
                    thin_short_side_bonus=float(
                        p("score_thin_short_side_bonus")
                    ),
                    thin_other_side_penalty=float(
                        p("score_thin_other_side_penalty")
                    ),
                ),
                gripper=GripperGeometryConfig(
                    max_finger_position_m=self.gripper_max,
                    min_finger_position_m=self.gripper_min,
                    opening_clearance_m=self.gripper_clearance,
                    default_approach_axis=axis(
                        "gripper_default_approach_axis"
                    ),
                    default_closing_axis=axis(
                        "gripper_default_closing_axis"
                    ),
                ),
            )
        )

        # ---------- Target module configuration ----------

        target_index = int(p("target_index"))

        if target_index < 0:
            raise ValueError("target_index must be >= 0")

        target_purpose = normalise_purpose(
            p("default_target_purpose")
        )

        if not target_purpose:
            raise ValueError(
                "default_target_purpose must not be empty"
            )

        self.targets = JsonTargetProvider(
            TargetConfig(
                source=TargetSourceConfig(
                    json_path=str(p("target_json_path")),
                    timeout_sec=float(p("target_json_timeout_sec")),
                    poll_period_sec=float(
                        p("target_json_poll_period_sec")
                    ),
                    input_frame=str(p("lost_input_frame")).strip(),
                    center_source=str(p("lost_center_source")).strip().lower(),
                    default_yaw_rad=float(p("lost_default_yaw_rad")),
                ),
                frame=TargetFrameConfig(
                    output_frame=str(
                        p("target_output_frame")
                    ).strip(),
                    lookup_timeout_sec=float(
                        p("target_tf_lookup_timeout_sec")
                    ),
                ),
                selection=TargetSelectionConfig(
                    label=str(p("target_label")).strip().lower(),
                    object_id=str(p("target_id")).strip(),
                    index=target_index,
                ),
                purpose=TargetPurposeConfig(
                    override=normalise_purpose(
                        p("target_purpose_override")
                    ),
                    default=target_purpose,
                ),
                validation=TargetValidationConfig(
                    min_dimension_m=float(
                        p("target_min_dimension_m")
                    ),
                    max_dimension_m=float(
                        p("target_max_dimension_m")
                    ),
                    min_forward_m=float(
                        p("workspace_min_forward_m")
                    ),
                    max_forward_m=float(
                        p("workspace_max_forward_m")
                    ),
                    max_lateral_m=float(
                        p("workspace_max_lateral_m")
                    ),
                    min_z_m=float(p("workspace_min_z_m")),
                    max_z_m=float(p("workspace_max_z_m")),
                ),
            ),
            self.tf_buffer,
        )

        self.move_client = ActionClient(
            self,
            MoveGroup,
            self.move_action,
        )
        self.cartesian_client = self.create_client(
            GetCartesianPath,
            self.cartesian_service,
        )
        self.execute_client = ActionClient(
            self,
            ExecuteTrajectory,
            self.execute_trajectory_action,
        )
        self.gripper_client = ActionClient(
            self,
            FollowJointTrajectory,
            self.gripper_action,
        )

        self.scene_pub = self.create_publisher(
            PlanningScene,
            self.scene_topic,
            self.scene_qos,
        )
        self.apply_scene_client = self.create_client(
            ApplyPlanningScene,
            self.apply_scene_service,
        )
        self.create_subscription(
            JointTrajectoryControllerState,
            self.gripper_state_topic,
            self._controller_state,
            self.joint_state_qos,
        )

        self.fingers: Optional[FingerState] = None
        self.finger_sequence = 0
        self.target_in_scene = False

        self.get_logger().info(
            f"Provider target: JSON | path={self.targets.path}"
        )

    def _validate_configuration(self) -> None:
        if self.planning_attempts < 1:
            raise ValueError(
                "planning_attempts must be >= 1"
            )

        if self.action_timeout <= 0.0:
            raise ValueError(
                "action_server_timeout_sec must be > 0"
            )

        if self.gripper_duration <= 0.0:
            raise ValueError(
                "gripper_motion_duration_sec must be > 0"
            )

        if self.finger_poll_period <= 0.0:
            raise ValueError(
                "finger_state_poll_period_sec must be > 0"
            )

        if self.min_closing_axis_norm <= 0.0:
            raise ValueError(
                "calibration_min_closing_axis_norm must be > 0"
            )

        if self.min_finger_samples < 1:
            raise ValueError(
                "min_finger_samples must be >= 1"
            )

        if self.finger_samples < self.min_finger_samples:
            raise ValueError(
                "finger_samples must be >= min_finger_samples"
            )

        if self.joint_state_qos < 1 or self.scene_qos < 1:
            raise ValueError(
                "QoS depths must be >= 1"
            )

    # ---------- Target and gripper calibration ----------

    def get_target(self) -> Target:
        return self.targets.get(
            spin_once=lambda timeout: rclpy.spin_once(
                self,
                timeout_sec=timeout,
            ),
            is_running=rclpy.ok,
        )

    def _translation(self, child_frame: str) -> Vec3:
        transform = self.tf_buffer.lookup_transform(
            self.eef,
            child_frame,
            Time(),
            timeout=RclpyDuration(
                seconds=self.calibration_tf_timeout
            ),
        )

        point = transform.transform.translation
        return point.x, point.y, point.z

    def calibrate_gripper(self) -> bool:
        try:
            body = self._translation(self.gripper_link)
            left = self._translation(self.left_finger_frame)
            right = self._translation(self.right_finger_frame)

        except Exception as exc:
            self.get_logger().warning(
                f"TF calibration unavailable: {exc}"
            )
            return False

        approach = unit(scale(body, -1.0))
        separation = sub(right, left)

        if norm(separation) < self.min_finger_separation:
            self.get_logger().warning(
                "Fingers are too close for TF calibration."
            )
            return False

        closing = sub(
            separation,
            scale(approach, dot(separation, approach)),
        )

        if norm(closing) < self.min_closing_axis_norm:
            self.get_logger().warning(
                "Degenerate closing axis."
            )
            return False

        closing = unit(closing)

        if dot(closing, self.closing_reference) < 0.0:
            closing = scale(closing, -1.0)

        self.geometry.set_gripper_axes(approach, closing)

        self.get_logger().info(
            "Calibration OK | "
            f"approach_eef={tuple(round(x, 3) for x in approach)} "
            f"closing_eef={tuple(round(x, 3) for x in closing)}"
        )
        return True

    # ---------- Planning scene ----------

    def apply_scene(self, objects: List[CollisionObject]) -> bool:
        scene = PlanningScene(is_diff=True)
        scene.robot_state.is_diff = True
        scene.world.collision_objects = objects

        self.scene_pub.publish(scene)

        confirmed = False

        if self.apply_scene_client.wait_for_service(
            timeout_sec=self.scene_apply_timeout
        ):
            future = self.apply_scene_client.call_async(
                ApplyPlanningScene.Request(scene=scene)
            )
            rclpy.spin_until_future_complete(self, future)

            response = future.result()
            confirmed = bool(response and response.success)

        time.sleep(self.scene_sync)
        return confirmed

    @staticmethod
    def remove_object(object_id: str) -> CollisionObject:
        return CollisionObject(
            id=object_id,
            operation=CollisionObject.REMOVE,
        )

    def add_table(self, target: Target) -> None:
        if not self.use_table:
            return

        shape = SolidPrimitive(type=SolidPrimitive.BOX)
        shape.dimensions = [
            2.0 * self.table_half,
            2.0 * self.table_half,
            self.table_thickness,
        ]

        pose = Pose()
        pose.position.x, pose.position.y = target.center[:2]
        pose.position.z = (
            target.z_min
            - self.table_gap
            - self.table_thickness / 2.0
        )
        pose.orientation.z = math.sin(target.yaw / 2.0)
        pose.orientation.w = math.cos(target.yaw / 2.0)

        self.apply_scene(
            [
                CollisionObject(
                    id=self.table_id,
                    header=Header(frame_id=target.frame),
                    operation=CollisionObject.ADD,
                    primitives=[shape],
                    primitive_poses=[pose],
                )
            ]
        )

    def remove_table(self) -> None:
        if self.use_table:
            self.apply_scene(
                [self.remove_object(self.table_id)]
            )

    def target_collision(self, target: Target) -> CollisionObject:
        shape = SolidPrimitive()

        if self.geometry.requires_box_collision(target):
            shape.type = SolidPrimitive.BOX
            shape.dimensions = [
                size + 2.0 * self.target_padding
                for size in target.size
            ]

        else:
            shape.type = SolidPrimitive.CYLINDER
            shape.dimensions = [
                target.size[2] + 2.0 * self.target_padding,
                max(target.size[:2]) / 2.0 + self.target_padding,
            ]

        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = target.center
        pose.orientation.z = math.sin(target.yaw / 2.0)
        pose.orientation.w = math.cos(target.yaw / 2.0)

        return CollisionObject(
            id=self.target_collision_id,
            header=Header(frame_id=target.frame),
            operation=CollisionObject.ADD,
            primitives=[shape],
            primitive_poses=[pose],
        )

    def add_target(self, target: Target) -> None:
        self.target_in_scene = True

        if self.apply_scene([self.target_collision(target)]):
            self.get_logger().info(
                "Planning scene: target confirmed as a collision object."
            )

        else:
            self.get_logger().warning(
                "Planning scene: target not confirmed; "
                "the guard pose remains the physical safety margin."
            )

    def remove_target(self) -> None:
        if self.target_in_scene:
            self.apply_scene(
                [self.remove_object(self.target_collision_id)]
            )
            self.target_in_scene = False

    # ---------- MoveIt and gripper ----------

    def action_result(
        self,
        client: ActionClient,
        goal: object,
        stage: str,
    ) -> object | None:
        if not client.wait_for_server(
            timeout_sec=self.action_timeout
        ):
            self.get_logger().warning(
                f"{stage}: action server unavailable"
            )
            return None

        future = client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, future)

        handle = future.result()

        if handle is None or not handle.accepted:
            self.get_logger().warning(
                f"{stage}: goal rejected"
            )
            return None

        future = handle.get_result_async()
        rclpy.spin_until_future_complete(self, future)

        wrapped = future.result()

        if wrapped is None:
            self.get_logger().warning(f"{stage}: missing action result")
            return None

        result = wrapped.result
        error_code = getattr(
            getattr(result, "error_code", None),
            "val",
            None,
        )

        if wrapped.status != GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().warning(
                f"{stage}: action failed | "
                f"status={wrapped.status} | "
                f"moveit_error={error_code}"
            )
            return None

        return result

    def constraints(self, pose: PoseStamped) -> Constraints:
        sphere = SolidPrimitive(type=SolidPrimitive.SPHERE)
        sphere.dimensions = [self.position_tolerance]

        region = Pose()
        region.position = pose.pose.position
        region.orientation.w = 1.0

        return Constraints(
            name="safe_grasp_goal",
            position_constraints=[
                PositionConstraint(
                    header=pose.header,
                    link_name=self.eef,
                    constraint_region=BoundingVolume(
                        primitives=[sphere],
                        primitive_poses=[region],
                    ),
                    weight=1.0,
                )
            ],
            orientation_constraints=[
                OrientationConstraint(
                    header=pose.header,
                    link_name=self.eef,
                    orientation=pose.pose.orientation,
                    absolute_x_axis_tolerance=(
                        self.orientation_tolerance
                    ),
                    absolute_y_axis_tolerance=(
                        self.orientation_tolerance
                    ),
                    absolute_z_axis_tolerance=(
                        self.orientation_tolerance
                    ),
                    weight=1.0,
                )
            ],
        )


    def _trajectory_end_state(
        self,
        trajectory: object,
        stage: str,
    ) -> Optional[RobotState]:
        """Convert the final point of a trajectory into RobotState."""
        joint_trajectory = getattr(
            trajectory,
            "joint_trajectory",
            None,
        )
        points = (
            joint_trajectory.points
            if joint_trajectory is not None
            else []
        )

        if (
            joint_trajectory is None
            or not joint_trajectory.joint_names
            or not points
        ):
            self.get_logger().warning(
                f"{stage}: planner returned an empty trajectory."
            )
            return None

        final = points[-1]

        if len(final.positions) != len(joint_trajectory.joint_names):
            self.get_logger().warning(
                f"{stage}: invalid final joint state."
            )
            return None

        state = RobotState()
        state.is_diff = True
        state.joint_state.name = list(joint_trajectory.joint_names)
        state.joint_state.position = list(final.positions)
        return state

    @staticmethod
    def _trajectory_joint_travel(trajectory: object) -> float:
        """Total absolute arm+torso motion along one trajectory."""
        joint_trajectory = getattr(
            trajectory,
            "joint_trajectory",
            None,
        )
        points = (
            joint_trajectory.points
            if joint_trajectory is not None
            else []
        )

        if len(points) < 2:
            return 0.0

        travel = 0.0
        previous = points[0].positions

        for point in points[1:]:
            current = point.positions

            if len(current) == len(previous):
                travel += sum(
                    abs(value - before)
                    for value, before in zip(current, previous)
                )

            previous = current

        return travel

    def _plan_pose_only(
        self,
        pose: PoseStamped,
        stage: str,
    ) -> tuple[object | None, Optional[RobotState]]:
        """Collision-aware free-space plan, without execution."""
        goal = MoveGroup.Goal()
        goal.request = MotionPlanRequest(
            group_name=self.group,
            num_planning_attempts=self.planning_attempts,
            allowed_planning_time=self.plan_time,
            max_velocity_scaling_factor=self.velocity,
            max_acceleration_scaling_factor=self.acceleration,
            goal_constraints=[self.constraints(pose)],
        )

        goal.request.start_state = RobotState()
        goal.request.start_state.is_diff = True

        goal.planning_options.plan_only = True

        result = self.action_result(
            self.move_client,
            goal,
            stage,
        )

        if result is None or result.error_code.val != 1:
            return None, None

        state = self._trajectory_end_state(
            result.planned_trajectory,
            stage,
        )

        if state is None:
            return None, None

        return result.planned_trajectory, state

    def _cartesian_plan_only(
        self,
        pose: PoseStamped,
        start_state: RobotState,
        stage: str,
    ) -> tuple[object | None, Optional[RobotState]]:
        """Validate one Cartesian segment from a simulated state."""
        if not self.cartesian_client.wait_for_service(
            timeout_sec=self.cartesian_timeout
        ):
            self.get_logger().warning(
                f"{stage}: /compute_cartesian_path unavailable"
            )
            return None, None

        request = GetCartesianPath.Request()
        request.header = pose.header
        request.start_state = start_state
        request.group_name = self.group
        request.link_name = self.eef
        request.waypoints = [pose.pose]
        request.max_step = self.cartesian_step
        request.jump_threshold = self.jump_threshold
        request.avoid_collisions = True

        if hasattr(request, "max_velocity_scaling_factor"):
            request.max_velocity_scaling_factor = self.velocity
            request.max_acceleration_scaling_factor = (
                self.acceleration
            )

        future = self.cartesian_client.call_async(request)
        rclpy.spin_until_future_complete(self, future)

        response = future.result()

        if response is None or response.error_code.val != 1:
            return None, None

        if response.fraction < self.cartesian_fraction:
            self.get_logger().info(
                f"{stage}: rejected "
                f"(Cartesian fraction={response.fraction:.3f})"
            )
            return None, None

        state = self._trajectory_end_state(
            response.solution,
            stage,
        )

        if state is None:
            return None, None

        return response.solution, state

    def preflight_candidate(
        self,
        candidate: GraspCandidate,
        target: Target,
    ) -> Optional[float]:
        """
        Accept only complete grasp sequences:
        guard -> pregrasp -> grasp -> micro-lift.
        """
        name = candidate.name

        if not (
            self.gripper_min <= candidate.opening <= self.gripper_max
        ):
            self.get_logger().info(
                "PICKABILITY REJECTED | "
                f"candidate={name} | "
                "reason=required gripper opening outside limits"
            )
            return None

        guard, guard_state = self._plan_pose_only(
            candidate.guard_pose,
            f"PRECHECK guard plan | {name}",
        )

        if guard is None or guard_state is None:
            self.get_logger().info(
                "PICKABILITY REJECTED | "
                f"candidate={name} | reason=guard unreachable"
            )
            return None

        target_removed = False

        try:
            if self.remove_target_before_approach:
                self.remove_target()
                target_removed = True

            pregrasp, pregrasp_state = self._cartesian_plan_only(
                candidate.pregrasp_pose,
                guard_state,
                f"PRECHECK guard->pregrasp | {name}",
            )

            if pregrasp is None or pregrasp_state is None:
                self.get_logger().info(
                    "PICKABILITY REJECTED | "
                    f"candidate={name} | "
                    "reason=guard->pregrasp not Cartesian-feasible"
                )
                return None

            grasp, grasp_state = self._cartesian_plan_only(
                candidate.grasp_pose,
                pregrasp_state,
                f"PRECHECK pregrasp->grasp | {name}",
            )

            if grasp is None or grasp_state is None:
                self.get_logger().info(
                    "PICKABILITY REJECTED | "
                    f"candidate={name} | "
                    "reason=final approach not Cartesian-feasible"
                )
                return None

            lift, lift_state = self._cartesian_plan_only(
                candidate.lift_pose,
                grasp_state,
                f"PRECHECK grasp->lift | {name}",
            )

            if lift is None or lift_state is None:
                self.get_logger().info(
                    "PICKABILITY REJECTED | "
                    f"candidate={name} | "
                    "reason=micro-lift not Cartesian-feasible"
                )
                return None

            total_travel = sum(
                self._trajectory_joint_travel(trajectory)
                for trajectory in (
                    guard,
                    pregrasp,
                    grasp,
                    lift,
                )
            )

            self.get_logger().info(
                "PICKABILITY OK | "
                f"candidate={name} | "
                f"total_joint_travel={total_travel:.4f} rad | "
                f"geometry_score={candidate.score:.3f}"
            )

            return total_travel

        finally:
            if target_removed and not self.target_in_scene:
                self.add_target(target)

    def rank_candidates(
        self,
        candidates: List[GraspCandidate],
        target: Target,
    ) -> List[GraspCandidate]:
        """
        Choose only among fully pickable candidates.

        Main criterion: minimum total arm+torso joint travel over
        guard + approach + grasp + lift.
        """
        ranked = []

        for candidate in candidates:
            total_travel = self.preflight_candidate(
                candidate,
                target,
            )

            if total_travel is not None:
                ranked.append(
                    (
                        total_travel,
                        -candidate.score,
                        candidate.name,
                        candidate,
                    )
                )

        ranked.sort(key=lambda item: item[:3])

        if ranked:
            chosen = ranked[0]
            self.get_logger().info(
                "SELECTED CANDIDATE | "
                f"candidate={chosen[3].name} | "
                f"total_joint_travel={chosen[0]:.4f} rad | "
                "reason=minimum travel among fully pickable candidates"
            )
        else:
            self.get_logger().error(
                "NO PICKABLE CANDIDATE | "
                "all candidates failed complete preflight"
            )

        return [item[3] for item in ranked]

    def move_to(
        self,
        pose: PoseStamped,
        stage: str,
    ) -> bool:
        goal = MoveGroup.Goal()

        goal.request = MotionPlanRequest(
            group_name=self.group,
            num_planning_attempts=self.planning_attempts,
            allowed_planning_time=self.plan_time,
            max_velocity_scaling_factor=self.velocity,
            max_acceleration_scaling_factor=self.acceleration,
            goal_constraints=[self.constraints(pose)],
        )
        goal.request.start_state = RobotState()
        goal.request.start_state.is_diff = True

        goal.planning_options.plan_only = False

        self.get_logger().info(
            f"{stage}: ({pose.pose.position.x:.3f}, "
            f"{pose.pose.position.y:.3f}, "
            f"{pose.pose.position.z:.3f})"
        )

        result = self.action_result(
            self.move_client,
            goal,
            stage,
        )
        ok = bool(result and result.error_code.val == 1)

        if not ok:
            self.get_logger().warning(
                f"{stage}: planning/execution failed"
            )

        return ok

    def cartesian_to(
        self,
        pose: PoseStamped,
        stage: str,
    ) -> bool:
        if not self.cartesian_client.wait_for_service(
            timeout_sec=self.cartesian_timeout
        ):
            self.get_logger().warning(
                f"{stage}: /compute_cartesian_path unavailable"
            )
            return False

        request = GetCartesianPath.Request()
        request.header = pose.header
        request.start_state = RobotState()
        request.start_state.is_diff = True
        request.group_name = self.group
        request.link_name = self.eef
        request.waypoints = [pose.pose]
        request.max_step = self.cartesian_step
        request.jump_threshold = self.jump_threshold
        request.avoid_collisions = True

        if hasattr(request, "max_velocity_scaling_factor"):
            request.max_velocity_scaling_factor = self.velocity
            request.max_acceleration_scaling_factor = (
                self.acceleration
            )

        self.get_logger().info(
            f"{stage}: computing Cartesian path"
        )

        future = self.cartesian_client.call_async(request)
        rclpy.spin_until_future_complete(self, future)

        response = future.result()

        if response is None or response.error_code.val != 1:
            self.get_logger().warning(
                f"{stage}: Cartesian path failed"
            )
            return False

        if response.fraction < self.cartesian_fraction:
            self.get_logger().warning(
                f"{stage}: partial Cartesian path "
                f"({response.fraction:.3f})"
            )
            return False

        result = self.action_result(
            self.execute_client,
            ExecuteTrajectory.Goal(
                trajectory=response.solution
            ),
            stage,
        )

        return bool(result and result.error_code.val == 1)

    def _controller_state(
        self,
        msg: JointTrajectoryControllerState,
    ) -> None:
        values = dict(zip(
            msg.joint_names,
            msg.actual.positions,
        ))

        left = values.get(self.left_finger_joint)
        right = values.get(self.right_finger_joint)

        if left is not None and right is not None:
            self.fingers = FingerState(
                float(left),
                float(right),
            )
            self.finger_sequence += 1

    def command_gripper(
        self,
        position: float,
        stage: str,
    ) -> bool:
        """
        Use the same symmetric ROS CLI trajectory command that was
        manually verified in Gazebo.
        """

        position = float(position)

        payload = (
            "{trajectory: {joint_names: "
            "['%s', '%s'], "
            "points: [{positions: [%.6f, %.6f], "
            "time_from_start: {sec: 1, nanosec: 0}}]}}"
            % (
                self.left_finger_joint,
                self.right_finger_joint,
                position,
                position,
            )
        )

        command = [
            "ros2",
            "action",
            "send_goal",
            self.gripper_action,
            "control_msgs/action/FollowJointTrajectory",
            payload,
        ]

        self.get_logger().info(
            f"{stage}: direct symmetric controller command "
            f"gripper={position:.4f} m"
        )

        try:
            result = subprocess.run(
                command,
                text=True,
                capture_output=True,
                timeout=15.0,
                check=False,
            )
        except subprocess.TimeoutExpired:
            self.get_logger().error(
                f"{stage}: gripper command timed out."
            )
            return False

        if result.returncode != 0:
            details = (
                result.stdout.strip()
                or result.stderr.strip()
                or "no command output"
            )
            self.get_logger().error(
                f"{stage}: gripper command failed: {details}"
            )
            return False

        self.get_logger().info(
            f"{stage}: direct symmetric controller command completed."
        )

        return True

    def close_gripper_to_contact(
        self,
        candidate: GraspCandidate,
    ) -> bool:
        """
        Close both fingers symmetrically until simulated contact.

        The candidate width defines the geometric opening and grasp direction.
        The final command uses the configured closed position because this
        simulator does not expose a calibrated jaw-gap-to-joint mapping.
        """
        close_position = max(
            0.0,
            min(self.gripper_max, self.gripper_close),
        )

        self.get_logger().info(
            "Gripper contact clamp | "
            f"expected_width={candidate.closing_width:.4f} m | "
            f"left=right={close_position:.4f} m"
        )

        if not self.command_gripper(
            close_position,
            "Close gripper to contact",
        ):
            return False

        return self.finger_contact()

    def finger_contact(self) -> bool:
        """
        Temporary Gazebo policy.

        The simulated gripper closes through the direct controller command,
        while state feedback remains unreliable. The subsequent micro-lift
        is the visual grasp test.
        """

        time.sleep(0.8)

        self.get_logger().warning(
            "SIMULATION MODE: close command completed; "
            "continuing to micro-lift."
        )

        return True

    # ---------- Grasp workflow and recovery ----------

    def recover(
        self,
        candidate: GraspCandidate,
        target: Target,
        reason: str,
        from_grasp: bool = True,
    ) -> None:
        self.get_logger().warning(f"Recovery: {reason}")

        try:
            recovery_opening = (
                self.gripper_max
                if self.open_gripper_at_max_before_approach
                else candidate.opening
            )
            self.command_gripper(
                recovery_opening,
                "Recovery: open gripper to maximum"
                if self.open_gripper_at_max_before_approach
                else "Recovery: reopen gripper",
            )

            if from_grasp:
                self.cartesian_to(
                    candidate.pregrasp_pose,
                    "Recovery: return to pre-grasp",
                )

            self.cartesian_to(
                candidate.guard_pose,
                "Recovery retreat guard",
            )

        except Exception as exc:
            self.get_logger().warning(
                f"Incomplete recovery: {exc}"
            )

        if not self.target_in_scene:
            self.add_target(target)

    def try_candidate(
        self,
        candidate: GraspCandidate,
        target: Target,
    ) -> bool:
        opening = candidate.opening
        opening_stage = "Open gripper to candidate clearance"

        if not self.command_gripper(
            opening,
            opening_stage,
        ):
            return False

        if not self.move_to(
            candidate.guard_pose,
            "MoveIt to safe guard pose",
        ):
            return False

        if self.remove_target_before_approach:
            self.get_logger().info(
                "Removing collision object before "
                "the Cartesian approach."
            )
            self.remove_target()

        if not self.cartesian_to(
            candidate.pregrasp_pose,
            "Cartesian approach guard -> pre-grasp",
        ):
            self.recover(
                candidate,
                target,
                "pre-grasp failed",
                from_grasp=False,
            )
            return False

        if self.pregrasp_only:
            return True

        if not self.cartesian_to(
            candidate.grasp_pose,
            "Final Cartesian approach",
        ):
            self.recover(
                candidate,
                target,
                "final approach failed",
            )
            return False

        if not self.close_gripper_to_contact(candidate):
            self.recover(
                candidate,
                target,
                "gripper close failed",
            )
            return False

        # The geometry layer builds lift_pose from lift_distance_m.
        if not self.cartesian_to(
            candidate.lift_pose,
            "Cartesian lift",
        ):
            self.recover(
                candidate,
                target,
                "lift failed",
            )
            return False

        return True

    def log_candidates(
        self,
        target: Target,
        candidates: List[GraspCandidate],
    ) -> None:
        self.get_logger().info(
            f"Target {target.source} | "
            f"id={target.object_id}, "
            f"label={target.label}, "
            f"purpose={target.purpose}, "
            f"frame={target.frame}, "
            f"center={target.center}, "
            f"size={target.size}, "
            f"yaw={target.yaw:.3f}, "
            f"policy={self.geometry.policy(target)}"
        )

        for candidate in candidates:
            guard = candidate.guard_pose.pose.position
            pre = candidate.pregrasp_pose.pose.position
            grasp = candidate.grasp_pose.pose.position
            q = candidate.grasp_pose.pose.orientation

            self.get_logger().info(
                f"candidate={candidate.name} "
                f"score={candidate.score:.3f} "
                f"open={candidate.opening:.3f}m "
                f"width={candidate.closing_width:.3f}m | "
                f"guard=({guard.x:.3f}, {guard.y:.3f}, {guard.z:.3f}) "
                f"pre=({pre.x:.3f}, {pre.y:.3f}, {pre.z:.3f}) "
                f"grasp=({grasp.x:.3f}, {grasp.y:.3f}, {grasp.z:.3f})"
            )

            self.get_logger().info(
                "GRASP_POSE | "
                f"candidate={candidate.name} | "
                f"kind={candidate.kind} | "
                f"q=({q.x:+.6f}, {q.y:+.6f}, "
                f"{q.z:+.6f}, {q.w:+.6f})"
            )

    def run(self) -> None:
        if self.execute and not self.preflight_only and self.auto_calibrate:
            if not self.command_gripper(
                self.gripper_max,
                "Open gripper for TF calibration",
            ):
                raise RuntimeError(
                    "Failed to open gripper for TF calibration"
                )

            time.sleep(self.calibration_settle_time)

            if (
                not self.calibrate_gripper()
                and self.calibration_required
            ):
                raise RuntimeError(
                    "Gripper-axis calibration failed: "
                    "no motion executed"
                )

        target = self.get_target()

        candidates = self.geometry.candidates(
            target,
            self.get_logger().info,
        )

        if not candidates:
            raise RuntimeError(
                "No candidate is compatible with the gripper"
            )

        self.log_candidates(target, candidates)

        if not self.execute:
            self.get_logger().info(
                "DRY RUN: candidates computed; "
                "no motion executed."
            )
            return

        self.add_table(target)
        self.add_target(target)

        try:
            ranked_candidates = self.rank_candidates(candidates, target)

            if not ranked_candidates:
                raise RuntimeError(
                    "GRASP FAILED: no fully pickable candidate"
                )

            if self.preflight_only:
                self.get_logger().info(
                    "PREFLIGHT ONLY: full candidate validation "
                    "finished; grasp_object executed no motion."
                )
                return

            for candidate in ranked_candidates:
                if not self.target_in_scene:
                    self.add_target(target)

                self.get_logger().info(
                    f"Grasp attempt: {candidate.name}"
                )

                if self.try_candidate(candidate, target):
                    self.get_logger().info(
                        "PREGRASP SUCCESS"
                        if self.pregrasp_only
                        else "GRASP SUCCESS"
                    )
                    return

            raise RuntimeError("GRASP FAILED")

        finally:
            self.remove_target()
            self.remove_table()


def main() -> int:
    rclpy.init()
    node = TiagoGrasper()

    try:
        node.run()
        return 0

    except Exception as exc:
        node.get_logger().error(str(exc))
        return 1

    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    sys.exit(main())