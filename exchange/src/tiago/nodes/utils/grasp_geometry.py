#!/usr/bin/env python3
"""Geometry-only grasp candidate generation for TIAGo.

Public API:
    GeometricGraspPlanner

Internal macro-blocks:
    GraspPolicy -> selects a grasp family from dimensions only.
    GripperPoseFactory -> converts local gripper axes into world poses.
    CandidateGenerator -> creates, filters, scores and sorts candidates.
"""

import math
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

from geometry_msgs.msg import PoseStamped

from .grasp_math import (
    Target,
    Vec3,
    add,
    dot,
    orientation_from_axes,
    rotate_yaw,
    scale,
    sub,
    unit,
)


_RATIO_EPS = 1e-6
_DISTANCE_EPS = 1e-9


# ---------- Geometry configuration ----------

@dataclass(frozen=True)
class ApproachGeometryConfig:
    """Distances and contact points used to build approach poses."""

    side_pregrasp_distance_m: float
    guard_backoff_m: float
    top_pregrasp_distance_m: float
    top_grasp_offset_m: float
    side_grasp_height_ratio: float
    grasp_offset_along_approach_m: float
    lift_distance_m: float


@dataclass(frozen=True)
class GraspPolicyConfig:
    """Shape thresholds used to choose a side or top grasp family."""

    tall_object_ratio: float
    thin_object_ratio: float
    asymmetric_box_ratio_threshold: float


@dataclass(frozen=True)
class CandidateScoreConfig:
    """All candidate-ranking values."""

    thin_side_base: float
    thin_top_base: float
    upright_side_base: float
    upright_top_base: float
    generic_side_base: float
    generic_top_base: float
    side_direction_score_step: float
    top_direction_score_step: float
    robot_side_score_weight: float
    thin_short_side_bonus: float
    thin_other_side_penalty: float


@dataclass(frozen=True)
class GripperGeometryConfig:
    """Gripper limits and default local axes."""

    max_finger_position_m: float
    min_finger_position_m: float
    opening_clearance_m: float
    default_approach_axis: Vec3
    default_closing_axis: Vec3


@dataclass(frozen=True)
class GeometryConfig:
    """Complete configuration for geometric candidate generation."""

    approach: ApproachGeometryConfig
    policy: GraspPolicyConfig
    score: CandidateScoreConfig
    gripper: GripperGeometryConfig


# ---------- Grasp data ----------

@dataclass(frozen=True)
class GraspCandidate:
    """One complete grasp trajectory candidate."""

    name: str
    kind: str
    score: float
    guard_pose: PoseStamped
    pregrasp_pose: PoseStamped
    grasp_pose: PoseStamped
    lift_pose: PoseStamped
    opening: float
    closing_width: float


@dataclass(frozen=True)
class CandidateSpec:
    """One geometric way of approaching and closing around the object."""

    name: str
    kind: str
    base_score: float
    contact: Vec3
    approach: Vec3
    closing: Vec3
    width: float
    pregrasp_distance_m: float
    guard_backoff_m: Optional[float] = None


# ---------- Grasp policy ----------

class GraspPolicy:
    """Choose a grasp family from object dimensions only."""

    def __init__(
        self,
        config: GraspPolicyConfig,
        score_config: CandidateScoreConfig,
    ) -> None:
        self.config = config
        self.score_config = score_config

    def select(self, target: Target) -> str:
        # Determine the grasp policy based on the target's 
        # dimensions and configuration thresholds
        dx, dy, dz = target.size

        # Calculate the short and long sides of the target's footprint
        short_side = min(dx, dy)
        long_side = max(dx, dy)

        # Check if the target is considered tall and thin based on the configured ratios
        tall = (
            dz / max(short_side, _RATIO_EPS)
            >= self.config.tall_object_ratio
        )
        thin = (
            short_side / max(long_side, _RATIO_EPS)
            <= self.config.thin_object_ratio
        )

        if tall and thin:
            return "thin_upright_side"

        return "upright_side" if tall else "geometry"

    def base_scores(self, policy: str) -> Tuple[float, float]:
        # Return the base scores for side and top grasps based on the selected policy
        if policy == "thin_upright_side":
            return (
                self.score_config.thin_side_base,
                self.score_config.thin_top_base,
            )

        if policy == "upright_side":
            return (
                self.score_config.upright_side_base,
                self.score_config.upright_top_base,
            )

        return (
            self.score_config.generic_side_base,
            self.score_config.generic_top_base,
        )

    def requires_box_collision(self, target: Target) -> bool:
        if self.select(target) == "thin_upright_side":
            return True

        dx, dy, _ = target.size

        return (
            abs(dx - dy) / max(dx, dy, _RATIO_EPS)
            > self.config.asymmetric_box_ratio_threshold
        )


# ---------- Pose construction ----------

class GripperPoseFactory:
    """Build end-effector poses from approach and closing axes."""

    def __init__(
        self,
        default_approach: Vec3,
        default_closing: Vec3,
    ) -> None:
        self.local_approach = unit(default_approach)
        self.local_closing = unit(default_closing)

    def set_gripper_axes(
        self,
        approach: Vec3,
        closing: Vec3,
    ) -> None:
        self.local_approach = unit(approach)
        self.local_closing = unit(closing)

    def pose(
        self,
        frame: str,
        position: Vec3,
        approach: Vec3,
        closing: Vec3,
    ) -> PoseStamped:
        pose = PoseStamped()
        pose.header.frame_id = frame

        (
            pose.pose.position.x,
            pose.pose.position.y,
            pose.pose.position.z,
        ) = position

        # Compute the orientation of the gripper based on the approach and closing axes
        pose.pose.orientation = orientation_from_axes(
            self.local_approach,
            self.local_closing,
            approach,
            closing,
        )

        return pose


# ---------- Candidate generation ----------

class CandidateGenerator:
    """Create candidates, reject impossible openings, then score them."""

    def __init__(
        self,
        config: GeometryConfig,
        policy: GraspPolicy,
        poses: GripperPoseFactory,
    ) -> None:
        self.config = config
        self.policy = policy
        self.poses = poses

    def opening_for(
        self,
        width: float,
    ) -> Optional[float]:
        # Calculate the required gripper opening for a given object width, 
        # considering clearance and gripper limits
        opening = (
            width / 2.0
            + self.config.gripper.opening_clearance_m
        )

        if opening > self.config.gripper.max_finger_position_m:
            return None

        return max(
            opening,
            self.config.gripper.min_finger_position_m,
        )

    def generate(
        self,
        target: Target,
        on_reject: Optional[Callable[[str], None]] = None,
    ) -> List[GraspCandidate]:
        # Generate grasp candidates based on the target's 
        # dimensions and the selected grasp policy
        grasp_policy = self.policy.select(target)
        thin = grasp_policy == "thin_upright_side"
        short_side = min(target.size[0], target.size[1])

        candidates: List[GraspCandidate] = []

        # Iterate through the candidate specifications based on the target and grasp policy
        for spec in self._specs(target, grasp_policy):
            candidate = self._build_candidate(
                target=target,
                spec=spec,
                thin=thin,
                short_side=short_side,
                on_reject=on_reject,
            )

            if candidate is not None:
                candidates.append(candidate)

        # Sort candidates by score in descending order
        return sorted(
            candidates,
            key=lambda candidate: candidate.score,
            reverse=True,
        )

    def _specs(
        self,
        target: Target,
        grasp_policy: str,
    ) -> Tuple[CandidateSpec, ...]:
        # Generate candidate specifications based on the target and grasp policy
        if grasp_policy == "thin_upright_side":
            return self._thin_upright_specs(target)

        dx, dy, dz = target.size

        # Calculate the base scores for side and top grasps based on the selected grasp policy
        side_score, top_score = self.policy.base_scores(
            grasp_policy
        )

        # Calculate the score steps for side and top grasps based on the configuration
        side_step = self.config.score.side_direction_score_step
        top_step = self.config.score.top_direction_score_step

        object_x = rotate_yaw(
            (1.0, 0.0, 0.0),
            target.yaw,
        )
        object_y = rotate_yaw(
            (0.0, 1.0, 0.0),
            target.yaw,
        )

        # Calculate the contact points for side and top grasps 
        # based on the target's center and dimensions
        side_contact = (
            target.center[0],
            target.center[1],
            target.z_min
            + self.config.approach.side_grasp_height_ratio * dz,
        )

        top_contact = (
            target.center[0],
            target.center[1],
            target.z_max
            + self.config.approach.top_grasp_offset_m,
        )

        return (
            CandidateSpec(
                name="side_from_plus_x",
                kind="side",
                base_score=side_score,
                contact=side_contact,
                approach=scale(object_x, -1.0),
                closing=object_y,
                width=dy,
                pregrasp_distance_m=(
                    self.config.approach.side_pregrasp_distance_m
                ),
            ),
            CandidateSpec(
                name="side_from_minus_x",
                kind="side",
                base_score=side_score - side_step,
                contact=side_contact,
                approach=object_x,
                closing=object_y,
                width=dy,
                pregrasp_distance_m=(
                    self.config.approach.side_pregrasp_distance_m
                ),
            ),
            CandidateSpec(
                name="side_from_plus_y",
                kind="side",
                base_score=side_score - 2.0 * side_step,
                contact=side_contact,
                approach=scale(object_y, -1.0),
                closing=object_x,
                width=dx,
                pregrasp_distance_m=(
                    self.config.approach.side_pregrasp_distance_m
                ),
            ),
            CandidateSpec(
                name="side_from_minus_y",
                kind="side",
                base_score=side_score - 3.0 * side_step,
                contact=side_contact,
                approach=object_y,
                closing=object_x,
                width=dx,
                pregrasp_distance_m=(
                    self.config.approach.side_pregrasp_distance_m
                ),
            ),
            CandidateSpec(
                name="top_close_along_x",
                kind="top",
                base_score=top_score,
                contact=top_contact,
                approach=(0.0, 0.0, -1.0),
                closing=object_x,
                width=dx,
                pregrasp_distance_m=(
                    self.config.approach.top_pregrasp_distance_m
                ),
            ),
            CandidateSpec(
                name="top_close_along_y",
                kind="top",
                base_score=top_score - top_step,
                contact=top_contact,
                approach=(0.0, 0.0, -1.0),
                closing=object_y,
                width=dy,
                pregrasp_distance_m=(
                    self.config.approach.top_pregrasp_distance_m
                ),
            ),
        )

    def _thin_upright_specs(
        self,
        target: Target,
    ) -> Tuple[CandidateSpec, ...]:
        """Generate side grasps for a tall object with a thin footprint.

        The yaw heading is treated as the long horizontal axis. The gripper
        closes across the orthogonal thin axis. Both sides and both equivalent
        wrist rolls are considered from geometry alone.
        """

        dx, dy, dz = target.size

        # Calculate the base score for thin upright side grasps based on the grasp policy
        side_score, _ = self.policy.base_scores(
            "thin_upright_side"
        )

        heading = unit(
            rotate_yaw(
                (1.0, 0.0, 0.0),
                target.yaw,
            )
        )
        thin_axis = unit(
            rotate_yaw(
                (0.0, 1.0, 0.0),
                target.yaw,
            )
        )
        width = min(dx, dy)

        # Calculate the contact point for thin upright side grasps 
        # based on the target's center and dimensions
        contact = (
            target.center[0],
            target.center[1],
            target.z_min + max(
                self.config.approach.side_grasp_height_ratio,
                0.65,
            ) * dz,
        )

        thin_pregrasp = min(
            self.config.approach.side_pregrasp_distance_m,
            0.10,
        )
        thin_guard = min(
            self.config.approach.guard_backoff_m,
            0.06,
        )

        def guard_distance_sq(approach: Vec3) -> float:
            # Calculate the squared distance from the contact point to the guard position
            guard = sub(
                contact,
                scale(
                    approach,
                    thin_pregrasp + thin_guard,
                ),
            )
            return guard[0] * guard[0] + guard[1] * guard[1]

        # Determine the near and far approach directions 
        # based on the heading and guard distances
        near_approach = (
            heading
            if guard_distance_sq(heading)
            <= guard_distance_sq(scale(heading, -1.0))
            else scale(heading, -1.0)
        )
        far_approach = scale(near_approach, -1.0)

        preferred_score = (
            side_score
            + self.config.score.thin_short_side_bonus
            + 1.00
        )

        return (
            CandidateSpec(
                name="thin_side_near_roll_0",
                kind="side",
                base_score=preferred_score,
                contact=contact,
                approach=near_approach,
                closing=thin_axis,
                width=width,
                pregrasp_distance_m=thin_pregrasp,
                guard_backoff_m=thin_guard,
            ),
            CandidateSpec(
                name="thin_side_near_roll_180",
                kind="side",
                base_score=preferred_score - 0.02,
                contact=contact,
                approach=near_approach,
                closing=scale(thin_axis, -1.0),
                width=width,
                pregrasp_distance_m=thin_pregrasp,
                guard_backoff_m=thin_guard,
            ),
            CandidateSpec(
                name="thin_side_far_roll_0",
                kind="side",
                base_score=preferred_score - 0.25,
                contact=contact,
                approach=far_approach,
                closing=thin_axis,
                width=width,
                pregrasp_distance_m=thin_pregrasp,
                guard_backoff_m=thin_guard,
            ),
            CandidateSpec(
                name="thin_side_far_roll_180",
                kind="side",
                base_score=preferred_score - 0.27,
                contact=contact,
                approach=far_approach,
                closing=scale(thin_axis, -1.0),
                width=width,
                pregrasp_distance_m=thin_pregrasp,
                guard_backoff_m=thin_guard,
            ),
        )

    def _build_candidate(
        self,
        target: Target,
        spec: CandidateSpec,
        thin: bool,
        short_side: float,
        on_reject: Optional[Callable[[str], None]],
    ) -> GraspCandidate | None:
        opening = self.opening_for(spec.width)

        # If the required gripper opening exceeds the maximum 
        # allowed, reject this candidate
        if opening is None:
            if on_reject:
                on_reject(
                    f"Discard {spec.name}: width "
                    f"{spec.width:.3f} m exceeds gripper opening."
                )
            return None

        approach = unit(spec.approach)
        closing = unit(spec.closing)

        # Calculate the grasp, pregrasp, and guard positions based on 
        # the contact point, approach direction, and configuration distances
        grasp = sub(
            spec.contact,
            scale(
                approach,
                self.config.approach
                .grasp_offset_along_approach_m,
            ),
        )

        pregrasp = sub(
            grasp,
            scale(
                approach,
                spec.pregrasp_distance_m,
            ),
        )

        guard = sub(
            pregrasp,
            scale(
                approach,
                spec.guard_backoff_m
                if spec.guard_backoff_m is not None
                else self.config.approach.guard_backoff_m,
            ),
        )

        score = self._score(
            target=target,
            spec=spec,
            approach=approach,
            thin=thin,
            short_side=short_side,
        )

        return GraspCandidate(
            name=spec.name,
            kind=spec.kind,
            score=score,
            guard_pose=self.poses.pose(
                target.frame,
                guard,
                approach,
                closing,
            ),
            pregrasp_pose=self.poses.pose(
                target.frame,
                pregrasp,
                approach,
                closing,
            ),
            grasp_pose=self.poses.pose(
                target.frame,
                grasp,
                approach,
                closing,
            ),
            lift_pose=self.poses.pose(
                target.frame,
                add(
                    grasp,
                    (
                        0.0,
                        0.0,
                        self.config.approach.lift_distance_m,
                    ),
                ),
                approach,
                closing,
            ),
            opening=opening,
            closing_width=spec.width,
        )

    def _score(
        self,
        target: Target,
        spec: CandidateSpec,
        approach: Vec3,
        thin: bool,
        short_side: float,
    ) -> float:
        score = spec.base_score

        if (
            spec.kind == "side"
            and target.frame == "base_footprint"
        ):
            distance = math.hypot(
                target.center[0],
                target.center[1],
            )

            # If the target is not at the robot's origin, 
            # calculate a score based on the direction to the robot
            if distance > _DISTANCE_EPS:
                to_robot = (
                    -target.center[0] / distance,
                    -target.center[1] / distance,
                    0.0,
                )

                score += (
                    self.config.score.robot_side_score_weight
                    * dot(
                        to_robot,
                        scale(approach, -1.0),
                    )
                )

        # Calculate the score for thin upright side grasps
        if thin and spec.kind == "side":
            score += (
                self.config.score.thin_short_side_bonus
                if abs(spec.width - short_side) < _RATIO_EPS
                else self.config.score.thin_other_side_penalty
            )

        return score


# ---------- Public API used by grasp_object.py ----------

class GeometricGraspPlanner:
    """Stable public API for the ROS grasp execution node."""

    def __init__(
        self,
        config: GeometryConfig,
    ) -> None:
        self.config = config

        self._policy = GraspPolicy(
            config.policy,
            config.score,
        )

        self._poses = GripperPoseFactory(
            config.gripper.default_approach_axis,
            config.gripper.default_closing_axis,
        )

        self._generator = CandidateGenerator(
            config,
            self._policy,
            self._poses,
        )

    def set_gripper_axes(
        self,
        approach: Vec3,
        closing: Vec3,
    ) -> None:
        self._poses.set_gripper_axes(
            approach,
            closing,
        )

    def policy(
        self,
        target: Target,
    ) -> str:
        return self._policy.select(target)

    def requires_box_collision(
        self,
        target: Target,
    ) -> bool:
        return self._policy.requires_box_collision(target)

    def opening_for(
        self,
        width: float,
    ) -> Optional[float]:
        return self._generator.opening_for(width)

    def pose(
        self,
        frame: str,
        position: Vec3,
        approach: Vec3,
        closing: Vec3,
    ) -> PoseStamped:
        return self._poses.pose(
            frame,
            position,
            approach,
            closing,
        )

    def candidates(
        self,
        target: Target,
        on_reject: Optional[Callable[[str], None]] = None,
    ) -> List[GraspCandidate]:
        return self._generator.generate(
            target,
            on_reject,
        )