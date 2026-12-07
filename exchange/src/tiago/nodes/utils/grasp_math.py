#!/usr/bin/env python3
"""Shared target model and 3D geometry utilities for TIAGo grasping.

This module contains only reusable data structures and math helpers.
"""

import math
from dataclasses import dataclass
from typing import Tuple

from geometry_msgs.msg import Quaternion


Vec3 = Tuple[float, float, float]
Mat3 = Tuple[
    Tuple[float, float, float],
    Tuple[float, float, float],
    Tuple[float, float, float],
]

_EPS = 1e-9 # epsilon for floating-point comparisons


# ---------- Shared target data ----------

@dataclass(frozen=True)
class Target:
    """Object description shared by target acquisition and grasp geometry."""

    label: str
    frame: str
    center: Vec3
    size: Vec3
    purpose: str
    yaw: float
    source: str = "json"
    object_id: str = ""

    @property
    def z_min(self) -> float:
        return self.center[2] - self.size[2] / 2.0

    @property
    def z_max(self) -> float:
        return self.center[2] + self.size[2] / 2.0


# ---------- Vector operations ----------

def add(a: Vec3, b: Vec3) -> Vec3:
    """Add two 3D vectors."""
    return (
        a[0] + b[0],
        a[1] + b[1],
        a[2] + b[2],
    )


def sub(a: Vec3, b: Vec3) -> Vec3:
    """Subtract two 3D vectors."""
    return (
        a[0] - b[0],
        a[1] - b[1],
        a[2] - b[2],
    )


def scale(vector: Vec3, factor: float) -> Vec3:
    """Scale a 3D vector by a scalar factor."""
    return (
        factor * vector[0],
        factor * vector[1],
        factor * vector[2],
    )


def dot(a: Vec3, b: Vec3) -> float:
    """Compute the dot product of two 3D vectors."""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a: Vec3, b: Vec3) -> Vec3:
    """Compute the cross product of two 3D vectors."""
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def norm(vector: Vec3) -> float:
    """Compute the Euclidean norm (length) of a 3D vector."""
    return math.sqrt(dot(vector, vector))


def unit(vector: Vec3) -> Vec3:
    """Return the unit vector (normalized) of a 3D vector."""
    length = norm(vector)

    if length < _EPS:
        raise ValueError(f"Null Vector: {vector}")

    return scale(vector, 1.0 / length)


# ---------- Rotations and quaternions ----------

def rotate_yaw(vector: Vec3, yaw: float) -> Vec3:
    """Rotate a 3D vector around the Z-axis by a yaw angle."""
    cos_yaw = math.cos(yaw)
    sin_yaw = math.sin(yaw)

    return (
        cos_yaw * vector[0] - sin_yaw * vector[1],
        sin_yaw * vector[0] + cos_yaw * vector[1],
        vector[2],
    )


def rotate_quaternion(vector: Vec3, quaternion: Quaternion) -> Vec3:
    """Rotate a 3D vector using a ROS quaternion."""

    tx = 2.0 * (
        quaternion.y * vector[2] - quaternion.z * vector[1]
    )
    ty = 2.0 * (
        quaternion.z * vector[0] - quaternion.x * vector[2]
    )
    tz = 2.0 * (
        quaternion.x * vector[1] - quaternion.y * vector[0]
    )

    return (
        vector[0]
        + quaternion.w * tx
        + quaternion.y * tz
        - quaternion.z * ty,
        vector[1]
        + quaternion.w * ty
        + quaternion.z * tx
        - quaternion.x * tz,
        vector[2]
        + quaternion.w * tz
        + quaternion.x * ty
        - quaternion.y * tx,
    )


def yaw_from_quaternion(quaternion: Quaternion) -> float:
    """Calculate the yaw angle from a ROS quaternion."""
    return math.atan2(
        2.0 * (
            quaternion.w * quaternion.z
            + quaternion.x * quaternion.y
        ),
        1.0 - 2.0 * (
            quaternion.y * quaternion.y
            + quaternion.z * quaternion.z
        ),
    )


def quaternion_from_matrix(matrix: Mat3) -> Quaternion:
    """Convert a 3x3 rotation matrix into a normalized ROS quaternion."""

    r00, r01, r02 = matrix[0]
    r10, r11, r12 = matrix[1]
    r20, r21, r22 = matrix[2]

    trace = r00 + r11 + r22

    if trace > 0.0:
        factor = 2.0 * math.sqrt(trace + 1.0)
        values = (
            (r21 - r12) / factor,
            (r02 - r20) / factor,
            (r10 - r01) / factor,
            0.25 * factor,
        )

    elif r00 > r11 and r00 > r22:
        factor = 2.0 * math.sqrt(1.0 + r00 - r11 - r22)
        values = (
            0.25 * factor,
            (r01 + r10) / factor,
            (r02 + r20) / factor,
            (r21 - r12) / factor,
        )

    elif r11 > r22:
        factor = 2.0 * math.sqrt(1.0 + r11 - r00 - r22)
        values = (
            (r01 + r10) / factor,
            0.25 * factor,
            (r12 + r21) / factor,
            (r02 - r20) / factor,
        )

    else:
        factor = 2.0 * math.sqrt(1.0 + r22 - r00 - r11)
        values = (
            (r02 + r20) / factor,
            (r12 + r21) / factor,
            0.25 * factor,
            (r10 - r01) / factor,
        )

    length = math.sqrt(sum(value * value for value in values))

    return Quaternion(
        x=values[0] / length,
        y=values[1] / length,
        z=values[2] / length,
        w=values[3] / length,
    )


def orthonormal_axes(
    approach: Vec3,
    closing: Vec3,
) -> Tuple[Vec3, Vec3, Vec3]:
    """Build an orthonormal basis from approach and finger-closing axes."""

    # Normalize the approach and closing axes
    approach_axis = unit(approach)
    closing_axis = unit(
        sub(
            closing,
            scale(approach_axis, dot(closing, approach_axis)),
        )
    )
    # Compute the normal axis as the cross product of the approach and closing axes
    normal_axis = unit(cross(approach_axis, closing_axis))

    return (
        approach_axis,
        unit(cross(normal_axis, approach_axis)),
        normal_axis,
    )


def orientation_from_axes(
    local_approach: Vec3,
    local_closing: Vec3,
    world_approach: Vec3,
    world_closing: Vec3,
) -> Quaternion:
    """Return the gripper orientation mapping local axes to world axes."""

    # Build orthonormal bases for local and world axes
    local_axes = orthonormal_axes(local_approach, local_closing)
    world_axes = orthonormal_axes(world_approach, world_closing)

    rows = []

    # Compute the rotation matrix mapping local axes to world axes
    for row in range(3):
        rows.append(
            tuple(
                sum(
                    world_axes[axis][row] * local_axes[axis][column]
                    for axis in range(3)
                )
                for column in range(3)
            )
        )

    matrix: Mat3 = (rows[0], rows[1], rows[2])
    return quaternion_from_matrix(matrix)