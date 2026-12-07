#!/usr/bin/env python3
"""Validation helpers for catalog-driven HRAI action plans using Pydantic."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, List
import os
import math
import yaml
import base64
import cv2
from ament_index_python.packages import get_package_share_directory

from vlm_format import ActionPlan as PydanticActionPlan

Vec3 = Tuple[float, float, float]
ActionCatalog = Dict[str, Dict[str, Any]]
ActionPlan = Dict[str, Any]


def load_robot_config(file):
    package_share_dir = get_package_share_directory(
        "tiago"
    )

    filename = os.path.join(
        package_share_dir,
        "config",
        f"{file}.yaml",
    )

    with open(
        filename,
        "r",
        encoding="utf-8",
    ) as config_file:
        return yaml.safe_load(config_file)


def numpy_to_base64(img, fmt='.png'):
    """Convert a NumPy image array to a base64-encoded string.
    Args:
        img (numpy.ndarray): The input image in NumPy array format.
        fmt (str): The image format for encoding (default is '.png').
    Returns:
        str: The base64-encoded string representation of the image.
    """
    
    _, buffer = cv2.imencode(fmt, img)
    return base64.b64encode(buffer).decode('utf-8')


def load_action_catalog(path: Path) -> ActionCatalog:
    """Load the action catalog (immutable for compatibility)."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception as error:
        raise RuntimeError(f"Cannot load action catalog '{path}': {error}")

    actions = data.get("actions")
    if not isinstance(actions, dict) or not actions:
        raise ValueError("Action catalog requires a non-empty actions mapping")
    return actions


def check_json(raw: str) -> str:
    """Check if the raw string is a JSON code block and clean it."""
    if raw.startswith("```"):
        lines = raw.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        raw = "\n".join(lines).strip()
    return raw


def clean_frame(frame: str) -> str:
    """Clean the frame string by removing leading slashes and whitespace."""
    return str(frame or "").strip().lstrip("/")


def wrap(angle: float) -> float:
    """Wrap the angle to the range [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def yaw_from_quaternion(q) -> float:
    """Calculate the yaw angle from a quaternion."""
    return math.atan2(
        2.0 * (q.w * q.z + q.x * q.y),
        1.0 - 2.0 * (q.y * q.y + q.z * q.z),
    )


def rotate_point(point: Vec3, q) -> Vec3:
    """Rotate a point in 3D space using a quaternion."""
    px, py, pz = point
    qx, qy, qz, qw = q.x, q.y, q.z, q.w

    tx = 2.0 * (qy * pz - qz * py)
    ty = 2.0 * (qz * px - qx * pz)
    tz = 2.0 * (qx * py - qy * px)

    return (
        px + qw * tx + (qy * tz - qz * ty),
        py + qw * ty + (qz * tx - qx * tz),
        pz + qw * tz + (qx * ty - qy * tx),
    )


def transform_point(point: Vec3, transform) -> Vec3:
    """Transform a point in 3D space using a translation and rotation."""
    x, y, z = rotate_point(point, transform.rotation)

    return (
        x + transform.translation.x,
        y + transform.translation.y,
        z + transform.translation.z,
    )


def median(values: List[float]) -> float:
    """Calculate the median of a list of values."""
    values = sorted(values)
    middle = len(values) // 2

    if len(values) % 2:
        return values[middle]

    return 0.5 * (values[middle - 1] + values[middle])


class ActionPlanValidator:
    """Validate the action plan through Pydantic and apply the robot catalog policies."""

    def __init__(self, map_frame: str, catalog: ActionCatalog) -> None:
        self.map_frame = map_frame
        self.catalog = catalog

    def validate(self, payload: Any) -> Tuple[Optional[ActionPlan], Optional[str]]:
        # 1. Structural Validation through Pydantic (vlm_format.py)
        try:
            # Parsing and automatic validation of the JSON schema
            pydantic_plan = PydanticActionPlan.model_validate(payload)
            # Transform in dict for the rest of the ROS router
            validated_dict = pydantic_plan.model_dump()
        except Exception as e:
            return None, f"Schema validation failed: {str(e)}"

        metadata = validated_dict.get("interaction_metadata")
        actions = validated_dict.get("actions", [])

        # 2. Logic/Authorization Validation based on YAML Catalog
        for index, action in enumerate(actions, 1):
            action_type = action["type"]
            action_id = action["id"]

            # Controls if the action exists in the robot catalog
            if action_type not in self.catalog:
                return None, f"Action '{action_id}' has an unsupported type '{action_type}' in catalog"

            spec = self.catalog[action_type]

            # Controls if the action is disabled in the robot
            if not spec.get("enabled", True):
                return None, f"Action '{action_id}' uses disabled type '{action_type}'"

            # Controls the authorization policies (Professor / Student)
            policy = spec.get("authorization", {})
            if policy:
                if policy.get("requires_accepted_request", False) and not metadata["request_accepted"]:
                    return None, f"Action '{action_id}' ({action_type}) is not authorized (request_accepted is False)"

                required_role = policy.get("requires_role")
                if required_role and metadata["recognized_person"] != required_role:
                    return None, f"Action '{action_id}' ({action_type}) requires role {required_role}, got {metadata['recognized_person']}"

        # Construct the output expected by the router
        validated_dict["plan_id"] = metadata.get("plan_id", "unknown") if metadata else "unknown"

        return validated_dict, None