#!/usr/bin/env python3
"""LOST-3DSG JSON target acquisition pipeline for TIAGo grasping.

Expected LOST node schema:
{
  "label": "...",
  "centroid": [x, y, z],
  "bbox": {
    "x_min": ..., "x_max": ...,
    "y_min": ..., "y_max": ...,
    "z_min": ..., "z_max": ...
  },
  "description": "...",
  "color": "...",
  "material": "...",
  "shape": "..."
}

Only fields needed by geometric grasping are converted into Target:
label, center, size, frame, yaw, purpose and object_id.
"""

import json
import math
import os
import time
from dataclasses import dataclass
from typing import Callable, List

from rclpy.duration import Duration as RclpyDuration
from rclpy.time import Time

from .grasp_math import (
    Target,
    Vec3,
    add,
    rotate_quaternion,
    yaw_from_quaternion,
)


# ---------- Target configuration ----------

@dataclass(frozen=True)
class TargetSourceConfig:
    """Where the LOST node JSON is read and how missing fields are interpreted."""

    json_path: str
    timeout_sec: float
    poll_period_sec: float
    input_frame: str
    center_source: str
    default_yaw_rad: float


@dataclass(frozen=True)
class TargetFrameConfig:
    """Frame in which grasp planning will be performed."""

    output_frame: str
    lookup_timeout_sec: float


@dataclass(frozen=True)
class TargetSelectionConfig:
    """How one target is selected among input nodes."""

    label: str
    object_id: str
    index: int


@dataclass(frozen=True)
class TargetPurposeConfig:
    """Task semantic used by the grasp policy."""

    override: str
    default: str


@dataclass(frozen=True)
class TargetValidationConfig:
    """Physical and workspace limits for a valid grasp target."""

    min_dimension_m: float
    max_dimension_m: float
    min_forward_m: float
    max_forward_m: float
    max_lateral_m: float
    min_z_m: float
    max_z_m: float


@dataclass(frozen=True)
class TargetConfig:
    """Complete target-acquisition configuration."""

    source: TargetSourceConfig
    frame: TargetFrameConfig
    selection: TargetSelectionConfig
    purpose: TargetPurposeConfig
    validation: TargetValidationConfig


# ---------- JSON parsing helpers ----------

def normalise_purpose(value: object) -> str:
    """Normalize task-purpose strings from ROS parameters or graph fields."""

    return " ".join(
        str(value or "")
        .lower()
        .replace("_", " ")
        .replace("-", " ")
        .split()
    )


def parse_xyz_list(value: object, field: str) -> Vec3:
    """Convert a JSON [x, y, z] array into Vec3."""

    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(
            f"{field} must be a list [x, y, z]"
        )

    try:
        return (
            float(value[0]),
            float(value[1]),
            float(value[2]),
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{field} must contain numeric x, y, z values"
        ) from exc


def parse_bbox(value: object) -> tuple[Vec3, Vec3]:
    """Return center and dimensions from a LOST axis-aligned bbox."""

    if not isinstance(value, dict):
        raise ValueError("bbox must be an object")

    try:
        x_min = float(value["x_min"])
        x_max = float(value["x_max"])
        y_min = float(value["y_min"])
        y_max = float(value["y_max"])
        z_min = float(value["z_min"])
        z_max = float(value["z_max"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "bbox must contain numeric x_min/x_max, "
            "y_min/y_max and z_min/z_max"
        ) from exc

    size = (
        x_max - x_min,
        y_max - y_min,
        z_max - z_min,
    )

    if min(size) <= 0.0:
        raise ValueError(
            f"bbox is degenerate or inverted: size={size}"
        )

    center = (
        (x_min + x_max) / 2.0,
        (y_min + y_max) / 2.0,
        (z_min + z_max) / 2.0,
    )

    return center, size


# ---------- Step 1: LOST node reader ----------

class JsonTargetReader:
    """Read one LOST-3DSG node and convert it into a Target."""

    def __init__(
        self,
        path: str,
        source_config: TargetSourceConfig,
        purpose_config: TargetPurposeConfig,
    ) -> None:
        self.path = path
        self.source_config = source_config
        self.purpose_config = purpose_config

    def read(self) -> List[Target]:
        """Read the LOST JSON file and convert nodes into Target objects."""

        with open(self.path, encoding="utf-8") as stream:
            document = json.load(stream)

        if isinstance(document, dict):
            nodes = [document]

        elif isinstance(document, list):
            nodes = document

        else:
            raise ValueError(
                "LOST target JSON must contain one node or a list of nodes"
            )

        if not nodes:
            raise ValueError("LOST target JSON is empty")

        targets: List[Target] = []

        for index, node in enumerate(nodes):
            if not isinstance(node, dict):
                raise ValueError(
                    f"LOST node at index {index} is not an object"
                )

            targets.append(self._parse_lost_node(node))

        return targets

    def _parse_lost_node(self, node: dict) -> Target:
        """Convert a LOST node into a Target object."""

        label = str(node.get("label", "")).strip().lower()

        if not label:
            raise ValueError(
                "LOST node has an empty or missing label"
            )

        bbox_center, size = parse_bbox(node.get("bbox"))
        center = self._center(node, bbox_center)

        frame = str(
            node.get("frame_id", self.source_config.input_frame)
        ).strip()

        if not frame:
            raise ValueError(
                "No coordinate frame: add frame_id to the LOST node "
                "or set lost_input_frame in grasping.yaml"
            )

        yaw = self._yaw(node)
        object_id = self._object_id(node, label, center)

        purpose = (
            self.purpose_config.override
            or normalise_purpose(node.get("purpose"))
            or self.purpose_config.default
        )

        return Target(
            label=label,
            frame=frame,
            center=center,
            size=size,
            purpose=purpose,
            yaw=yaw,
            source=f"lost:{os.path.basename(self.path)}#{object_id}",
            object_id=object_id,
        )

    def _center(
        self,
        node: dict,
        bbox_center: Vec3,
    ) -> Vec3:
        """Return the target center from LOST node, using bbox or centroid."""

        source = self.source_config.center_source

        if source == "bbox_center":
            return bbox_center

        if source == "centroid":
            return parse_xyz_list(
                node.get("centroid"),
                "centroid",
            )

        raise ValueError(
            "lost_center_source must be "
            "'bbox_center' or 'centroid'"
        )

    def _yaw(self, node: dict) -> float:
        """Return the target yaw from LOST node, using default if missing."""

        raw_yaw = node.get(
            "yaw",
            self.source_config.default_yaw_rad,
        )

        try:
            return float(raw_yaw)
        except (TypeError, ValueError) as exc:
            raise ValueError("yaw must be numeric") from exc

    @staticmethod
    def _object_id(
        node: dict,
        label: str,
        center: Vec3,
    ) -> str:
        """Return the target object_id from LOST node, or generate a unique one."""

        for key in ("id", "object_id", "uuid", "node_id"):
            value = str(node.get(key, "")).strip()

            if value:
                return value

        return (
            f"lost:{label}:"
            f"{center[0]:.4f}:"
            f"{center[1]:.4f}:"
            f"{center[2]:.4f}"
        )


# ---------- Step 2: target-frame transformation ----------

class TargetFrameTransformer:
    """Transform target center and yaw into the planning frame."""

    def __init__(
        self,
        tf_buffer: object,
        config: TargetFrameConfig,
    ) -> None:
        self.tf_buffer = tf_buffer
        self.config = config

    def transform(self, target: Target) -> Target:
        if target.frame == self.config.output_frame:
            return target

        try:
            transform = self.tf_buffer.lookup_transform(
                self.config.output_frame,
                target.frame,
                Time(),
                timeout=RclpyDuration(
                    seconds=self.config.lookup_timeout_sec
                ),
            )
        except Exception as exc:
            raise RuntimeError(
                "TF not available "
                f"{target.frame}->{self.config.output_frame}: {exc}"
            ) from exc

        translation = transform.transform.translation
        rotation = transform.transform.rotation

        return Target(
            label=target.label,
            frame=self.config.output_frame,
            center=add(
                rotate_quaternion(target.center, rotation),
                (
                    translation.x,
                    translation.y,
                    translation.z,
                ),
            ),
            size=target.size,
            purpose=target.purpose,
            yaw=target.yaw + yaw_from_quaternion(rotation),
            source=(
                f"{target.source}_to_{self.config.output_frame}"
            ),
            object_id=target.object_id,
        )


# ---------- Step 3: target selection ----------

class TargetSelector:
    """Select by id or label; accept the sole node when both are empty."""

    def __init__(
        self,
        config: TargetSelectionConfig,
    ) -> None:
        self.config = config

    def select(self, targets: List[Target]) -> Target:
        if self.config.object_id:
            matches = [
                target
                for target in targets
                if target.object_id == self.config.object_id
            ]
            selector = f"id={self.config.object_id!r}"

        elif self.config.label:
            matches = [
                target
                for target in targets
                if target.label == self.config.label
            ]
            selector = f"label={self.config.label!r}"

        else:
            matches = list(targets)
            selector = "the LOST target node"

        # Sort by distance to the robot origin in the map frame, 
        # so that index=0 is the closest target
        matches.sort(
            key=lambda target: math.hypot(
                target.center[0],
                target.center[1],
            )
        )

        if not matches:
            raise RuntimeError(
                f"No active target with {selector}"
            )

        if self.config.index >= len(matches):
            raise RuntimeError(
                f"target_index={self.config.index}, "
                f"but only {len(matches)} compatible targets exist"
            )

        return matches[self.config.index]


# ---------- Step 4: target validation ----------

class TargetValidator:
    """Reject invalid bounding boxes and targets outside the workspace."""

    def __init__(
        self,
        config: TargetValidationConfig,
    ) -> None:
        self.config = config

    def validate(self, target: Target) -> None:
        if min(target.size) < self.config.min_dimension_m:
            raise RuntimeError(
                f"BBox too small/degenerate: size={target.size}"
            )

        if max(target.size) > self.config.max_dimension_m:
            raise RuntimeError(
                f"BBox too large: size={target.size}"
            )

        if target.frame != "base_footprint":
            return

        x, y, z = target.center

        if not (
            self.config.min_forward_m
            <= x
            <= self.config.max_forward_m
        ):
            raise RuntimeError(
                f"Target out of front range: x={x:.3f}"
            )

        if abs(y) > self.config.max_lateral_m:
            raise RuntimeError(
                f"Target out of lateral range: y={y:.3f}"
            )

        if not (
            self.config.min_z_m
            <= z
            <= self.config.max_z_m
        ):
            raise RuntimeError(
                f"Target out of vertical range: z={z:.3f}"
            )


# ---------- Step 5: provider facade with retry ----------

class JsonTargetProvider:
    """Public target API used by grasp_object.py."""

    def __init__(
        self,
        config: TargetConfig,
        tf_buffer: object,
    ) -> None:
        self.config = config
        self.path = os.path.expanduser(
            config.source.json_path
        )

        if not self.path:
            raise ValueError("target_json_path is empty")

        if not config.source.input_frame:
            raise ValueError("lost_input_frame is empty")

        if config.source.center_source not in {
            "bbox_center",
            "centroid",
        }:
            raise ValueError(
                "lost_center_source must be "
                "'bbox_center' or 'centroid'"
            )

        if not config.frame.output_frame:
            raise ValueError("target_output_frame is empty")

        self.reader = JsonTargetReader(
            self.path,
            config.source,
            config.purpose,
        )

        self.transformer = TargetFrameTransformer(
            tf_buffer,
            config.frame,
        )

        self.selector = TargetSelector(
            config.selection,
        )

        self.validator = TargetValidator(
            config.validation,
        )

    def get(
        self,
        spin_once: Callable[[float], None],
        is_running: Callable[[], bool],
    ) -> Target:
        deadline = (
            time.monotonic()
            + self.config.source.timeout_sec
        )
        last_error = "LOST target JSON not yet read"

        # Keep trying until timeout or ROS shutdown
        while is_running() and time.monotonic() < deadline:
            try:
                targets = [
                    self.transformer.transform(target)
                    for target in self.reader.read()
                ]

                target = self.selector.select(targets)
                self.validator.validate(target)
                return target

            except (
                OSError,
                json.JSONDecodeError,
                ValueError,
                RuntimeError,
            ) as exc:
                last_error = str(exc)

            spin_once(
                max(
                    0.01,
                    min(
                        self.config.source.poll_period_sec,
                        0.20,
                    ),
                )
            )

        raise RuntimeError(
            f"Timeout LOST target JSON: {last_error}. "
            f"path={self.path}"
        )