#!/usr/bin/env python3
"""Simple catalog-driven ROS action router."""

from __future__ import annotations

import importlib
import json
import math
from collections import deque
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import rclpy
from action_msgs.msg import GoalStatus
from ament_index_python.packages import get_package_share_directory
from rclpy.action import ActionClient
from rclpy.node import Node
from std_msgs.msg import String, Bool
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image
from tiago.msg import VLMRequest

from utils.action import ActionPlanValidator, check_json, load_action_catalog, load_robot_config


class ActionRouter(Node):
    """
    Execute validated plans from /vllm_response.

    The catalog decides how each action is executed. Topic publishers and
    topic-completion subscribers are created once at startup, not temporarily
    during each action.
    """

    def __init__(self) -> None:
        super().__init__("action_router")

        config = load_robot_config("action_router")["action_router"]
        config_dir = Path(get_package_share_directory("tiago")) / "config"
        self.catalog_path = (config_dir / config["catalog_path"]).resolve()

        self.catalog = load_action_catalog(self.catalog_path)
        self.validator = ActionPlanValidator(str(config.get("map_frame", "map")), self.catalog)

        self.plan_sub = self.create_subscription(String, str(config["plan_topic"]), self.plan_callback, 10)
        self.status_pub = self.create_publisher(String, str(config["status_topic"]), 10)

        # It is inactive during the normal pipeline unless an event node publishes here
        self.external_stop_sub = self.create_subscription(
            Bool,
            "/hrai/executor/stop",
            self._external_stop_callback,
            10,
        )

        # Internal observe_scene / observe_rotate handler state
        self.latest_camera_frame = None
        self.robot_moved = False
        self.awaiting_internal_replan = False
        self.observation_prompt_path = config_dir / "observation_prompt.txt"

        self.system_request_pub = self.create_publisher(VLMRequest, "/sys_request", 10)

        self.camera_sub = self.create_subscription(
            Image,
            "/head_front_camera/rgb/image_raw",
            self._camera_callback,
            10,
        )

        self.odom_sub = self.create_subscription(
            Odometry,
            "/mobile_base_controller/odom",
            self._odom_callback,
            10,
        )

        self.types: Dict[str, Any] = {}
        self.topic_publishers: Dict[str, Any] = {}
        self.completion_subs: Dict[Tuple[str, str], Any] = {}
        self.action_clients: Dict[str, ActionClient] = {}

        self.internal_handlers = {
            "observation_refinement": self._run_observation_refinement,

            # Backward compatibility with older catalog entries
            "observe_scene": self._run_observation_refinement,
            "observe_rotate": self._run_observation_refinement,
        }

        self.plan_id: Optional[str] = None
        self.metadata: Optional[Dict[str, Any]] = None
        self.actions = deque()
        self.current: Optional[Dict[str, Any]] = None
        self.queued_plan: Optional[Dict[str, Any]] = None

        self.busy = False
        self.waiting = False
        self.current_completion: Optional[Dict[str, Any]] = None
        self.current_execution: Optional[Dict[str, Any]] = None
        self.goal_handle = None

        self._create_catalog_interfaces()

        self.get_logger().info(
            "Action Router ready. "
            f"plan_topic='{config['plan_topic']}', "
            f"status_topic='{config['status_topic']}', "
            f"catalog='{self.catalog_path}'."
        )

    # ------------------------------------------------------------------
    # External event stop
    # ------------------------------------------------------------------

    def _external_stop_callback(self, msg: Bool) -> None:
        """Handle external stop events from /hrai/executor/stop."""
        if not msg.data:
            return

        if not self.busy:
            self.get_logger().warning("External stop received, but no plan is active.")
            return

        self._stop_current_plan("Current plan stopped by external simulated event.")

    def _stop_current_plan(self, detail: str) -> None:
        """Stop the current plan and cancel any active ROS action goal."""
        action_id = self._action_id()

        if self.goal_handle is not None:
            try:
                self.goal_handle.cancel_goal_async()
            except Exception as error:
                self.get_logger().warning(f"Could not cancel active ROS action goal: {error}")

        self.queued_plan = None
        self._finish_plan(False, "plan_failed", detail, action_id)

    # ------------------------------------------------------------------
    # Startup: persistent ROS interfaces from catalog
    # ------------------------------------------------------------------

    def _create_catalog_interfaces(self) -> None:
        """Create topic publishers, topic-completion subscribers, 
        and action clients for all enabled actions in the catalog."""
        for action_type, spec in self.catalog.items():
            if not spec.get("enabled", True):
                continue

            execution = spec.get("execution", {})
            transport = execution.get("transport")

            if transport == "topic":
                self._create_topic_interfaces(action_type, execution)
            elif transport == "action":
                self._create_action_client(action_type, execution, fail_on_error=False)
            elif transport == "internal":
                pass

    def _create_topic_interfaces(self, action_type: str, execution: Dict[str, Any]) -> None:
        """Create a topic publisher and a topic-completion subscriber for the given action type."""
        request = execution["request"]
        self.topic_publishers[action_type] = self.create_publisher(
            self._symbol(request["message_type"]), str(request["topic"]), 10
        )

        completion = execution.get("completion", {"mode": "immediate"})
        if completion.get("mode", "immediate") != "topic":
            return

        key = (str(completion["topic"]), str(completion["message_type"]))
        if key not in self.completion_subs:
            self.completion_subs[key] = self.create_subscription(
                self._symbol(completion["message_type"]),
                completion["topic"],
                lambda msg, key=key: self._on_topic_completion(key, msg),
                10,
            )

    def _create_action_client(
        self,
        action_type: str,
        execution: Dict[str, Any],
        fail_on_error: bool = True,
    ) -> Optional[ActionClient]:
        """Create a ROS action client for the given action type."""
        try:
            action_cls = self._symbol(execution["action_type"])
            client = ActionClient(self, action_cls, str(execution["action_name"]))
            self.action_clients[action_type] = client
            return client
        except Exception as error:
            if fail_on_error:
                raise
            self.get_logger().warning(f"Action client for '{action_type}' not ready: {error}")
            return None

    # ------------------------------------------------------------------
    # Plan handling
    # ------------------------------------------------------------------

    def plan_callback(self, msg: String) -> None:
        """Handle incoming plans from /vllm_response."""
        plan, error = self._parse_plan(msg.data)
        if error:
            if self.busy and self.awaiting_internal_replan:
                self.awaiting_internal_replan = False
                self._fail_plan(f"Observation replanning returned an invalid plan: {error}")
            else:
                self._reject(error)
            return

        assert plan is not None
        if self.busy:
            self.queued_plan = plan
            self._status("queued", "A plan is already running; the latest plan will run next.")
            self.get_logger().info(f"Queued plan '{plan['plan_id']}'.")

            if self.awaiting_internal_replan:
                self.awaiting_internal_replan = False
                self._action_success("Observation completed and new plan queued.")

            return

        self._start_plan(plan)

    def _parse_plan(self, raw: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """Parse and validate the incoming plan JSON string."""
        try:
            payload = json.loads(check_json(raw.strip()))
        except Exception as error:
            return None, f"Invalid JSON format: {error}"

        return self.validator.validate(payload)

    def _start_plan(self, plan: Dict[str, Any]) -> None:
        """Start executing the given plan, assuming it has already been validated."""
        self.plan_id = plan.get("plan_id", "unknown")
        self.metadata = plan.get("interaction_metadata")
        self.actions = deque(plan.get("actions", []))
        self.current = None
        self.busy = True
        self.waiting = False
        self.current_completion = None
        self.current_execution = None
        self.goal_handle = None
        self.awaiting_internal_replan = False

        self._status("accepted", f"Accepted {len(self.actions)} action(s).")
        self.get_logger().info(f"Accepted plan '{self.plan_id}' with {len(self.actions)} action(s).")
        self._run_next_action()

    def _run_next_action(self) -> None:
        """Run the next action in the queue, if any."""
        if not self.busy or self.waiting:
            return

        if not self.actions:
            self._finish_plan(True, "plan_succeeded", "All actions completed.")
            return

        self.current = self.actions.popleft()
        action_type = self.current["type"]
        execution = self.catalog[action_type]["execution"]
        description = self.catalog[action_type].get("description", "Action started.")

        self._status("running", description, self._action_id(), action_type=action_type)
        self.get_logger().info(f"Running action '{self._action_id()}' ({action_type}).")

        try:
            transport = execution["transport"]
            if transport == "immediate":
                self._action_success(execution.get("success_detail", "Action completed."))
            elif transport == "topic":
                self._run_topic_action(execution)
            elif transport == "action":
                self._run_ros_action(execution)
            elif transport == "internal":
                self._run_internal_action(execution)
            else:
                self._fail_plan(f"Unsupported transport '{transport}'.")
        except Exception as error:
            self._fail_plan(f"Could not dispatch action '{action_type}': {error}")

    # ------------------------------------------------------------------
    # Internal transport: observe_scene / observe_rotate
    # ------------------------------------------------------------------

    def _camera_callback(self, msg: Image) -> None:
        self.latest_camera_frame = msg

    def _odom_callback(self, msg: Odometry) -> None:
        threshold = 0.05
        vel_x = msg.twist.twist.linear.x
        vel_y = msg.twist.twist.linear.y
        vel_theta = msg.twist.twist.angular.z

        linear_speed = math.sqrt(vel_x**2 + vel_y**2)
        angular_speed = abs(vel_theta)

        self.robot_moved = linear_speed >= threshold or angular_speed >= threshold

    def _run_internal_action(self, execution: Dict[str, Any]) -> None:
        """Run an internal action handler, such as observation refinement."""
        handler_name = str(execution.get("handler", ""))
        handler = self.internal_handlers.get(handler_name)

        if handler is None:
            self._fail_plan(f"Unsupported internal handler '{handler_name}'.")
            return

        handler(execution)

    def _run_observation_refinement(self, execution: Dict[str, Any]) -> None:
        """Run the observation refinement handler, which sends a request to the VLM node."""
        assert self.current is not None

        handler = str(execution.get("handler", "observation_refinement"))
        mode = str(execution.get("mode", "scene"))

        if self.latest_camera_frame is None:
            self._fail_plan("Observation failed: no camera frame is available.")
            return

        if self.system_request_pub.get_subscription_count() == 0:
            self._fail_plan("Observation failed: no VLM node is listening on '/sys_request'.")
            return

        if self.robot_moved:
            self.get_logger().warning(
                "Observation requested while robot is moving; using latest available camera frame."
            )

        request_json = self._arg("request_json")
        observation_prompt = self._read_observation_prompt()
        graph = ""

        vllm_prompt = VLMRequest()
        vllm_prompt.img = self.latest_camera_frame
        vllm_prompt.prompt = (
            f"{observation_prompt}\n\n"
            f"<observation_request>{request_json}</observation_request>\n"
            f"<semantic_graph>{graph}</semantic_graph>\n"
        )

        self.waiting = True
        self.current_execution = dict(execution)
        self.awaiting_internal_replan = True

        self.system_request_pub.publish(vllm_prompt)
        self.get_logger().info(
            f"Internal observation handler '{handler}' (mode={mode}) sent refinement request to /sys_request."
        )

    def _read_observation_prompt(self) -> str:
        """Read the observation prompt from the configured path or fallback to a default prompt."""
        candidates = [
            self.observation_prompt_path,
            Path("/root/exchange/exchange/src/tiago/config/observation_prompt.txt"),
            Path("/root/exchange/exchange/install/tiago/share/tiago/config/observation_prompt.txt"),
            Path("exchange/src/tiago/config/observation_prompt.txt"),
        ]

        for path in candidates:
            try:
                if path.exists():
                    return path.read_text(encoding="utf-8")
            except Exception as error:
                self.get_logger().warning(f"Could not read observation prompt '{path}': {error}")

        self.get_logger().warning("observation_prompt.txt not found; using fallback observation prompt.")
        return (
            "# OBSERVATION REFINEMENT CALL\n"
            "Use the current image and observation_request to return a complete valid action plan.\n"
            "Return JSON only."
        )

    # ------------------------------------------------------------------
    # Topic transport
    # ------------------------------------------------------------------

    def _run_topic_action(self, execution: Dict[str, Any]) -> None:
        """Run a topic-based action by publishing a message and optionally waiting for a completion message."""
        assert self.current is not None

        action_type = self.current["type"]
        request = execution["request"]
        topic = str(request["topic"])
        publisher = self.topic_publishers.get(action_type)

        if publisher is None:
            self._fail_plan(f"No publisher exists for topic action '{action_type}'.")
            return

        message = self._build_message(request["message_type"], request.get("fields", {}))
        matched = publisher.get_subscription_count()

        if matched == 0:
            self._fail_plan(f"No subscriber is listening on '{topic}'. Request was not published.")
            return

        completion = execution.get("completion", {"mode": "immediate"})
        if completion.get("mode", "immediate") == "topic":
            self.waiting = True
            self.current_completion = completion
        else:
            self.current_completion = None

        publisher.publish(message)
        self.get_logger().info(f"Published '{action_type}' to '{topic}': {message}")

        if not self.waiting:
            self._action_success(completion.get("success_detail", "Topic request published."))

    def _on_topic_completion(self, key: Tuple[str, str], msg: Any) -> None:
        """Handle completion messages for topic-based actions."""
        if not self.busy or not self.waiting or self.current_completion is None:
            return

        expected = (str(self.current_completion["topic"]), str(self.current_completion["message_type"]))
        if key != expected:
            return

        try:
            rule = self.current_completion["success"]
            success = self._get(msg, rule["path"]) == rule["equals"]
        except Exception as error:
            self._fail_plan(f"Invalid completion message: {error}")
            return

        detail = self.current_completion.get(
            "success_detail" if success else "failure_detail",
            "Topic action completed." if success else "Topic action failed.",
        )

        self._action_success(detail) if success else self._fail_plan(detail)

    # ------------------------------------------------------------------
    # ROS action transport
    # ------------------------------------------------------------------

    def _run_ros_action(self, execution: Dict[str, Any]) -> None:
        """Run a ROS action by sending a goal and waiting for the result."""
        assert self.current is not None

        action_type = self.current["type"]
        action_cls = self._symbol(execution["action_type"])
        client = self.action_clients.get(action_type)
        if client is None:
            client = self._create_action_client(action_type, execution)

        if client is None or not client.server_is_ready():
            self._fail_plan(f"Action server '{execution['action_name']}' is unavailable.")
            return

        goal = action_cls.Goal()
        for path, mapping in execution.get("goal_fields", {}).items():
            self._set(goal, path, self._value(mapping))

        self.waiting = True
        self.current_execution = execution
        client.send_goal_async(goal).add_done_callback(self._on_goal_response)

    def _on_goal_response(self, future: Any) -> None:
        """Handle the response from sending a ROS action goal."""
        if not self.busy or not self.waiting or self.current_execution is None:
            return

        try:
            self.goal_handle = future.result()
        except Exception as error:
            self._fail_plan(f"Could not obtain action response: {error}")
            return

        if self.goal_handle is None or not self.goal_handle.accepted:
            self._fail_plan("ROS Action Server rejected the goal.")
            return

        self.get_logger().info(f"ROS action goal accepted for '{self.current['type']}'.")
        self.goal_handle.get_result_async().add_done_callback(self._on_action_result)

    def _on_action_result(self, future: Any) -> None:
        """Handle the result of a ROS action goal."""
        if not self.busy or not self.waiting or self.current_execution is None:
            return

        try:
            wrapped = future.result()
            result = wrapped.result
            result_spec = self.current_execution["result"]
            rule = result_spec["success"]
            success = wrapped.status == GoalStatus.STATUS_SUCCEEDED and self._get(result, rule["path"]) == rule["equals"]
            message_path = result_spec.get("message_path")
            message = str(self._get(result, message_path)) if message_path else ""
        except Exception as error:
            self._fail_plan(f"Could not decode action result: {error}")
            return

        detail = message or result_spec.get(
            "success_detail" if success else "failure_detail",
            "ROS action completed." if success else "ROS action failed.",
        )
        self._action_success(detail) if success else self._fail_plan(detail)

    # ------------------------------------------------------------------
    # Status and state cleanup
    # ------------------------------------------------------------------

    def _action_success(self, detail: str) -> None:
        """Handle the successful completion of the current action and proceed to the next one."""
        action_id = self._action_id()
        action_type = self.current["type"] if self.current else None

        self.waiting = False
        self.current_completion = None
        self.current_execution = None
        self.goal_handle = None

        self._status("action_succeeded", detail, action_id, action_type=action_type)
        self.get_logger().info(f"Action '{action_id}' succeeded: {detail}")

        self.current = None
        self._run_next_action()

    def _fail_plan(self, detail: str) -> None:
        """Handle the failure of the current plan and clean up state."""
        self._finish_plan(False, "plan_failed", detail, self._action_id())

    def _finish_plan(self, success: bool, state: str, detail: str, action_id: Optional[str] = None) -> None:
        """Finish the current plan, clean up state, and optionally start a queued plan."""
        self.actions.clear()
        self.current = None
        self.busy = False
        self.waiting = False
        self.current_completion = None
        self.current_execution = None
        self.goal_handle = None
        self.awaiting_internal_replan = False

        self._status(state, detail, action_id)
        if success:
            self.get_logger().info(detail)
        else:
            self.get_logger().error(detail)

        next_plan = self.queued_plan
        self.queued_plan = None
        if next_plan is not None:
            self._start_plan(next_plan)

    def _reject(self, detail: str) -> None:
        """Reject an incoming plan due to validation errors."""
        self._status("rejected", detail)
        self.get_logger().error(f"Rejected incoming plan: {detail}")

    def _status(self, state: str, detail: str, action_id: Optional[str] = None, **extra: Any) -> None:
        """Publish a status message with the given state, detail, and optional action ID."""
        payload = {"state": state, "detail": detail, "plan_id": self.plan_id, "action_id": action_id}

        if self.metadata:
            payload["recognized_person"] = self.metadata.get("recognized_person")
            payload["request_accepted"] = self.metadata.get("request_accepted")

        payload.update(extra)
        self.status_pub.publish(String(data=json.dumps(payload, sort_keys=True, default=str)))

    def _action_id(self) -> Optional[str]:
        """Return the ID of the current action, if any."""
        return self.current.get("id") if self.current else None

    # ------------------------------------------------------------------
    # Generic message/catalog helpers
    # ------------------------------------------------------------------

    def _build_message(self, message_type: str, fields: Dict[str, Dict[str, Any]]) -> Any:
        """Build a ROS message of the given type and populate its fields based on the catalog mapping."""
        message = self._symbol(message_type)()
        for path, mapping in fields.items():
            self._set(message, path, self._value(mapping))
        return message

    def _value(self, mapping: Dict[str, Any]) -> Any:
        """Determine the value for a field based on the catalog mapping."""
        if "arg" in mapping:
            value = self._arg(mapping["arg"])
        elif "value" in mapping:
            value = mapping["value"]
        elif mapping.get("source") == "now":
            value = self.get_clock().now().to_msg()
        else:
            raise ValueError(f"Invalid field mapping: {mapping}")

        transform = mapping.get("transform")
        if transform == "yaw_to_quaternion_z":
            return math.sin(float(value) / 2.0)
        if transform == "yaw_to_quaternion_w":
            return math.cos(float(value) / 2.0)
        if transform:
            raise ValueError(f"Unsupported transform '{transform}'.")
        return value

    def _arg(self, name: str) -> Any:
        """Retrieve the value of an argument for the current action, using defaults from the catalog if necessary."""
        assert self.current is not None

        args = self.current.get("args", {})
        if name in args:
            return args[name]

        arg_spec = self.catalog[self.current["type"]].get("args", {}).get(name, {})
        if "default" in arg_spec:
            return arg_spec["default"]

        raise KeyError(f"Missing required argument '{name}' for action '{self.current['type']}'.")

    def _symbol(self, name: str) -> Any:
        """Dynamically import and return a symbol (class or function) by its fully qualified name."""
        if name not in self.types:
            module_name, symbol_name = name.rsplit(".", 1)
            self.types[name] = getattr(importlib.import_module(module_name), symbol_name)
        return self.types[name]

    @staticmethod
    def _set(message: Any, path: str, value: Any) -> None:
        """Set a nested attribute in a message based on a dot-separated path."""
        target = message
        parts = path.split(".")
        for part in parts[:-1]:
            target = getattr(target, part)
        setattr(target, parts[-1], value)

    @staticmethod
    def _get(message: Any, path: str) -> Any:
        """Get a nested attribute from a message based on a dot-separated path."""
        value = message
        for part in path.split("."):
            value = getattr(value, part)
        return value


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ActionRouter()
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