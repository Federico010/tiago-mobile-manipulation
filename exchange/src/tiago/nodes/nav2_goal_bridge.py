#!/usr/bin/env python3
"""Persistent bridge from PoseStamped goals to Nav2."""

import copy
import json
import math
import sys
from typing import Optional, Tuple
import rclpy
import tf2_ros
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from lifecycle_msgs.msg import State
from lifecycle_msgs.srv import GetState
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.time import Time
from rclpy.node import Node
from std_msgs.msg import Bool, String
from utils.action import load_robot_config


class Nav2GoalBridge(Node):
    """Forward /hrai/navigation/goal messages to Nav2."""

    def __init__(self) -> None:
        super().__init__("nav2_goal_bridge")

        self.config = load_robot_config("nav2_goal_bridge")["nav2_goal_bridge"]
        self.map_frame = str(self.config["map_frame"])
        self.exit_after_result = bool(self.config["exit_after_result"])
        self.wait_for_nav2_active = bool(self.config["wait_for_nav2_active"])


        # The received x,y is the target, not the final robot pose.
        self.standoff_distance = float(
            self.config.get("standoff_distance", 0.65)
        )
        self.base_frame = str(
            self.config.get("base_frame", "base_footprint")
        )
        self.global_costmap_topic = str(
            self.config.get(
                "global_costmap_topic",
                "/global_costmap/costmap",
            )
        )
        self.candidate_clearance_radius = float(
            self.config.get("candidate_clearance_radius", 0.10)
        )
        self.occupancy_threshold = int(
            self.config.get("occupancy_threshold", 90)
        )

        self.tf_buffer = tf2_ros.Buffer(
            cache_time=Duration(seconds=10.0)
        )
        self.tf_listener = tf2_ros.TransformListener(
            self.tf_buffer,
            self,
        )

        self.latest_global_costmap: Optional[OccupancyGrid] = None
        self.costmap_sub = self.create_subscription(
            OccupancyGrid,
            self.global_costmap_topic,
            self._on_global_costmap,
            10,
        )

        self.goal_sub = self.create_subscription(
            PoseStamped,
            str(self.config["goal_topic"]),
            self._on_goal,
            10,
        )

        self.external_stop_sub = self.create_subscription(
            Bool,
            str(self.config["stop_topic"]),
            self._on_external_stop,
            10,
        )

        self.active_goal_pub = self.create_publisher(
            PoseStamped,
            str(self.config["active_goal_topic"]),
            10,
        )

        self.result_pub = self.create_publisher(
            Bool,
            str(self.config["result_topic"]),
            10,
        )

        self.status_pub = self.create_publisher(
            String,
            str(self.config["status_topic"]),
            10,
        )

        self.nav_client = ActionClient(
            self,
            NavigateToPose,
            str(self.config["nav2_action_name"]),
        )

        self.lifecycle_client = self.create_client(
            GetState,
            str(self.config["nav2_lifecycle_service"]),
        )

        self.pending_goal: Optional[PoseStamped] = None
        self.goal_handle = None
        self.cancel_requested = False
        self.cancel_in_progress = False

        self.busy = False
        self.finished = False
        self.exit_code = 0

        self.nav2_active = not self.wait_for_nav2_active
        self.lifecycle_request_pending = False
        self.last_wait_state = ""

        self.create_timer(
            0.5,
            self._try_send_pending_goal,
        )

        self.get_logger().info(
            "Nav2 goal bridge ready. "
            f"Listening on '{self.config['goal_topic']}' "
            f"and forwarding to "
            f"'{self.config['nav2_action_name']}'. "
            f"Perpendicular standoff={self.standoff_distance:.2f} m; "
            f"costmap='{self.global_costmap_topic}'; "
            "external stop='/hrai/executor/stop'."
        )

    # ------------------------------------------------------------------
    # External stop
    # ------------------------------------------------------------------

    def _on_external_stop(self, message: Bool) -> None:
        """Cancel a pending or active Nav2 goal."""
        if not message.data:
            return

        if self.pending_goal is not None and not self.busy:
            self.pending_goal = None
            self.get_logger().warning(
                "External stop received. Pending navigation goal discarded."
            )
            self._finish(
                False,
                "canceled",
                "Pending navigation goal canceled by external stop.",
            )
            return

        if not self.busy:
            self.get_logger().warning(
                "External stop received, but no navigation goal is active."
            )
            return

        self.cancel_requested = True

        if self.goal_handle is None:
            self.get_logger().warning(
                "External stop received while waiting for Nav2 to accept "
                "the goal. It will be canceled as soon as the goal handle "
                "is available."
            )
            self._publish_status(
                "canceling",
                "Waiting for the Nav2 goal handle before cancellation.",
            )
            return

        self._request_goal_cancel()

    def _request_goal_cancel(self) -> None:
        """Request cancellation of the currently accepted Nav2 goal."""
        if self.goal_handle is None or self.cancel_in_progress:
            return

        self.cancel_in_progress = True
        self._publish_status(
            "canceling",
            "Requesting cancellation of the active Nav2 goal.",
        )
        self.get_logger().warning(
            "Requesting cancellation of the active Nav2 goal."
        )

        try:
            future = self.goal_handle.cancel_goal_async()
            future.add_done_callback(self._on_cancel_response)
        except Exception as error:
            self.cancel_in_progress = False
            self.get_logger().error(
                f"Could not request Nav2 goal cancellation: {error}"
            )
            self._publish_status(
                "cancel_failed",
                f"Could not request Nav2 goal cancellation: {error}",
            )

    def _on_cancel_response(self, future) -> None:
        """Handle Nav2's acknowledgement of the cancel request."""
        self.cancel_in_progress = False

        try:
            response = future.result()
        except Exception as error:
            self.get_logger().error(
                f"Could not obtain Nav2 cancellation response: {error}"
            )
            self._publish_status(
                "cancel_failed",
                f"Could not obtain Nav2 cancellation response: {error}",
            )
            return

        if not response.goals_canceling:
            self.get_logger().warning(
                "Nav2 did not accept the goal cancellation request."
            )
            self._publish_status(
                "cancel_failed",
                "Nav2 did not accept the goal cancellation request.",
            )
            return

        self.get_logger().warning(
            "Nav2 accepted the cancellation request. "
            "Waiting for the final canceled result."
        )
        self._publish_status(
            "canceling",
            "Nav2 accepted the cancellation request.",
        )

    def _publish_status(self, state: str, detail: str) -> None:
        """Publish a status message to /hrai/navigation/status."""
        self.status_pub.publish(
            String(
                data=json.dumps(
                    {
                        "state": state,
                        "detail": detail,
                    },
                    sort_keys=True,
                )
            )
        )

    def _publish_wait_once(self, state: str, detail: str) -> None:
        """Publish a status message only once for a given state and detail."""
        key = f"{state}:{detail}"

        if self.last_wait_state == key:
            return

        self.last_wait_state = key
        self.get_logger().info(detail)
        self._publish_status(state, detail)

    def _normalise_goal(self, source_goal: PoseStamped) -> Tuple[Optional[PoseStamped], Optional[str]]:
        """Validate and normalise a PoseStamped goal."""
        goal = copy.deepcopy(source_goal)

        if not goal.header.frame_id:
            goal.header.frame_id = self.map_frame

        if goal.header.frame_id != self.map_frame:
            return None, (
                f"Goal frame must be '{self.map_frame}', "
                f"got '{goal.header.frame_id}'."
            )

        values = (
            goal.pose.position.x,
            goal.pose.position.y,
            goal.pose.position.z,
            goal.pose.orientation.x,
            goal.pose.orientation.y,
            goal.pose.orientation.z,
            goal.pose.orientation.w,
        )

        if not all(math.isfinite(value) for value in values):
            return None, (
                "Goal contains a non-finite position "
                "or quaternion."
            )

        norm = math.sqrt(
            goal.pose.orientation.x ** 2
            + goal.pose.orientation.y ** 2
            + goal.pose.orientation.z ** 2
            + goal.pose.orientation.w ** 2
        )

        if norm < 1e-8:
            return None, (
                "Goal orientation quaternion has zero norm."
            )

        goal.pose.orientation.x /= norm
        goal.pose.orientation.y /= norm
        goal.pose.orientation.z /= norm
        goal.pose.orientation.w /= norm

        return goal, None

    def _on_global_costmap(self, message: OccupancyGrid) -> None:
        """Store the latest Nav2 global costmap."""
        self.latest_global_costmap = message

    def _world_to_costmap_cell(
        self,
        world_x: float,
        world_y: float,
    ) -> Optional[Tuple[int, int]]:
        """Convert a map-frame point to a global-costmap cell."""
        costmap = self.latest_global_costmap

        if costmap is None:
            return None

        info = costmap.info

        if info.resolution <= 0.0 or info.width == 0 or info.height == 0:
            return None

        origin = info.origin
        quaternion = origin.orientation
        origin_yaw = math.atan2(
            2.0 * (
                quaternion.w * quaternion.z
                + quaternion.x * quaternion.y
            ),
            1.0 - 2.0 * (
                quaternion.y * quaternion.y
                + quaternion.z * quaternion.z
            ),
        )

        dx = world_x - origin.position.x
        dy = world_y - origin.position.y
        cosine = math.cos(origin_yaw)
        sine = math.sin(origin_yaw)

        local_x = cosine * dx + sine * dy
        local_y = -sine * dx + cosine * dy

        cell_x = int(math.floor(local_x / info.resolution))
        cell_y = int(math.floor(local_y / info.resolution))

        if (
            cell_x < 0
            or cell_y < 0
            or cell_x >= info.width
            or cell_y >= info.height
        ):
            return None

        return cell_x, cell_y

    def _candidate_cost(self, goal_x: float, goal_y: float) -> float:
        """
        Return the worst cost near a candidate.

        math.inf means outside, unknown, occupied or too close
        to an obstacle.
        """
        costmap = self.latest_global_costmap

        if costmap is None:
            return math.inf

        if (
            costmap.header.frame_id
            and costmap.header.frame_id != self.map_frame
        ):
            return math.inf

        centre = self._world_to_costmap_cell(goal_x, goal_y)

        if centre is None:
            return math.inf

        resolution = float(costmap.info.resolution)
        radius_cells = max(
            1,
            int(math.ceil(self.candidate_clearance_radius / resolution)),
        )
        centre_x, centre_y = centre
        worst_cost = 0

        for offset_y in range(-radius_cells, radius_cells + 1):
            for offset_x in range(-radius_cells, radius_cells + 1):
                distance = math.hypot(offset_x, offset_y) * resolution

                if distance > self.candidate_clearance_radius:
                    continue

                cell_x = centre_x + offset_x
                cell_y = centre_y + offset_y

                if (
                    cell_x < 0
                    or cell_y < 0
                    or cell_x >= costmap.info.width
                    or cell_y >= costmap.info.height
                ):
                    return math.inf

                index = cell_y * costmap.info.width + cell_x

                if index < 0 or index >= len(costmap.data):
                    return math.inf

                value = int(costmap.data[index])

                if value < 0 or value >= self.occupancy_threshold:
                    return math.inf

                worst_cost = max(worst_cost, value)

        return float(worst_cost)

    def _compute_standoff_pose(
        self,
        robot_x: float,
        robot_y: float,
        target_x: float,
        target_y: float,
        standoff: float,
    ) -> Tuple[float, float, float]:
        """
        Generate the four cardinal standoff goals around the target,
        reject unsafe ones and choose the most plausible candidate.
        """
        target_to_robot_x = robot_x - target_x
        target_to_robot_y = robot_y - target_y
        robot_target_distance = math.hypot(
            target_to_robot_x,
            target_to_robot_y,
        )

        if robot_target_distance < 1e-6:
            raise ValueError(
                "Target coincides with the robot position."
            )

        if self.latest_global_costmap is None:
            raise ValueError(
                "Global costmap has not been received yet."
            )

        preferred_x = target_to_robot_x / robot_target_distance
        preferred_y = target_to_robot_y / robot_target_distance

        # name, goal_x, goal_y, target-to-candidate direction
        candidates = (
            ("X-", target_x - standoff, target_y, -1.0, 0.0),
            ("X+", target_x + standoff, target_y, 1.0, 0.0),
            ("Y-", target_x, target_y - standoff, 0.0, -1.0),
            ("Y+", target_x, target_y + standoff, 0.0, 1.0),
        )
        valid_candidates = []

        for name, goal_x, goal_y, side_x, side_y in candidates:
            obstacle_cost = self._candidate_cost(goal_x, goal_y)

            if math.isinf(obstacle_cost):
                self.get_logger().info(
                    f"Rejected standoff candidate {name}: "
                    f"goal=({goal_x:.3f}, {goal_y:.3f}) is occupied, "
                    "unknown, outside the costmap or too close "
                    "to an obstacle."
                )
                continue

            travel_distance = math.hypot(
                goal_x - robot_x,
                goal_y - robot_y,
            )

            # +1: side exactly facing the robot; -1: opposite side.
            alignment = side_x * preferred_x + side_y * preferred_y
            side_penalty = 0.75 * (1.0 - alignment)
            obstacle_penalty = 0.02 * obstacle_cost
            score = travel_distance + side_penalty + obstacle_penalty

            # Cardinal candidate + exact target yaw = frontal view,
            # never an oblique final orientation.
            goal_yaw = math.atan2(
                target_y - goal_y,
                target_x - goal_x,
            )

            valid_candidates.append(
                (
                    score,
                    name,
                    goal_x,
                    goal_y,
                    goal_yaw,
                    travel_distance,
                    obstacle_cost,
                    alignment,
                )
            )

            self.get_logger().info(
                f"Standoff candidate {name}: "
                f"goal=({goal_x:.3f}, {goal_y:.3f}), "
                f"travel={travel_distance:.3f} m, "
                f"cost={obstacle_cost:.0f}, "
                f"alignment={alignment:.3f}, score={score:.3f}."
            )

        if not valid_candidates:
            raise ValueError(
                "No collision-free perpendicular standoff was found "
                f"at {standoff:.2f} m from the target."
            )

        valid_candidates.sort(key=lambda candidate: candidate[0])
        (
            best_score,
            best_name,
            goal_x,
            goal_y,
            goal_yaw,
            travel_distance,
            obstacle_cost,
            alignment,
        ) = valid_candidates[0]

        self.get_logger().info(
            "Selected perpendicular standoff: "
            f"candidate={best_name}, "
            f"target=({target_x:.3f}, {target_y:.3f}), "
            f"goal=({goal_x:.3f}, {goal_y:.3f}), "
            f"yaw={goal_yaw:.3f}, travel={travel_distance:.3f} m, "
            f"cost={obstacle_cost:.0f}, alignment={alignment:.3f}, "
            f"score={best_score:.3f}."
        )

        return goal_x, goal_y, goal_yaw

    def _apply_directional_standoff(
        self,
        target_goal: PoseStamped,
    ) -> Tuple[Optional[PoseStamped], Optional[str]]:
        """
        Convert the target centroid into a perpendicular,
        obstacle-aware approach pose.
        """
        try:
            transform = self.tf_buffer.lookup_transform(
                self.map_frame,
                self.base_frame,
                Time(),
                timeout=Duration(seconds=1.0),
            )
        except Exception as error:
            return None, (
                f"Cannot obtain TF {self.map_frame} <- "
                f"{self.base_frame}: {error}"
            )

        robot_x = float(
            transform.transform.translation.x
        )
        robot_y = float(
            transform.transform.translation.y
        )

        target_x = float(
            target_goal.pose.position.x
        )
        target_y = float(
            target_goal.pose.position.y
        )

        try:
            goal_x, goal_y, goal_yaw = (
                self._compute_standoff_pose(
                    robot_x=robot_x,
                    robot_y=robot_y,
                    target_x=target_x,
                    target_y=target_y,
                    standoff=self.standoff_distance,
                )
            )
        except ValueError as error:
            return None, str(error)

        goal = copy.deepcopy(
            target_goal
        )

        goal.pose.position.x = goal_x
        goal.pose.position.y = goal_y
        goal.pose.position.z = 0.0

        goal.pose.orientation.x = 0.0
        goal.pose.orientation.y = 0.0
        goal.pose.orientation.z = math.sin(
            goal_yaw / 2.0
        )
        goal.pose.orientation.w = math.cos(
            goal_yaw / 2.0
        )

        final_distance = math.hypot(
            target_x - goal_x,
            target_y - goal_y,
        )

        self.get_logger().info(
            "Perpendicular standoff applied: "
            f"robot=({robot_x:.3f}, {robot_y:.3f}), "
            f"target=({target_x:.3f}, {target_y:.3f}), "
            f"goal=({goal_x:.3f}, {goal_y:.3f}), "
            f"distance={final_distance:.3f} m, "
            f"yaw={goal_yaw:.3f} rad."
        )

        return goal, None

    def _on_goal(self, message: PoseStamped) -> None:
        """Handle a new PoseStamped goal from /hrai/navigation/goal."""
        if self.busy or self.pending_goal is not None:
            detail = "A navigation goal is already active."

            self.get_logger().warning(
                f"Navigation goal rejected: {detail}"
            )

            self._publish_status("rejected", detail)
            return

        self.get_logger().info(
            f"Received navigation goal: "
            f"x={message.pose.position.x:.2f}, "
            f"y={message.pose.position.y:.2f}, "
            f"theta={message.pose.orientation.z:.2f}."
        )
        goal, error = self._normalise_goal(message)

        if error is not None:
            self.get_logger().error(
                f"Navigation goal rejected: {error}"
            )
            self._finish(False, "rejected", error)
            return

        goal, standoff_error = (
            self._apply_directional_standoff(goal)
        )

        if standoff_error is not None:
            self.get_logger().error(
                "Navigation goal rejected: "
                f"{standoff_error}"
            )
            self._finish(
                False,
                "rejected",
                standoff_error,
            )
            return

        assert goal is not None
        self.pending_goal = goal

        self._publish_status(
            "queued",
            (
                f"Goal queued at "
                f"x={goal.pose.position.x:.2f}, "
                f"y={goal.pose.position.y:.2f}, "
                f"theta={goal.pose.orientation.z:.2f}"
            ),
        )

        self._try_send_pending_goal()

    def _request_nav2_state(self) -> None:
        """Request the lifecycle state of bt_navigator."""
        if self.nav2_active:
            return

        if not self.lifecycle_client.service_is_ready():
            self._publish_wait_once(
                "waiting_for_nav2",
                "Waiting for /bt_navigator/get_state...",
            )
            return

        if self.lifecycle_request_pending:
            return

        self.lifecycle_request_pending = True

        future = self.lifecycle_client.call_async(
            GetState.Request()
        )

        future.add_done_callback(
            self._on_nav2_lifecycle_state
        )

    def _on_nav2_lifecycle_state(self, future) -> None:
        """Handle the response from bt_navigator's lifecycle state request."""
        self.lifecycle_request_pending = False

        try:
            response = future.result()
        except Exception as error:
            self._publish_wait_once(
                "waiting_for_nav2",
                f"Waiting for bt_navigator state: {error}",
            )
            return

        if (
            response.current_state.id
            != State.PRIMARY_STATE_ACTIVE
        ):
            self._publish_wait_once(
                "waiting_for_nav2",
                "Waiting for bt_navigator to become ACTIVE...",
            )
            return

        self.nav2_active = True
        self.last_wait_state = ""

        self.get_logger().info(
            "bt_navigator is ACTIVE."
        )

        self._publish_status(
            "nav2_ready",
            "bt_navigator is lifecycle ACTIVE.",
        )

        self._try_send_pending_goal()

    def _try_send_pending_goal(self) -> None:
        """Send the pending goal to Nav2 if possible."""
        if (
            self.finished
            or self.busy
            or self.pending_goal is None
        ):
            return

        if (
            self.wait_for_nav2_active
            and not self.nav2_active
        ):
            self._request_nav2_state()
            return

        if not self.nav_client.server_is_ready():
            self._publish_wait_once(
                "waiting_for_nav2",
                "Waiting for Nav2 action server "
                "/navigate_to_pose...",
            )
            return

        self.last_wait_state = ""

        goal_pose = self.pending_goal
        self.pending_goal = None

        goal_pose.header.stamp = (
            self.get_clock().now().to_msg()
        )

        nav_goal = NavigateToPose.Goal()
        nav_goal.pose = goal_pose

        self.active_goal_pub.publish(goal_pose)
        self.busy = True

        self._publish_status(
            "running",
            (
                f"Sending goal "
                f"x={goal_pose.pose.position.x:.2f}, "
                f"y={goal_pose.pose.position.y:.2f}, "
                f"theta={goal_pose.pose.orientation.z:.2f} "
                "to Nav2."
            ),
        )

        self.get_logger().info(
            "Sending navigation goal to Nav2: "
            f"x={goal_pose.pose.position.x:.2f}, "
            f"y={goal_pose.pose.position.y:.2f}, "
            f"theta={goal_pose.pose.orientation.z:.2f}."
        )

        try:
            future = self.nav_client.send_goal_async(
                nav_goal
            )

            future.add_done_callback(
                self._on_goal_response
            )

        except Exception as error:
            self._finish(
                False,
                "failed",
                f"Could not send goal: {error}",
            )

    def _on_goal_response(self, future) -> None:
        """Handle Nav2's response to the goal request."""
        try:
            self.goal_handle = future.result()

        except Exception as error:
            self._finish(
                False,
                "failed",
                f"Could not obtain Nav2 goal response: {error}",
            )
            return

        if not self.goal_handle.accepted:
            self._finish(
                False,
                "rejected",
                "Nav2 rejected the goal.",
            )
            return

        result_future = (
            self.goal_handle.get_result_async()
        )

        result_future.add_done_callback(
            self._on_navigation_result
        )

        if self.cancel_requested:
            self.get_logger().warning(
                "Nav2 accepted the goal after an external stop request. "
                "Canceling it immediately."
            )
            self._request_goal_cancel()
            return

        self._publish_status(
            "accepted",
            "Nav2 accepted the goal.",
        )

        self.get_logger().info(
            "Nav2 accepted the navigation goal."
        )

    def _on_navigation_result(self, future) -> None:
        """Handle the final result of the Nav2 goal."""
        try:
            response = future.result()

        except Exception as error:
            self._finish(
                False,
                "failed",
                f"Could not obtain Nav2 result: {error}",
            )
            return

        if response.status == GoalStatus.STATUS_CANCELED:
            detail = (
                "Navigation canceled by external stop."
                if self.cancel_requested
                else "Navigation goal was canceled."
            )
            self._finish(
                False,
                "canceled",
                detail,
            )
            return

        if response.status == GoalStatus.STATUS_SUCCEEDED:
            if self.cancel_requested:
                self._finish(
                    False,
                    "canceled",
                    "External stop was requested, but Nav2 completed "
                    "before cancellation took effect.",
                )
            else:
                self._finish(
                    True,
                    "succeeded",
                    "Navigation goal reached.",
                )
            return

        self._finish(
            False,
            "failed",
            f"Nav2 finished with action status "
            f"{response.status}.",
        )

    def _finish(self, success: bool, state: str, detail: str) -> None:
        """Handle the completion of a navigation goal, publishing the result and resetting state."""
        self.busy = False
        self.goal_handle = None
        self.cancel_requested = False
        self.cancel_in_progress = False

        self.result_pub.publish(
            Bool(data=success)
        )

        self._publish_status(state, detail)

        if success:
            self.get_logger().info(detail)
        else:
            self.get_logger().error(detail)

        if self.exit_after_result:
            self.exit_code = 0 if success else 1
            self.finished = True


def main(args=None) -> int:
    rclpy.init(args=args)
    node = Nav2GoalBridge()

    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(
                node,
                timeout_sec=0.2,
            )

        return node.exit_code

    except KeyboardInterrupt:
        return 130

    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()

if __name__ == "__main__":
    sys.exit(main())