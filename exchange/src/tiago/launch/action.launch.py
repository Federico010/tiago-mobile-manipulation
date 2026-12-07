#!/usr/bin/env python3
"""Start the action-planning pipeline."""

from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import SetEnvironmentVariable


def generate_launch_description():

    set_rmw_implementation = SetEnvironmentVariable(
        name="RMW_IMPLEMENTATION",
        value="rmw_cyclonedds_cpp",
    )

    set_ros2cli_disable_daemon = SetEnvironmentVariable(
        name="ROS2CLI_DISABLE_DAEMON",
        value="1",
    )

    return LaunchDescription(
        [
            set_rmw_implementation,
            set_ros2cli_disable_daemon,
            
            Node(
                package="tiago",
                executable="controller",
                name="controller",
                output="screen",
            ),
            Node(
                package="tiago",
                executable="vlm",
                name="vlm",
                output="screen",
            ),
            Node(
                package="tiago",
                executable="action_router",
                name="action_router",
                output="screen",
            ),
            Node(
                package="tiago",
                executable="nav2_goal_bridge",
                name="nav2_goal_bridge",
                output="screen",
            ),
            Node(
                package="tiago",
                executable="grasp_bridge",
                name="grasp_bridge",
                output="screen",
            ),
            Node(
                package="tiago",
                executable="graph",
                name="graph",
                output="screen",
            ),
            Node(
                package="tiago",
                executable="dsql",
                name="dsql",
                output="screen",
            )
        ]
    )