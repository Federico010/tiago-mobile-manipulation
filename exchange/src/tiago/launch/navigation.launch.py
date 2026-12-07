#!/usr/bin/env python3
"""
Navigation and localization launch.

Includes tiago.launch.py, which already starts:
- Gazebo
- robot_state_publisher
- ROS/Gazebo bridge
- TIAGo spawn
- ros2_control controllers
- MoveIt
- PlayMotion2
- home motion

This launch starts only:
- map_server
- AMCL
- Nav2
- RViz

RViz is launched exactly as it was in the previous plan.launch.py:
together with the Nav2 stack, using mapping.rviz.
"""

import os

import yaml

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
    LogInfo,
    RegisterEventHandler,
    SetEnvironmentVariable,
)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    tiago_share = get_package_share_directory("tiago")

    # --------------------------------------------------------------
    # Static map loaded by Nav2
    # --------------------------------------------------------------
    map_name = "lab_navigation"

    source_maps_dir = os.environ.get(
        "HRAI_MAPS_DIR",
        "/root/exchange/exchange/src/tiago/maps",
    )

    map_source_yaml = os.path.join(
        source_maps_dir,
        f"{map_name}.yaml",
    )

    if not os.path.isfile(map_source_yaml):
        raise FileNotFoundError(
            f"Nav2 map not found: {map_source_yaml}"
        )

    with open(map_source_yaml, "r", encoding="utf-8") as stream:
        map_metadata = yaml.safe_load(stream) or {}

    map_image = map_metadata.get("image")

    if not map_image:
        raise ValueError(
            f"Missing 'image' field in {map_source_yaml}"
        )

    if not os.path.isabs(map_image):
        map_metadata["image"] = os.path.join(
            source_maps_dir,
            map_image,
        )

    resolved_map_yaml = "/tmp/hrai_nav2_map.yaml"

    with open(resolved_map_yaml, "w", encoding="utf-8") as stream:
        yaml.safe_dump(
            map_metadata,
            stream,
            sort_keys=False,
        )

    # --------------------------------------------------------------
    # AMCL initial pose
    # --------------------------------------------------------------
    spawn_config_path = os.path.join(
        tiago_share,
        "config",
        "tiago_spawn.yaml",
    )

    with open(spawn_config_path, "r", encoding="utf-8") as stream:
        spawn_config = yaml.safe_load(stream) or {}

    amcl_initial_pose = spawn_config.get(
        "amcl_initial_pose",
        {},
    )

    initial_pose_x = float(
        amcl_initial_pose.get("x", 0.0)
    )
    initial_pose_y = float(
        amcl_initial_pose.get("y", 0.0)
    )
    initial_pose_yaw = float(
        amcl_initial_pose.get("yaw", 0.0)
    )

    # --------------------------------------------------------------
    # Configuration files
    # --------------------------------------------------------------
    nav_params = os.path.join(
        tiago_share,
        "config",
        "nav2_params_scan_raw.yaml",
    )

    rviz_config = os.path.join(
        tiago_share,
        "rviz",
        "mapping.rviz",
    )

    tiago_launch = os.path.join(
        tiago_share,
        "launch",
        "tiago.launch.py",
    )

    # --------------------------------------------------------------
    # Arguments and ROS environment
    # --------------------------------------------------------------
    declare_robot_name = DeclareLaunchArgument(
        "robot_name",
        default_value="tiago",
        description="Name of the TIAGo model in Gazebo.",
    )

    set_rmw_implementation = SetEnvironmentVariable(
        name="RMW_IMPLEMENTATION",
        value="rmw_cyclonedds_cpp",
    )

    set_ros2cli_disable_daemon = SetEnvironmentVariable(
        name="ROS2CLI_DISABLE_DAEMON",
        value="1",
    )

    # --------------------------------------------------------------
    # Base robot bringup.
    # --------------------------------------------------------------
    tiago_bringup = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(tiago_launch),
        launch_arguments={
            "robot_name": LaunchConfiguration("robot_name"),
        }.items(),
    )

    # --------------------------------------------------------------
    # Nav2 remappings
    # --------------------------------------------------------------
    nav_odom_remappings = [
        ("odom", "/mobile_base_controller/odom"),
        ("/odom", "/mobile_base_controller/odom"),
    ]

    nav_cmd_remappings = [
        ("cmd_vel", "/hrai/nav/cmd_vel_raw"),
        ("/cmd_vel", "/hrai/nav/cmd_vel_raw"),
    ]

    # --------------------------------------------------------------
    # Localization
    # --------------------------------------------------------------
    map_server = Node(
        package="nav2_map_server",
        executable="map_server",
        name="map_server",
        output="screen",
        parameters=[
            nav_params,
            {
                "yaml_filename": resolved_map_yaml,
                "use_sim_time": True,
            },
        ],
    )

    amcl = Node(
        package="nav2_amcl",
        executable="amcl",
        name="amcl",
        output="screen",
        parameters=[
            nav_params,
            {
                "use_sim_time": True,
                "set_initial_pose": True,
                "initial_pose.x": initial_pose_x,
                "initial_pose.y": initial_pose_y,
                "initial_pose.z": 0.0,
                "initial_pose.yaw": initial_pose_yaw,
            },
        ],
    )

    localization_lifecycle_manager = Node(
        package="nav2_lifecycle_manager",
        executable="lifecycle_manager",
        name="lifecycle_manager_localization",
        output="screen",
        parameters=[
            {
                "use_sim_time": True,
                "autostart": True,
                "node_names": [
                    "map_server",
                    "amcl",
                ],
            }
        ],
    )

    # --------------------------------------------------------------
    # Nav2
    # --------------------------------------------------------------
    controller_server = Node(
        package="nav2_controller",
        executable="controller_server",
        name="controller_server",
        output="screen",
        parameters=[
            nav_params,
            {"use_sim_time": True},
        ],
        remappings=nav_odom_remappings + nav_cmd_remappings,
    )

    smoother_server = Node(
        package="nav2_smoother",
        executable="smoother_server",
        name="smoother_server",
        output="screen",
        parameters=[
            nav_params,
            {"use_sim_time": True},
        ],
        remappings=nav_odom_remappings,
    )

    planner_server = Node(
        package="nav2_planner",
        executable="planner_server",
        name="planner_server",
        output="screen",
        parameters=[
            nav_params,
            {"use_sim_time": True},
        ],
        remappings=nav_odom_remappings,
    )

    behavior_server = Node(
        package="nav2_behaviors",
        executable="behavior_server",
        name="behavior_server",
        output="screen",
        parameters=[
            nav_params,
            {"use_sim_time": True},
        ],
        remappings=nav_odom_remappings + nav_cmd_remappings,
    )

    bt_navigator = Node(
        package="nav2_bt_navigator",
        executable="bt_navigator",
        name="bt_navigator",
        output="screen",
        parameters=[
            nav_params,
            {"use_sim_time": True},
        ],
        remappings=nav_odom_remappings,
    )

    waypoint_follower = Node(
        package="nav2_waypoint_follower",
        executable="waypoint_follower",
        name="waypoint_follower",
        output="screen",
        parameters=[
            nav_params,
            {"use_sim_time": True},
        ],
        remappings=nav_odom_remappings,
    )

    velocity_smoother = Node(
        package="nav2_velocity_smoother",
        executable="velocity_smoother",
        name="velocity_smoother",
        output="screen",
        parameters=[
            nav_params,
            {"use_sim_time": True},
        ],
        remappings=nav_odom_remappings + [
            ("cmd_vel", "/hrai/nav/cmd_vel_raw"),
            (
                "cmd_vel_smoothed",
                "/mobile_base_controller/cmd_vel_unstamped",
            ),
        ],
    )

    navigation_lifecycle_manager = Node(
        package="nav2_lifecycle_manager",
        executable="lifecycle_manager",
        name="lifecycle_manager_navigation",
        output="screen",
        parameters=[
            {
                "use_sim_time": True,
                "autostart": True,
                "node_names": [
                    "controller_server",
                    "smoother_server",
                    "planner_server",
                    "behavior_server",
                    "bt_navigator",
                    "waypoint_follower",
                    "velocity_smoother",
                ],
            }
        ],
    )

    # --------------------------------------------------------------
    # RViz: same configuration and launch style as before.
    # --------------------------------------------------------------
    rviz = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        arguments=[
            "-d",
            rviz_config,
        ],
        parameters=[
            {"use_sim_time": True}
        ],
        output="screen",
    )

    # --------------------------------------------------------------
    # tiago.launch.py owns the controller startup chain.
    # /play_motion2 appears only after that base stack is ready.
    # Once it exists, start Nav2 and RViz together as before.
    # --------------------------------------------------------------
    wait_for_tiago_base_stack = ExecuteProcess(
        cmd=[
            "bash",
            "-lc",
            (
                "until ros2 action list | grep -qx '/play_motion2'; "
                "do sleep 0.5; done"
            ),
        ],
        output="screen",
    )

    start_navigation_stack = RegisterEventHandler(
        OnProcessExit(
            target_action=wait_for_tiago_base_stack,
            on_exit=[
                LogInfo(
                    msg=(
                        "TIAGo base stack ready. Starting Nav2 and RViz."
                    )
                ),
                map_server,
                amcl,
                localization_lifecycle_manager,
                controller_server,
                smoother_server,
                planner_server,
                behavior_server,
                bt_navigator,
                waypoint_follower,
                velocity_smoother,
                navigation_lifecycle_manager,
                rviz,
            ],
        )
    )

    return LaunchDescription(
        [
            declare_robot_name,
            set_rmw_implementation,
            set_ros2cli_disable_daemon,
            tiago_bringup,
            wait_for_tiago_base_stack,
            start_navigation_stack,
        ]
    )