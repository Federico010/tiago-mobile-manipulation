#!/usr/bin/env python3
"""
Base TIAGo bringup.

Starts only:
- Gazebo
- robot description and ROS/Gazebo bridge
- TIAGo spawn
- ros2_control controllers
- MoveIt
- PlayMotion2
- arm home motion

It does NOT start SLAM, AMCL, Nav2, perception, audio or mission nodes.
"""

import os
from glob import glob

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
    TimerAction,
)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def after_success(step_name, next_actions):
    """Continue the startup chain only if the previous process succeeded."""

    def callback(event, context):
        if event.returncode == 0:
            if isinstance(next_actions, (list, tuple)):
                return list(next_actions)

            return [next_actions]

        return [
            LogInfo(
                msg=(
                    f"[tiago] {step_name} failed "
                    f"(exit code {event.returncode}). Startup stopped."
                )
            )
        ]

    return callback


def generate_launch_description():
    tiago_share = get_package_share_directory("tiago")

    # --------------------------------------------------------------
    # Spawn configuration
    # --------------------------------------------------------------
    spawn_config_path = os.path.join(
        tiago_share,
        "config",
        "tiago_spawn.yaml",
    )

    with open(spawn_config_path, "r", encoding="utf-8") as stream:
        spawn_config = yaml.safe_load(stream) or {}

    spawn = spawn_config.get("spawn", {})

    robot_x = str(spawn.get("x", 0.0))
    robot_y = str(spawn.get("y", 0.0))
    robot_z = str(spawn.get("z", 0.0))
    robot_yaw = str(spawn.get("yaw", 0.0))

    world_path = os.path.join(
        tiago_share,
        "worlds",
        "lab.sdf",
    )

    # --------------------------------------------------------------
    # Gazebo resources
    # --------------------------------------------------------------
    resource_paths = [
        os.path.join(tiago_share, "models"),
        os.path.join(tiago_share, "models", "objects"),
        os.path.join(tiago_share, "models", "tiago"),
        *glob("/root/tiago_public_ws/install/*/share"),
    ]

    gz_resource_path = ":".join(
        resource_paths
        + [os.environ.get("GZ_SIM_RESOURCE_PATH", "")]
    )

    ign_resource_path = ":".join(
        resource_paths
        + [os.environ.get("IGN_GAZEBO_RESOURCE_PATH", "")]
    )

    gz_plugin_path = ":".join(
        [
            os.environ.get("GZ_SIM_SYSTEM_PLUGIN_PATH", ""),
            os.path.join(
                "/opt/ros",
                os.environ.get("ROS_DISTRO", "humble"),
                "lib",
            ),
        ]
    )

    # --------------------------------------------------------------
    # External package resources
    # --------------------------------------------------------------
    robot_state_publisher_launch = os.path.join(
        get_package_share_directory("tiago_description"),
        "launch",
        "robot_state_publisher.launch.py",
    )

    gz_bridge_yaml = os.path.join(
        get_package_share_directory("tiago_gazebo"),
        "config",
        "tiago_gz_bridge.yaml",
    )

    move_group_launch = os.path.join(
        get_package_share_directory("tiago_moveit_config"),
        "launch",
        "move_group.launch.py",
    )

    play_motion2_launch = os.path.join(
        get_package_share_directory("tiago_bringup"),
        "launch",
        "tiago_play_motion2.launch.py",
    )

    tiago_controllers_dir = os.path.join(
        get_package_share_directory(
            "tiago_controller_configuration"
        ),
        "config",
    )

    pmb2_controllers_dir = os.path.join(
        get_package_share_directory(
            "pmb2_controller_configuration"
        ),
        "config",
    )

    joint_state_broadcaster_yaml = os.path.join(
        tiago_controllers_dir,
        "joint_state_broadcaster.yaml",
    )

    arm_controller_yaml = os.path.join(
        tiago_controllers_dir,
        "arm_controller.yaml",
    )

    torso_controller_yaml = os.path.join(
        tiago_controllers_dir,
        "torso_controller.yaml",
    )

    head_controller_yaml = os.path.join(
        tiago_controllers_dir,
        "head_controller.yaml",
    )

    gripper_controller_yaml = os.path.join(
        tiago_share,
        "config",
        "gripper_controller.yaml",
    )

    mobile_base_controller_yaml = os.path.join(
        pmb2_controllers_dir,
        "mobile_base_controller_public_sim.yaml",
    )

    # --------------------------------------------------------------
    # Arguments and environment
    # --------------------------------------------------------------
    declare_robot_name = DeclareLaunchArgument(
        "robot_name",
        default_value="tiago",
        description="Name of the TIAGo model in Gazebo.",
    )

    environment = [
        SetEnvironmentVariable(
            name="RMW_IMPLEMENTATION",
            value="rmw_cyclonedds_cpp",
        ),
        SetEnvironmentVariable(
            name="ROS2CLI_DISABLE_DAEMON",
            value="1",
        ),
        SetEnvironmentVariable(
            name="GZ_SIM_RESOURCE_PATH",
            value=gz_resource_path,
        ),
        SetEnvironmentVariable(
            name="IGN_GAZEBO_RESOURCE_PATH",
            value=ign_resource_path,
        ),
        SetEnvironmentVariable(
            name="GZ_SIM_SYSTEM_PLUGIN_PATH",
            value=gz_plugin_path,
        ),
    ]

    # --------------------------------------------------------------
    # Simulation and robot
    # --------------------------------------------------------------
    gazebo = ExecuteProcess(
        cmd=[
            "ign",
            "gazebo",
            "-r",
            world_path,
        ],
        output="screen",
    )

    robot_state_publisher = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            robot_state_publisher_launch
        ),
        launch_arguments={
            "use_sim_time": "True",
            "gazebo_version": "gazebo",
        }.items(),
    )

    bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        name="bridge_ros_gz",
        output="screen",
        parameters=[
            {
                "config_file": gz_bridge_yaml,
                "use_sim_time": True,
            }
        ],
    )

    spawn_tiago = Node(
        package="ros_gz_sim",
        executable="create",
        output="screen",
        arguments=[
            "-model",
            LaunchConfiguration("robot_name"),
            "-topic",
            "robot_description",
            "-x",
            robot_x,
            "-y",
            robot_y,
            "-z",
            robot_z,
            "-Y",
            robot_yaw,
        ],
    )

    delayed_spawn_tiago = TimerAction(
        period=5.0,
        actions=[spawn_tiago],
    )

    depth_cleaner_node = Node(
        package="tiago",
        executable="depth_cleaner",
        name="depth_cleaner_node",
        output="screen",
        parameters=[
            {
                "input_topic": "/head_front_camera/depth/image_raw",
                "output_topic": "/head_front_camera/depth/image_clean",
                "min_depth": 0.3,
                "max_depth": 8.0,
            }
        ],
    )

    # --------------------------------------------------------------
    # ros2_control
    # --------------------------------------------------------------
    wait_for_controller_manager = ExecuteProcess(
        cmd=[
            "bash",
            "-lc",
            (
                "until ros2 service list | "
                "grep -qx '/controller_manager/list_controllers'; "
                "do sleep 0.5; done"
            ),
        ],
        output="screen",
    )

    joint_state_broadcaster = Node(
        package="controller_manager",
        executable="spawner",
        output="screen",
        arguments=[
            "joint_state_broadcaster",
            "--controller-manager",
            "/controller_manager",
            "--param-file",
            joint_state_broadcaster_yaml,
        ],
    )

    mobile_base_controller = Node(
        package="controller_manager",
        executable="spawner",
        output="screen",
        arguments=[
            "mobile_base_controller",
            "--controller-manager",
            "/controller_manager",
            "--param-file",
            mobile_base_controller_yaml,
        ],
    )

    arm_controller = Node(
        package="controller_manager",
        executable="spawner",
        output="screen",
        arguments=[
            "arm_controller",
            "--controller-manager",
            "/controller_manager",
            "--param-file",
            arm_controller_yaml,
        ],
    )

    torso_controller = Node(
        package="controller_manager",
        executable="spawner",
        output="screen",
        arguments=[
            "torso_controller",
            "--controller-manager",
            "/controller_manager",
            "--param-file",
            torso_controller_yaml,
        ],
    )

    head_controller = Node(
        package="controller_manager",
        executable="spawner",
        output="screen",
        arguments=[
            "head_controller",
            "--controller-manager",
            "/controller_manager",
            "--param-file",
            head_controller_yaml,
        ],
    )

    gripper_controller = Node(
        package="controller_manager",
        executable="spawner",
        output="screen",
        arguments=[
            "gripper_controller",
            "--controller-manager",
            "/controller_manager",
            "--controller-type",
            "joint_trajectory_controller/JointTrajectoryController",
            "--param-file",
            gripper_controller_yaml,
        ],
    )

    # --------------------------------------------------------------
    # Manipulation
    # --------------------------------------------------------------
    move_group = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(move_group_launch),
        launch_arguments={
            "base_type": "pmb2",
            "arm_type": "tiago-arm",
            "end_effector": "pal-gripper",
            "ft_sensor": "schunk-ft",
            "wrist_model": "wrist-2017",
            "camera_model": "orbbec-astra",
            "laser_model": "sick-571",
            "use_sim_time": "True",
            "use_sensor_manager": "False",
        }.items(),
    )

    play_motion2 = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(play_motion2_launch),
        launch_arguments={
            "arm_type": "tiago-arm",
            "end_effector": "pal-gripper",
            "ft_sensor": "schunk-ft",
            "use_sim_time": "True",
        }.items(),
    )

    home_arm = ExecuteProcess(
        cmd=[
            "bash",
            "-lc",
            (
                "until ros2 action list | grep -qx '/play_motion2'; "
                "do sleep 0.5; done; "
                "ros2 action send_goal --feedback "
                "/play_motion2 "
                "play_motion2_msgs/action/PlayMotion2 "
                "'{motion_name: home, skip_planning: true}'"
            ),
        ],
        output="screen",
    )

    # --------------------------------------------------------------
    # Ordered startup
    # --------------------------------------------------------------
    start_controller_wait = RegisterEventHandler(
        OnProcessExit(
            target_action=spawn_tiago,
            on_exit=after_success(
                "TIAGo spawn",
                wait_for_controller_manager,
            ),
        )
    )

    start_joint_state_broadcaster = RegisterEventHandler(
        OnProcessExit(
            target_action=wait_for_controller_manager,
            on_exit=after_success(
                "controller manager wait",
                joint_state_broadcaster,
            ),
        )
    )

    start_mobile_base_controller = RegisterEventHandler(
        OnProcessExit(
            target_action=joint_state_broadcaster,
            on_exit=after_success(
                "joint_state_broadcaster startup",
                mobile_base_controller,
            ),
        )
    )

    start_arm_controller = RegisterEventHandler(
        OnProcessExit(
            target_action=mobile_base_controller,
            on_exit=after_success(
                "mobile_base_controller startup",
                arm_controller,
            ),
        )
    )

    start_torso_controller = RegisterEventHandler(
        OnProcessExit(
            target_action=arm_controller,
            on_exit=after_success(
                "arm_controller startup",
                torso_controller,
            ),
        )
    )

    start_head_controller = RegisterEventHandler(
        OnProcessExit(
            target_action=torso_controller,
            on_exit=after_success(
                "torso_controller startup",
                head_controller,
            ),
        )
    )

    start_gripper_controller = RegisterEventHandler(
        OnProcessExit(
            target_action=head_controller,
            on_exit=after_success(
                "head_controller startup",
                gripper_controller,
            ),
        )
    )

    start_manipulation = RegisterEventHandler(
        OnProcessExit(
            target_action=gripper_controller,
            on_exit=after_success(
                "gripper_controller startup",
                [
                    LogInfo(
                        msg=(
                            "[tiago] Controllers ready. "
                            "Starting MoveIt and PlayMotion2."
                        )
                    ),
                    move_group,
                    play_motion2,
                    home_arm,
                ],
            ),
        )
    )

    return LaunchDescription(
        [
            declare_robot_name,
            *environment,
            gazebo,
            robot_state_publisher,
            bridge,
            delayed_spawn_tiago,
            depth_cleaner_node,
            start_controller_wait,
            start_joint_state_broadcaster,
            start_mobile_base_controller,
            start_arm_controller,
            start_torso_controller,
            start_head_controller,
            start_gripper_controller,
            start_manipulation,
        ]
    )