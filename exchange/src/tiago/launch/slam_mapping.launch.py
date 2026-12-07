import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, SetEnvironmentVariable, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource

from launch_ros.actions import Node


def generate_launch_description():
    tiago_share = get_package_share_directory("tiago")

    tiago_launch = os.path.join(
        tiago_share,
        "launch",
        "tiago.launch.py",
    )

    slam_params = os.path.join(
        tiago_share,
        "config",
        "slam_params.yaml",
    )

    base_filter_params = os.path.join(
        tiago_share,
        "config",
        "laser_self_filter.yaml",
    )

    simulation = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(tiago_launch),
    )

    # Nodo autonomo: non dipende da laser_filters.
    # /scan_raw -> /scan_filtered, mascherando soltanto la base di TIAGo.
    tiago_base_scan_filter = Node(
        package="tiago",
        executable="tiago_base_scan_filter",
        name="tiago_base_scan_filter",
        output="screen",
        parameters=[base_filter_params],
    )

    slam_toolbox = Node(
        package="slam_toolbox",
        executable="async_slam_toolbox_node",
        name="slam_toolbox",
        output="screen",
        parameters=[slam_params],
    )

    return LaunchDescription(
        [
            SetEnvironmentVariable(
                name="RMW_IMPLEMENTATION",
                value="rmw_cyclonedds_cpp",
            ),
            SetEnvironmentVariable(
                name="ROS2CLI_DISABLE_DAEMON",
                value="1",
            ),
            simulation,

            # Prima TF e /scan_raw; poi il filtro; infine SLAM.
            TimerAction(
                period=3.0,
                actions=[tiago_base_scan_filter],
            ),
            TimerAction(
                period=4.0,
                actions=[slam_toolbox],
            ),
        ]
    )
