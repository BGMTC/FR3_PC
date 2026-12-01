from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare

from safran_vision_ros2 import dds_profile


def generate_launch_description():
    dds_profile.apply_default()
    arguments = {
        "camera_namespace": "camera",
        "camera_name": "camera",
        "color_profile": "640x480x30",
        "depth_profile": "640x480x30",
        "pointcloud": "true",
    }
    driver = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare("realsense2_camera"), "launch", "rs_launch.py",
        ])),
        launch_arguments={
            "camera_namespace": LaunchConfiguration("camera_namespace"),
            "camera_name": LaunchConfiguration("camera_name"),
            "rgb_camera.color_profile": LaunchConfiguration("color_profile"),
            "depth_module.depth_profile": LaunchConfiguration("depth_profile"),
            "align_depth.enable": "true",
            "enable_color": "true",
            "enable_depth": "true",
            "pointcloud.enable": LaunchConfiguration("pointcloud"),
        }.items(),
    )
    return LaunchDescription([
        *[DeclareLaunchArgument(name, default_value=value)
          for name, value in arguments.items()],
        driver,
    ])