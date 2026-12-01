from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            "base_frame",
            default_value="fr3_link0",
            description="Reference frame for the saved TCP pose.",
        ),
        DeclareLaunchArgument(
            "link_frame",
            default_value="fr3_hand_tcp",
            description="Robot link frame whose pose is saved.",
        ),
        DeclareLaunchArgument(
            "output_path",
            default_value="/ros2_ws/captured_poses/corrected_grasp_pose.json",
            description="Path for the corrected PoseStamped JSON file.",
        ),
        DeclareLaunchArgument(
            "timeout_seconds",
            default_value="10.0",
            description="Seconds to wait for the TF transform.",
        ),
        Node(
            package="mtc_fr3_ros2",
            executable="save_current_pose",
            output="screen",
            parameters=[{
                "base_frame": LaunchConfiguration("base_frame"),
                "link_frame": LaunchConfiguration("link_frame"),
                "output_path": LaunchConfiguration("output_path"),
                "timeout_seconds": LaunchConfiguration("timeout_seconds"),
            }],
        ),
    ])