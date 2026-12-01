"""Launch the eye-in-hand calibrator (Charuco board, auto-capture when still).

    ros2 launch safran_vision_ros2 hand_eye.launch.py
    ros2 launch safran_vision_ros2 hand_eye.launch.py auto_capture:=false
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

ARGS = {
    "robot_base_frame": ("fr3_link0", str),
    "robot_effector_frame": ("fr3_hand", str),
    "camera_link_frame": ("camera_link", str),
    "joint_states_topic": ("/joint_states", str),
    "auto_capture": ("true", bool),
    "publish_result": ("true", bool),
    "still_time_s": ("1.0", float),
    "min_rotation_deg": ("10.0", float),
    "squares_x": ("9", int),
    "squares_y": ("7", int),
    "square_length_m": ("0.025", float),
    "marker_length_m": ("0.018", float),
    "aruco_dictionary": ("DICT_4X4_100", str),
}


def generate_launch_description() -> LaunchDescription:
    args = [DeclareLaunchArgument(k, default_value=v) for k, (v, _t) in ARGS.items()]
    params = {k: ParameterValue(LaunchConfiguration(k), value_type=t) for k, (_v, t) in ARGS.items()}
    node = Node(
        package="safran_vision_ros2",
        executable="hand_eye_calibrator",
        name="hand_eye_calibrator",
        output="screen",
        parameters=[params],
    )
    return LaunchDescription(args + [node])
