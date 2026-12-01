"""Publish the newest saved hand-eye calibration as a static TF.

    ros2 launch safran_vision_ros2 hand_eye_tf.launch.py
    ros2 launch safran_vision_ros2 hand_eye_tf.launch.py file:=/path/to/hand_eye_X.yaml
"""

from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from safran_vision_ros2 import hand_eye_tf
from safran_vision_ros2 import runtime_config as cfg


def _publish(context):
    chosen = LaunchConfiguration("file").perform(context)
    path = Path(chosen) if chosen else hand_eye_tf.latest_calibration(Path(cfg.HAND_EYE_DIR))
    if path is None or not path.is_file():
        return [LogInfo(msg=f"No hand-eye calibration found in {cfg.HAND_EYE_DIR}; camera TF not published.")]
    data = hand_eye_tf.load_calibration(path)
    return [
        LogInfo(msg=f"Publishing hand-eye calibration {path.name}: "
                    f"{data['parent_frame']} -> {data['child_frame']}"),
        Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            name="hand_eye_tf_publisher",
            arguments=hand_eye_tf.static_tf_args(data),
            output="screen",
        ),
    ]


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription([
        DeclareLaunchArgument("file", default_value="",
                              description="Calibration YAML; empty = newest in assets/hand_eye/"),
        OpaqueFunction(function=_publish),
    ])
