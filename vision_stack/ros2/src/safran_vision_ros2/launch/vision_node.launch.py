"""Launch the vision_pose_server node.

The RealSense driver is started if its node is not already running, then the
newest hand-eye calibration (``assets/hand_eye/``) is published as a static TF
(``publish_hand_eye:=false`` to skip, ``hand_eye_file:=...`` to pick one).
Asset paths default to the bundled ``vision_stack/assets/`` folder (see
``runtime_config``); override any
parameter on the command line, e.g.::

    ros2 launch safran_vision_ros2 vision_node.launch.py \
        templates_root:=/some/other/templates \
        depth_topic:=/camera/camera/aligned_depth_to_color/image_raw
"""

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, GroupAction, IncludeLaunchDescription, LogInfo, OpaqueFunction,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

from safran_vision_ros2 import dds_profile
from safran_vision_ros2 import runtime_config as cfg


def _camera_exists(camera_node: str) -> bool:
    import os

    import rclpy
    from rcl_interfaces.srv import GetParameters
    from rclpy.context import Context

    ros_context = Context()
    probe = None
    try:
        rclpy.init(args=[], context=ros_context)
        probe = rclpy.create_node(f"vision_camera_probe_{os.getpid()}", context=ros_context)
        client = probe.create_client(GetParameters, f"{camera_node}/get_parameters")
        if client.wait_for_service(timeout_sec=2.0):
            return True
        return camera_node in {
            f"{namespace.rstrip('/')}/{name}"
            for name, namespace in probe.get_node_names_and_namespaces()
        }
    finally:
        if probe is not None:
            probe.destroy_node()
        if ros_context.ok():
            ros_context.shutdown()


def _start_camera_if_missing(context):
    camera_node = "/" + LaunchConfiguration("camera_node").perform(context).strip("/")
    namespace, name = camera_node.rsplit("/", 1)
    if not name:
        raise ValueError("camera_node must name a camera node, for example /camera/camera")
    if _camera_exists(camera_node):
        return [LogInfo(msg=f"Reusing RealSense camera node '{camera_node}'.")]
    return [
        LogInfo(msg=f"Starting RealSense camera node '{camera_node}'."),
        GroupAction(actions=[IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution([
                FindPackageShare("safran_vision_ros2"), "launch", "camera.launch.py",
            ])),
            launch_arguments={
                "camera_namespace": namespace.lstrip("/"),
                "camera_name": name,
            }.items(),
        )]),
    ]


def generate_launch_description() -> LaunchDescription:
    dds_profile.apply_default()
    args = [
        DeclareLaunchArgument("auto_start_camera", default_value="true"),
        DeclareLaunchArgument("publish_hand_eye", default_value="true"),
        DeclareLaunchArgument("hand_eye_file", default_value=""),
        DeclareLaunchArgument("color_topic", default_value=cfg.COLOR_TOPIC),
        DeclareLaunchArgument(
            "depth_topic",
            default_value=cfg.DEPTH_TOPIC,
        ),
        DeclareLaunchArgument(
            "camera_info_topic", default_value=cfg.CAMERA_INFO_TOPIC
        ),
        DeclareLaunchArgument("service_name", default_value=cfg.SERVICE_NAME),
        DeclareLaunchArgument("templates_root", default_value=cfg.TEMPLATES_ROOT),
        DeclareLaunchArgument(
            "grasp_config_path", default_value=cfg.GRASP_CONFIG_PATH
        ),
        DeclareLaunchArgument("stl_roots", default_value=cfg.STL_ROOTS),
        DeclareLaunchArgument("debug_dir", default_value=cfg.DEBUG_DIR),
        DeclareLaunchArgument("camera_node", default_value=cfg.CAMERA_NODE),
        DeclareLaunchArgument(
            "camera_settle_s", default_value=str(cfg.CAMERA_SETTLE_S)
        ),
        DeclareLaunchArgument(
            "default_exposure", default_value=str(cfg.DEFAULT_EXPOSURE)
        ),
        DeclareLaunchArgument(
            "default_white_balance", default_value=str(cfg.DEFAULT_WHITE_BALANCE)
        ),
    ]

    node = Node(
        package="safran_vision_ros2",
        executable="vision_pose_server",
        name="vision_pose_server",
        output="screen",
        parameters=[
            {
                "color_topic": LaunchConfiguration("color_topic"),
                "depth_topic": LaunchConfiguration("depth_topic"),
                "camera_info_topic": LaunchConfiguration("camera_info_topic"),
                "service_name": LaunchConfiguration("service_name"),
                "templates_root": LaunchConfiguration("templates_root"),
                "grasp_config_path": LaunchConfiguration("grasp_config_path"),
                "stl_roots": LaunchConfiguration("stl_roots"),
                "debug_dir": LaunchConfiguration("debug_dir"),
                "camera_node": LaunchConfiguration("camera_node"),
                "camera_settle_s": ParameterValue(
                    LaunchConfiguration("camera_settle_s"), value_type=float
                ),
                "default_exposure": ParameterValue(
                    LaunchConfiguration("default_exposure"), value_type=float
                ),
                "default_white_balance": ParameterValue(
                    LaunchConfiguration("default_white_balance"), value_type=float
                ),
            }
        ],
    )

    camera = OpaqueFunction(
        function=_start_camera_if_missing,
        condition=IfCondition(LaunchConfiguration("auto_start_camera")),
    )
    hand_eye = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare("safran_vision_ros2"), "launch", "hand_eye_tf.launch.py",
        ])),
        launch_arguments={"file": LaunchConfiguration("hand_eye_file")}.items(),
        condition=IfCondition(LaunchConfiguration("publish_hand_eye")),
    )
    return LaunchDescription(args + [camera, hand_eye, node])
