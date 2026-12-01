import os
from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

from moveit_configs_utils import MoveItConfigsBuilder


def generate_launch_description():
    robot_ip_parameter_name = 'robot_ip'
    use_fake_hardware_parameter_name = 'use_fake_hardware'
    fake_sensor_commands_parameter_name = 'fake_sensor_commands'
    namespace_parameter_name = 'namespace'
    load_gripper_parameter_name = 'load_gripper'
    ee_id_parameter_name = 'ee_id'

    robot_ip = LaunchConfiguration(robot_ip_parameter_name)
    use_fake_hardware = LaunchConfiguration(use_fake_hardware_parameter_name)
    fake_sensor_commands = LaunchConfiguration(fake_sensor_commands_parameter_name)
    namespace = LaunchConfiguration(namespace_parameter_name)
    load_gripper = LaunchConfiguration(load_gripper_parameter_name)
    ee_id = LaunchConfiguration(ee_id_parameter_name)

    robot_arg = DeclareLaunchArgument(
        robot_ip_parameter_name,
        default_value='172.16.0.2',
        description='Hostname or IP address of the robot.')

    namespace_arg = DeclareLaunchArgument(
        namespace_parameter_name,
        default_value='',
        description='Namespace for the robot.'
    )
    load_gripper_arg = DeclareLaunchArgument(
        load_gripper_parameter_name,
        default_value='true',
        description='Whether to load the gripper or not (true or false)'
    )
    ee_id_arg = DeclareLaunchArgument(
        ee_id_parameter_name,
        default_value='franka_hand',
        description='The end-effector id to use. Available options: none, franka_hand, cobot_pump'
    )
    use_fake_hardware_arg = DeclareLaunchArgument(
        use_fake_hardware_parameter_name,
        default_value='false',
        description='Use fake hardware')
    fake_sensor_commands_arg = DeclareLaunchArgument(
        fake_sensor_commands_parameter_name,
        default_value='false',
        description="Fake sensor commands. Only valid when '{}' is true".format(
            use_fake_hardware_parameter_name))

    gripper_launch_file = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([PathJoinSubstitution(
            [FindPackageShare('franka_gripper'), 'launch', 'gripper.launch.py'])]),
        launch_arguments={'robot_ip': robot_ip,
                          use_fake_hardware_parameter_name: use_fake_hardware,
                          'namespace': namespace}.items(),
    )

    # --- MoveIt config, built via MoveItConfigsBuilder instead of manual load_yaml ---
    # package_name points at the package that holds kinematics.yaml / joint limits.
    # robot_description / robot_description_semantic live in different packages
    # (franka_bringup / franka_description), so we override those with absolute paths.
    moveit_config = (
        MoveItConfigsBuilder(robot_name='fr3', package_name='franka_fr3_moveit_config')
        .robot_description(
            file_path=os.path.join(
                get_package_share_directory('franka_bringup'),
                'urdf', 'franka_arm.urdf.xacro'
            ),
            mappings={
                'hand': load_gripper,
                'robot_type': 'fr3',
                'robot_ip': robot_ip,
                'ee_id': ee_id,
                'use_fake_hardware': use_fake_hardware,
                'fake_sensor_commands': fake_sensor_commands,
            },
        )
        .robot_description_semantic(
            file_path=os.path.join(
                get_package_share_directory('franka_description'),
                'robots', 'fr3', 'fr3.srdf.xacro'
            ),
            mappings={
                'hand': load_gripper,
                'ee_id': ee_id,
            },
        )
        .robot_description_kinematics(file_path='config/kinematics.yaml')
        .joint_limits(file_path='config/fr3_joint_limits.yaml')
        .planning_pipelines(pipelines=['ompl'])
        .pilz_cartesian_limits(
                file_path=os.path.join(
                        get_package_share_directory('mtc_fr3_ros2'),
                        'config', 'pilz_cartesian_limits.yaml'
                )
        )
        .trajectory_execution(
            file_path=os.path.join(
                get_package_share_directory('mtc_fr3_ros2'),
                'config', 'fr3_controllers.yaml'
                )
        )
        .moveit_cpp(
            file_path=os.path.join(
                get_package_share_directory('mtc_fr3_ros2'),
                'config', 'motion_planning_python_api_tutorial.yaml'
            )
        )
        .to_moveit_configs()
    )

    moveit_py_node = Node(
        package='mtc_fr3_ros2',
        executable='moveit_py_pc_node',
        output='screen',
        parameters=[moveit_config.to_dict()],
    )

    return LaunchDescription([
        robot_arg,
        namespace_arg,
        load_gripper_arg,
        ee_id_arg,
        use_fake_hardware_arg,
        fake_sensor_commands_arg,
        # gripper_launch_file,
        moveit_py_node,
    ])