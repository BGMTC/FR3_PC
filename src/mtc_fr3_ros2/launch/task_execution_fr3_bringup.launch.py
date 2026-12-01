import os
from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

from moveit_configs_utils import MoveItConfigsBuilder

#TODO: gripper isnt lauinching, is the gripper launch file actually launching


def generate_launch_description():
    
    robot_ip_parameter_name = 'robot_ip'
    use_fake_hardware_parameter_name = 'use_fake_hardware'
    fake_sensor_commands_parameter_name = 'fake_sensor_commands'
    namespace_parameter_name = 'namespace'
    load_gripper_parameter_name = 'load_gripper'
    ee_id_parameter_name = 'ee_id'
    task_name_parameter_name = 'task_name'
    loop_task_parameter_name = 'loop_task'

    robot_ip = LaunchConfiguration(robot_ip_parameter_name)
    use_fake_hardware = LaunchConfiguration(use_fake_hardware_parameter_name)
    fake_sensor_commands = LaunchConfiguration(fake_sensor_commands_parameter_name)
    namespace = LaunchConfiguration(namespace_parameter_name)
    load_gripper = LaunchConfiguration(load_gripper_parameter_name)
    ee_id = LaunchConfiguration(ee_id_parameter_name)
    task_name = LaunchConfiguration(task_name_parameter_name)
    loop_task = LaunchConfiguration(loop_task_parameter_name)

        
    task_name_arg = DeclareLaunchArgument(
        task_name_parameter_name,
        default_value='None',
        description='Name of the main task executable.'
    )

    loop_task_arg = DeclareLaunchArgument(
        loop_task_parameter_name,
        default_value='False',
        description='Toggle looping the task'
    )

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

    # The NUC's joint_state_publisher listens on fr3_gripper/joint_states, so RViz fingers need this.
    gripper_joint_state_relay = Node(
        package='topic_tools',
        executable='relay',
        name='gripper_joint_state_relay',
        arguments=['/franka_gripper/joint_states', '/fr3_gripper/joint_states'],
        output='screen',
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

    # moveit_py_node = Node(
    #     package='mtc_fr3_ros2',
    #     executable='moveit_py_pc_node',
    #     output='screen',
    #     parameters=[moveit_config.to_dict()],
    # )

    task_executor = Node(
        name='task_executor',
        package='mtc_fr3_ros2',
        executable='task_executor_fr3',
        output='both',
        parameters=[
            moveit_config.to_dict(), 
            {'task_name': task_name},
            {'loop_task': loop_task},
            {'use_fake_hardware': use_fake_hardware},
            # robot_description,
            # robot_description_semantic,
            # kinematics_yaml,
            # ompl_planning_pipeline_config,
            # trajectory_execution,
            # moveit_controllers,
            # planning_scene_monitor_parameters,      
            # {'task_name': task_name},
            # {'loop_task': loop_task},
            # {'use_vacuum': use_vacuum},
        ],
    )

    delayed_task_executor = TimerAction(
        period=5.0,
        actions=[task_executor]
    )

    return LaunchDescription([
        robot_arg,
        namespace_arg,
        load_gripper_arg,
        ee_id_arg,
        use_fake_hardware_arg,
        fake_sensor_commands_arg,
        gripper_launch_file,
        gripper_joint_state_relay,
        task_name_arg,
        loop_task_arg,
        # moveit_py_node,
        delayed_task_executor,
    ])