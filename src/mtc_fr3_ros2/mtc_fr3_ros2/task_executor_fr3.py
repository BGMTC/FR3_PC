import copy
import time
from typing import List
from importlib import import_module

import mtc_fr3_ros2.task_execution.task_definition as tasks
import rclpy
import rclpy.logging

from action_msgs.msg import GoalStatus
from franka_msgs.action import Grasp, Move
from geometry_msgs.msg import Pose, PoseStamped
# from moveit import MoveItPy
from moveit.core.kinematic_constraints import construct_joint_constraint
from moveit.core.robot_state import RobotState
from moveit.planning import MoveItPy, PlanRequestParameters
from moveit_msgs.msg import MoveItErrorCodes
from mtc_panda_interfaces.srv import SetIO
from mtc_fr3_ros2.task_execution.collision_objects import add_panda_cell
from mtc_fr3_ros2.task_execution.task import *
from mtc_fr3_ros2.task_execution.ultimus_plus import UltimusPlus
from mtc_fr3_ros2.task_execution.utils import max_joint_error, plan_and_execute, tf2_to_homogenous
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.duration import Duration
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState
from tf2_geometry_msgs import do_transform_pose_stamped
from tf2_ros import Buffer, TransformException, TransformListener
from transitions import Machine, State
from visualization_msgs.msg import Marker

#TODO: read through the code top to bottom and correct all the obvious changes 

# Maps MotionTask.planner to a namespace in motion_planning_python_api_tutorial.yaml
PLANNER_NAMESPACES = {
    'ompl': 'ompl_rrtc',
    'pilz': 'pilz_ptp',
    'pilz_ptp': 'pilz_ptp',
    'pilz_lin': 'pilz_lin',
    'chomp': 'chomp_planner',
}
BASE_FRAME = 'fr3_link0'
TCP_FRAME = 'fr3_hand_tcp'
VISION_MARKER_TOPIC = '/vision_pose_server/bracket_marker'
PART_MARKER_TOPIC = '/task_executor/part_marker'
# Released part markers within this distance (m) of a seat pose snap onto it.
SEAT_SNAP_RADIUS = 0.1
# A grasp that ends narrower than this (m, total finger gap) closed on nothing; bracket reads ~5.2 mm.
MIN_GRASP_WIDTH = 0.003
GRIPPER_STATE_TOPIC = '/franka_gripper/joint_states'


class TaskExecutor(Node):

    def __init__(self):
        super().__init__('task_executor')

        # Parameters
        self.declare_parameter('use_fake_hardware', False)
        self.declare_parameter('task_name', '')
        # self.declare_parameter('use_vacuum', False)
        self.declare_parameter('loop_task', False)
        self.declare_parameter('dispenser_ip', '172.16.0.42')
        self.declare_parameter('dispenser_port', 9000)
        self.use_sim = self.get_parameter('use_fake_hardware').get_parameter_value().bool_value
        self.task_name = self.get_parameter('task_name').get_parameter_value().string_value
        # self.use_vacuum = self.get_parameter('use_vacuum').get_parameter_value().bool_value
        self.loop_task = self.get_parameter('loop_task').get_parameter_value().bool_value

        # Instantiate MoveItPy instance and get planning component
        self.max_velocity_scaling_factor = 0.5
        self.max_acceleration_scaling_factor = 0.3
        self.franka = MoveItPy(node_name="task_executor")
        self.franka_arm = self.franka.get_planning_component("fr3_arm")
        self.get_logger().info("MoveItPy instance created")

        self.tf_node = rclpy.create_node('task_executor_tf')
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self.tf_node, spin_thread=True)

        # Detected part marker for RViz: fixed in the world, follows the TCP while grasped.
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.part_marker: Marker | None = None
        self.part_marker_pub = self.create_publisher(Marker, PART_MARKER_TOPIC, latched)
        # On tf_node so it is handled while the main thread is busy executing moves.
        self.tf_node.create_subscription(
            Marker, VISION_MARKER_TOPIC, self.vision_marker_callback, latched
        )
        self.gripper_width: float | None = None
        self.tf_node.create_subscription(
            JointState, GRIPPER_STATE_TOPIC, self.gripper_state_callback, 10
        )

        # Populate planning scene
        cell_tf = tf2_to_homogenous(['0.52326', '0.070703', '0.0', '0.0', '0.0', '-0.38269', '0.923877'])
        self.planning_scene_monitor = self.franka.get_planning_scene_monitor()
        add_panda_cell(self.planning_scene_monitor, cell_tf=cell_tf)
        self.get_logger().info("Planning scene populated")

        # Define state machine
        states = [
            State(name='initializing'),
            State(name='select_task', on_enter=self.select_task_callback),
            State(name='planned_move', on_enter=self.planned_move_callback),
            State(name='servo_move', on_enter=self.servo_move_callback),
            # State(name='toggle_vacuum', on_enter=self.toggle_vacuum_callback),
            State(name='gripper', on_enter=self.gripper_callback),
            State(name='call_service', on_enter=self.call_service_callback),
            State(name='dispense', on_enter=self.dispense_callback),
            State(name='error', on_enter=self.error_callback)
        ]
        transitions = [
            # Trigger                      Source                                            Destination
            ['finish_init',               'initializing',                                   'select_task'],
            ['exec_planned_move',         'select_task',                                    'planned_move'],
            ['exec_servo_move',           'select_task',                                    'servo_move'],
            # ['exec_toggle_vacuum',        'select_task',                                    'toggle_vacuum'],
            ['exec_gripper',              'select_task',                                    'gripper'],
            ['exec_service',              'select_task',                                    'call_service'],
            ['exec_dispense',             'select_task',                                    'dispense'],
            ['complete_move',             ['planned_move', 'servo_move'],                   'select_task'],
            # ['complete_action',           ['toggle_vacuum', 'gripper', 'call_service'],     'select_task'],
            ['complete_action',           ['gripper', 'call_service', 'dispense'],          'select_task'],
            ['enter_error_state',         '*',                                              'error']
        ]
        self.state_machine = Machine(model=self, states=states, transitions=transitions,
                                     initial='initializing', queued=True, auto_transitions=False)

        # Task sequence management
        self.task_sequence = self.load_task()
        self.task_counter = 0
        self.current_task: Task = None
        self.pose_register: dict[str, PoseStamped] = {}
        self.service_client = None
        self.service_client_key = None
        self.service_retry_timer = None
        self.service_retry_count = 0
        self.service_retry_delay_sec = 2.0
        self.pose_source_task_index: int | None = None

        # Adhesive dispenser, only connected when the task uses it
        self.dispenser: UltimusPlus | None = None
        if any(
            isinstance(task, DispenseTask) or (isinstance(task, MotionTask) and task.dispense)
            for task in self.task_sequence or []
        ):
            if self.use_sim:
                self.get_logger().info("Using fake hardware, dispenser triggers will only be logged")
            else:
                self.dispenser = UltimusPlus(
                    self.get_parameter('dispenser_ip').get_parameter_value().string_value,
                    self.get_parameter('dispenser_port').get_parameter_value().integer_value,
                )
                self.dispenser.connect()
                self.get_logger().info(f"Connected to dispenser at {self.dispenser.ip}:{self.dispenser.port}")

        # Create modbus io client to toggle vacuum
        # if self.use_vacuum and not self.use_sim:
        #     self.vacuum_client = self.create_client(SetIO, 'update_io')
        #     while not self.vacuum_client.wait_for_service(timeout_sec=1.0):
        #         self.get_logger().info("Modbus service not available, waiting again...")
        #     self.get_logger().info("Modbus service connected")

        # Gripper interfaces
        self.gripper_close_client = ActionClient(self, Grasp, '/franka_gripper/grasp')
        while not self.gripper_close_client.wait_for_server(1.0):
            self.get_logger().info(f"Waiting for franka_msgs.action.Grasp action server")
        self.gripper_open_client = ActionClient(self, Move, '/franka_gripper/move')
        while not self.gripper_open_client.wait_for_server(1.0):
            self.get_logger().info(f"Waiting for franka_msgs.action.Move action server")

        # Move to ready state
        time.sleep(1)
        self.finish_init()

    def load_task(self) -> List[Task]:
        """Using the 'task_name' parameter, load in the correct task from mtc_franka_task_execution/task_definition.py"""
        try:
            task_sequence = getattr(tasks, self.task_name)
            task_heading_str = [f"Loaded {self.task_name} with {len(task_sequence)} steps:"]
            task_sequence_str = [f"{index + 1}. {task}" for index, task in enumerate(task_sequence)]
            formatted_task_details = '\n   '.join([''] + task_heading_str + task_sequence_str)
            self.get_logger().info(formatted_task_details)
            return task_sequence
        except AttributeError as ex:
            self.get_logger().error(f"Could not find a task called '{self.task_name}' in mtc_franka_task_execution.task")
            self.enter_error_state()

    def select_task_callback(self) -> None:
        """
        Based on the task_counter, selects the next task to be executed and transitions to the appropriate state
        """
        # Return the task counter to 0 if if the sequence has completed
        self.get_logger().info(f"{self.task_sequence = }")
        if self.task_counter >= len(self.task_sequence):
            if self.loop_task:
                self.task_counter = 0
            else:
                self.get_logger().info('Task complete')
                quit()

        # Select the appropriate state for the next task
        if self.task_counter == 0:
            self.clear_part_marker()
        self.current_task = self.task_sequence[self.task_counter]
        if isinstance(self.current_task, MotionTask):
            self.exec_planned_move()
        # elif isinstance(self.current_task, ModbusTask):
        #     self.exec_toggle_vacuum()
        elif isinstance(self.current_task, GripperTask):
            self.exec_gripper()
        elif isinstance(self.current_task, ServiceTask):
            self.exec_service()
        elif isinstance(self.current_task, DispenseTask):
            self.exec_dispense()
        else:
            self.get_logger().error(f"Failed to select to suitable state for task of type'{type(self.current_task)}'")
            self.enter_error_state()

    def planned_move_callback(self) -> None:
        """ 
        Moves from the current robot position to the goal position defined by the current_place_position.
        """
        self.get_logger().info(f"Planner = '{self.current_task.planner}'")
        self.get_logger().info(f"Entered state '{self.state}', task = {self.current_task}")
        if not isinstance(self.current_task, MotionTask):
            self.enter_error_state()
            return

        # Plan and execute move
        self.franka_arm.set_start_state_to_current_state()
        goal_joints = None

        if isinstance(self.current_task, MoveConfiguration):
            self.franka_arm.set_goal_state(configuration_name=self.current_task.goal)
        elif isinstance(self.current_task, MovePose):
            self.franka_arm.set_goal_state(pose_stamped_msg=self.current_task.goal, pose_link="fr3_hand_tcp")
        elif isinstance(self.current_task, MovePoseRegister):
            pose = self.pose_register.get(self.current_task.pose_field)
            if pose is not None:
                self.franka_arm.set_goal_state(pose_stamped_msg=pose, pose_link="fr3_hand_tcp")
            else:
                self.get_logger().error(
                    f"Pose register has no '{self.current_task.pose_field}' pose"
                )
                self.enter_error_state()
                return
        elif isinstance(self.current_task, MoveJoint):
            goal_joints = {f'fr3_joint{i}': q for i, q in enumerate(self.current_task.goal, start=1)}
            robot_state = RobotState(self.franka.get_robot_model())
            robot_state.joint_positions = goal_joints
            joint_constraint = construct_joint_constraint(
                robot_state=robot_state,
                joint_model_group=self.franka.get_robot_model().get_joint_model_group("fr3_arm"),
                tolerance=0.0001
            )
            self.franka_arm.set_goal_state(motion_plan_constraints=[joint_constraint])
        elif isinstance(self.current_task, MoveRelative):
            goal = PoseStamped()
            goal.header.frame_id = BASE_FRAME
            goal.pose = self.franka_arm.get_start_state().get_pose(TCP_FRAME)
            dx, dy, dz = self.current_task.goal
            goal.pose.position.x += dx
            goal.pose.position.y += dy
            goal.pose.position.z += dz
            self.franka_arm.set_goal_state(pose_stamped_msg=goal, pose_link=TCP_FRAME)
        elif isinstance(self.current_task, MoveNull):
            tcp: Pose = self.franka_arm.get_start_state().get_pose('fr3_hand_tcp')
            p, o = tcp.position, tcp.orientation
            joints = self.franka_arm.get_start_state().joint_positions.items()

            self.get_logger().info("-" * 80)
            self.get_logger().info(" ~~~ CURRENT POSITION ~~~ ")
            self.get_logger().info(
                f"[x: {round(p.x, 4)}, y: {round(p.y, 4)}, z: {round(p.z, 4)}, "
                f"rx: {round(o.x, 4)}, ry: {round(o.y, 4)}, rz: {round(o.z, 4)}, rw: {round(o.w, 4)}]"
            )
            self.get_logger().info(f"{ {k: f'{v:.5f}' for k, v in joints} }")
            arm_joints = dict(joints)
            self.get_logger().info(
                "JointTarget(" + ", ".join(f"{arm_joints[f'fr3_joint{index}']:.5f}" for index in range(1, 8)) + ")"
            )
            self.get_logger().info("-" * 80)
            self.task_counter += 1
            self.complete_move()
            return

        # # plan_parameters = PlanRequestParameters(self.franka, self.current_task.planner)
        # plan_parameters = PlanRequestParameters(self.franka)
        # plan_parameters.planner_id = self.current_task.planner 
        # plan_parameters.max_velocity_scaling_factor = self.current_task.vel_scale
        # plan_parameters.max_acceleration_scaling_factor = self.current_task.acc_scale
        # plan_parameters.planning_attempts = 3
        # plan_parameters.planning_time = 3.0
        # success = plan_and_execute(
        #     self.franka, self.franka_arm, self.get_logger(), single_plan_parameters=plan_parameters)


        # def configure_planning(planning_component, task):
        #     planning_component.set_max_velocity_scaling_factor(task.vel_scale)
        #     planning_component.set_max_acceleration_scaling_factor(task.acc_scale)

        #     # planner selection (depends on your MoveIt config)
        #     if hasattr(planning_component, "set_planner_id"):
        #         planning_component.set_planner_id(task.planner)

        namespace = PLANNER_NAMESPACES.get(self.current_task.planner)
        if namespace is None:
            self.get_logger().error(f"Unknown planner '{self.current_task.planner}'")
            self.enter_error_state()
            return
        plan_parameters = PlanRequestParameters(self.franka, namespace)
        plan_parameters.max_velocity_scaling_factor = self.current_task.vel_scale
        plan_parameters.max_acceleration_scaling_factor = self.current_task.acc_scale
        self.get_logger().info(
            f"Planning with {plan_parameters.planning_pipeline}/{plan_parameters.planner_id}, "
            f"vel={plan_parameters.max_velocity_scaling_factor}, acc={plan_parameters.max_acceleration_scaling_factor}"
        )

        if isinstance(self.current_task, MoveRelativePath):
            success, planning_error_code = self.relative_path_move(plan_parameters)
        else:
            success, planning_error_code = plan_and_execute(
                self.franka,
                self.franka_arm,
                self.get_logger(),
                plan_parameters=plan_parameters,
                goal_joints=goal_joints,
                goal_tolerance=1e-4,
                sleep_time=0.1,
                return_error_code=True,
                before_execute=self.trigger_dispenser if self.current_task.dispense else None,
            )

        if success and goal_joints is not None:
            time.sleep(0.5)  # let joint_states settle before reading the final position
            self.franka_arm.set_start_state_to_current_state()
            actual = self.franka_arm.get_start_state().joint_positions
            joint, error = max_joint_error(actual, goal_joints)
            self.get_logger().info(f"Reached position max error: {error:.2e} rad ({joint})")
            self.get_logger().info(
                "Actual JointTarget(" + ", ".join(f"{actual[name]:.7f}" for name in goal_joints) + ")"
            )


        # Progress to next state
        if success:
            self.task_counter += 1
            self.complete_move()
        else:
            self.get_logger().error("move failed")
            if (
                isinstance(self.current_task, MovePoseRegister)
                and planning_error_code is not None
                and planning_error_code.val == MoveItErrorCodes.GOAL_STATE_INVALID
            ):
                self.schedule_pose_refresh_retry(
                    "vision-derived pose produced GOAL_STATE_INVALID"
                )
            else:
                self.enter_error_state()

    def relative_path_move(self, plan_parameters: PlanRequestParameters):
        """
        Plans each offset of a MoveRelativePath from the previous segment's end, then executes them as one trajectory
        """
        start_state = self.franka_arm.get_start_state()
        state = start_state
        trajectory = None
        combined = None
        for dx, dy, dz in self.current_task.goal:
            self.franka_arm.set_start_state(robot_state=state)
            goal = PoseStamped()
            goal.header.frame_id = BASE_FRAME
            goal.pose = state.get_pose(TCP_FRAME)
            goal.pose.position.x += dx
            goal.pose.position.y += dy
            goal.pose.position.z += dz
            self.franka_arm.set_goal_state(pose_stamped_msg=goal, pose_link=TCP_FRAME)
            plan_result = self.franka_arm.plan(single_plan_parameters=plan_parameters)
            if not plan_result:
                error_code = getattr(plan_result, 'error_code', None)
                self.get_logger().error(f"Path segment ({dx}, {dy}, {dz}) failed to plan: {error_code}")
                return False, error_code

            segment = plan_result.trajectory.get_robot_trajectory_msg()
            if combined is None:
                trajectory, combined = plan_result.trajectory, segment
            else:
                last = combined.joint_trajectory.points[-1].time_from_start
                offset_ns = last.sec * 1_000_000_000 + last.nanosec
                # Skip the first point: it duplicates the previous segment's final point.
                for point in segment.joint_trajectory.points[1:]:
                    t = point.time_from_start
                    point.time_from_start = Duration(
                        nanoseconds=offset_ns + t.sec * 1_000_000_000 + t.nanosec
                    ).to_msg()
                    combined.joint_trajectory.points.append(point)
            state = plan_result.trajectory[len(plan_result.trajectory) - 1]
            state.update()

        trajectory.set_robot_trajectory_msg(start_state, combined)
        if self.current_task.dispense and not self.trigger_dispenser():
            return False, None
        self.get_logger().info(
            f"Executing {len(self.current_task.goal)}-segment path ({trajectory.duration:.2f} s, {len(trajectory)} points)"
        )
        status = self.franka.execute(trajectory, controllers=[])
        if not status:
            self.get_logger().error(f"Execution failed with status {status.status}")
            return False, None
        return True, None

    def servo_move_callback(self) -> None:
        """
        Performs visual servoing to better align the gripper before performing the pick/place action
        """
        time.sleep(0.1)
        current_step = self.task_sequence[self.task_counter]
        self.get_logger().info(f"Entered state '{self.state}', {current_step = }")
        self.servo.start_teleop()
        finish_time = time.time() + 0
        while time.time() < finish_time:
            self.servo.publish_command()
        self.servo.stop_teleop()
        time.sleep(0.1)
        self.finish_servo_move()

    # def toggle_vacuum_callback(self) -> None:
    #     """
    #     Activates or deactivates the vacuum according to the task target
    #     """
    #     self.get_logger().info(f"Entered state '{self.state}'")
    #     if not isinstance(self.current_task, ModbusTask):
    #         self.enter_error_state()
    #         return
    #     
    #     # if not self.use_vacuum:
    #     #     self.get_logger().error(f"Attempted to execute vacuum/modbus task while {self.use_vacuum = }"')
    #     #     self.enter_error_state()
    #     elif self.use_sim:
    #         self.get_logger().info(f"Using fakehardware, skipping modbus service call")
    #         pass
    #     else:
    #         req = SetIO.Request()
    #         req.data = list(self.current_task)
    #         self.vacuum_client.call_async(req)
    #
    #     time.sleep(1)
    #     self.task_counter += 1
    #     self.complete_action()

    def dispense_callback(self) -> None:
        """
        Triggers one timed adhesive shot. Returns immediately so the next motion runs while dispensing.
        """
        self.get_logger().info(f"Entered state '{self.state}'")
        if not self.trigger_dispenser():
            self.enter_error_state()
            return
        self.task_counter += 1
        self.complete_action()

    def trigger_dispenser(self) -> bool:
        if self.dispenser is None:
            self.get_logger().info("Fake hardware: skipping dispenser trigger")
            return True
        try:
            self.dispenser.trigger()
        except (OSError, RuntimeError) as error:
            self.get_logger().error(f"Dispenser trigger failed: {error}")
            return False
        self.get_logger().info("Dispenser triggered")
        return True

    def gripper_callback(self) -> None:
        """
        Handles gripper tasks. Will use the 'Grasp' action if effort is specified, otherwise 'Move' is called
        """
        self.get_logger().info(f"Entered state '{self.state}'")
        if not isinstance(self.current_task, GripperTask):
            self.get_logger().error(f"Invalid task type '{type(self.current_task)}', expected ServiceTask")
            self.enter_error_state()
            return

        if self.current_task.effort:  
            goal_msg = Grasp.Goal()
            goal_msg.width = self.current_task.width
            goal_msg.speed = self.current_task.speed
            goal_msg.force = self.current_task.effort
            goal_msg.epsilon.inner = 0.001
            goal_msg.epsilon.outer = 0.08
            self.get_logger().info("Sending gripper grasp goal")
            future = self.gripper_close_client.send_goal_async(goal_msg)

        else:
            goal_msg = Move.Goal()
            goal_msg.width = self.current_task.width
            goal_msg.speed = self.current_task.speed
            self.get_logger().info("Sending gripper move goal")
            future = self.gripper_open_client.send_goal_async(goal_msg)

        future.add_done_callback(self.gripper_goal_response_callback)

    def gripper_goal_response_callback(self, future) -> None:
        try:
            goal_handle = future.result()
            if not goal_handle.accepted:
                self.get_logger().error("Gripper action goal was rejected")
                self.enter_error_state()
                return
            result_future = goal_handle.get_result_async()
            result_future.add_done_callback(self.gripper_result_callback)
        except Exception as error:
            self.get_logger().error(f"Gripper action failed: {error}")
            self.enter_error_state()

    def gripper_result_callback(self, future) -> None:
        try:
            result = future.result()
            if result.status != GoalStatus.STATUS_SUCCEEDED:
                self.get_logger().error(
                    f"Gripper action finished with status {result.status}"
                )
                self.enter_error_state()
                return
            if self.current_task.effort:
                time.sleep(0.2)  # let gripper joint_states catch up with the final width
                width = self.gripper_width
                if width is not None:
                    self.get_logger().info(f"Grasp closed at width {width * 1000:.1f} mm")
                if width is not None and width < MIN_GRASP_WIDTH:
                    self.restart_after_failed_pick(width)
                    return
                self.reanchor_part_marker(TCP_FRAME)
            else:
                self.reanchor_part_marker(BASE_FRAME)
                self.snap_part_marker_to_seat()
            self.task_counter += 1
            self.complete_action()
        except Exception as error:
            self.get_logger().error(f"Could not read gripper action result: {error}")
            self.enter_error_state()

    def gripper_state_callback(self, msg: JointState) -> None:
        self.gripper_width = sum(
            p for name, p in zip(msg.name, msg.position) if 'finger_joint' in name
        )

    def restart_after_failed_pick(self, width: float) -> None:
        self.get_logger().warning(
            f"Pick failed: gripper closed to {width * 1000:.1f} mm, nothing grasped. "
            "Restarting task from step 1."
        )
        self.pose_register.clear()
        self.task_counter = 0
        self.complete_action()

    def vision_marker_callback(self, msg: Marker) -> None:
        # Ignore stale latched markers from earlier runs; the robot has moved since.
        if getattr(self, 'state', None) != 'call_service':
            return
        marker = self.transform_marker(msg, BASE_FRAME)
        if marker is not None:
            marker.ns = 'grasped_part'
            # Match the real (blue) bracket.
            marker.color.r, marker.color.g, marker.color.b, marker.color.a = 0.1, 0.35, 0.9, 0.8
            self.part_marker = marker
            self.part_marker_pub.publish(marker)

    def clear_part_marker(self) -> None:
        self.part_marker = None
        clear = Marker()
        clear.header.frame_id = BASE_FRAME
        clear.action = Marker.DELETEALL
        self.part_marker_pub.publish(clear)

    def reanchor_part_marker(self, target_frame: str) -> None:
        """Re-express the part marker in target_frame at its current world pose."""
        if self.part_marker is None or self.part_marker.header.frame_id == target_frame:
            return
        marker = self.transform_marker(self.part_marker, target_frame)
        if marker is not None:
            self.part_marker = marker
            self.part_marker_pub.publish(marker)

    def snap_part_marker_to_seat(self) -> None:
        """Move a released part marker onto the nearest taught seat pose, if one is close."""
        seats = getattr(tasks, 'part_seat_poses', [])
        if not seats or self.part_marker is None or self.part_marker.header.frame_id != BASE_FRAME:
            return
        m = self.part_marker.pose.position

        def distance(seat: PoseStamped) -> float:
            p = seat.pose.position
            return ((p.x - m.x) ** 2 + (p.y - m.y) ** 2 + (p.z - m.z) ** 2) ** 0.5

        nearest = min(seats, key=distance)
        if distance(nearest) >= SEAT_SNAP_RADIUS:
            return
        marker = copy.deepcopy(self.part_marker)
        marker.pose = copy.deepcopy(nearest.pose)
        self.part_marker = marker
        self.part_marker_pub.publish(marker)

    def transform_marker(self, msg: Marker, target_frame: str) -> Marker | None:
        try:
            transform = self.tf_buffer.lookup_transform(
                target_frame, msg.header.frame_id, rclpy.time.Time()
            )
        except TransformException as error:
            self.get_logger().warning(f"Part marker not moved to '{target_frame}': {error}")
            return None
        marker = copy.deepcopy(msg)
        pose = PoseStamped(header=msg.header, pose=msg.pose)
        marker.pose = do_transform_pose_stamped(pose, transform).pose
        marker.header.frame_id = target_frame
        marker.header.stamp = rclpy.time.Time().to_msg()
        marker.frame_locked = target_frame == TCP_FRAME
        return marker

    def call_service_callback(self) -> None:
        """
        A generic callback for calling services
        """
        self.get_logger().info(f"Entered state '{self.state}'")
        if not isinstance(self.current_task, ServiceTask):
            self.get_logger().error(f"Invalid task type '{type(self.current_task)}', expected ServiceTask")
            self.enter_error_state()
            return
        
        # Dynamically import the service type
        try:
            pkg, subpkg, srv_type_name = self.current_task.type.split('/')
            assert(subpkg == 'srv')
            srv_module = import_module(f"{pkg}.{subpkg}")
            srv_type = getattr(srv_module, srv_type_name)
        except ValueError:
            self.get_logger().error(f"Failed to parse and import {self.current_task.type = }")
            self.enter_error_state()
            return
        except ModuleNotFoundError:
            self.get_logger().error(f"Could not find module '{pkg}/{subpkg}'")
            self.enter_error_state()
            return
        except AttributeError:
            self.get_logger().error(f"Could not find service type '{srv_type}' in module '{pkg}/{subpkg}'")
            self.enter_error_state()
            return
        
        # Reuse a client across retries; replace it if the next service task differs.
        client_key = (self.current_task.type, self.current_task.name)
        if self.service_client_key != client_key:
            if self.service_client is not None:
                self.destroy_client(self.service_client)
            self.service_client = self.create_client(srv_type, self.current_task.name)
            self.service_client_key = client_key
        while not self.service_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info(f"{self.current_task.name} service not available, waiting again...")
        self.get_logger().info(f"Successfully created '{self.current_task.name}' client")

        # Populate request
        req = srv_type.Request()
        for field, data in self.current_task.request_data.items():
            if hasattr(req, field):
                field_type = type(getattr(req, field))
                if isinstance(data, field_type):
                    setattr(req, field, data)
                else:
                    self.get_logger().warning(f"Type mismatch: Field '{field}' expects type '{field_type.__name__}', but received type '{type(data).__name__}'")
                    self.enter_error_state()
                    return
            else:
                self.get_logger().warning(f"Request does not have a field '{field}'")
                self.enter_error_state()
                return    
        self.get_logger().info(f"Request populated successfully with data: {self.current_task.request_data}, calling")

        # Call the service asynchronously
        future = self.service_client.call_async(req)
        future.add_done_callback(self.service_response_callback)

    def service_response_callback(self, future):
        try:
            response = future.result()
            self.get_logger().info(f"Service response received: {response}")

            if hasattr(response, 'success') and not response.success:
                status = getattr(response, 'status', 'unspecified failure')
                self.schedule_service_retry(f"vision service returned success=False: {status}")
                return

            transforms = {}
            pose_register = {}
            for field_name in response.get_fields_and_field_types():
                field_value = getattr(response, field_name)
                if isinstance(field_value, PoseStamped):
                    source_frame = field_value.header.frame_id
                    if source_frame == BASE_FRAME:
                        pose_register[field_name] = field_value
                        continue
                    try:
                        transform = transforms.get(source_frame)
                        if transform is None:
                            transform = self.tf_buffer.lookup_transform(
                                BASE_FRAME,
                                source_frame,
                                rclpy.time.Time(),
                                timeout=Duration(seconds=5.0),
                            )
                            transforms[source_frame] = transform
                        pose_register[field_name] = do_transform_pose_stamped(
                            field_value, transform
                        )
                    except TransformException as error:
                        self.get_logger().error(
                            f"Could not transform service pose from '{source_frame}' "
                            f"to '{BASE_FRAME}': {error}"
                        )
                        self.enter_error_state()
                        return

            self.pose_register = pose_register
            self.pose_source_task_index = self.task_counter
            if self.service_retry_count:
                self.get_logger().info(
                    f"Vision service succeeded after {self.service_retry_count} retries"
                )
            self.service_retry_count = 0
            self.task_counter += 1

            self.complete_action()
        except Exception as e:
            self.schedule_service_retry(f"vision service call failed: {e}")

    def schedule_service_retry(self, reason: str) -> None:
        self.service_retry_count += 1
        self.get_logger().warning(
            f"{reason}; retry {self.service_retry_count} "
            f"in {self.service_retry_delay_sec:.1f} seconds"
        )
        if self.service_retry_timer is not None:
            self.service_retry_timer.cancel()
            self.destroy_timer(self.service_retry_timer)
        self.service_retry_timer = self.create_timer(
            self.service_retry_delay_sec,
            self.retry_service_call,
        )

    def retry_service_call(self) -> None:
        timer = self.service_retry_timer
        self.service_retry_timer = None
        if timer is not None:
            timer.cancel()
            self.destroy_timer(timer)
        if self.state == 'call_service':
            self.call_service_callback()

    def schedule_pose_refresh_retry(self, reason: str) -> None:
        if self.pose_source_task_index is None:
            self.get_logger().error("Cannot retry pose planning: no source vision task is recorded")
            self.enter_error_state()
            return

        self.service_retry_count += 1
        self.task_counter = self.pose_source_task_index
        self.pose_register.clear()
        self.get_logger().warning(
            f"{reason}; requesting fresh vision poses in "
            f"{self.service_retry_delay_sec:.1f} seconds"
        )
        self.service_retry_timer = self.create_timer(
            self.service_retry_delay_sec,
            self.retry_pose_refresh,
        )

    def retry_pose_refresh(self) -> None:
        timer = self.service_retry_timer
        self.service_retry_timer = None
        if timer is not None:
            timer.cancel()
            self.destroy_timer(timer)
        if self.state == 'planned_move':
            self.complete_move()

    def error_callback(self) -> None:
        """ 
        # TODO: Handles error states
        """
        self.get_logger().info(f"Entered state '{self.state}'")

    # TODO This might be able to be modified into a generic ActionTask handler?
    # def inspect_request_callback(self) -> None:
    #     self.get_logger().info(f"Entered state '{self.state}'")
    #     time.sleep(1)
        
    #     if self.use_sim:
    #         time.sleep(1)
    #         self.complete_action()
    #     else:
    #         inspect_request = InspectMagnets.Goal()
    #         inspect_request.x1 = self.current_task.x1
    #         inspect_request.y1 = self.current_task.y1
    #         inspect_request.x2 = self.current_task.x2
    #         inspect_request.y2 = self.current_task.y2
    #         future = self.inspect_client.send_goal_async(inspect_request)
    #         future.add_done_callback(self.inspect_response_callback)

    # def inspect_response_callback(self, future) -> None:
    #     goal_handle = future.result()
    #     if not goal_handle.accepted:
    #         self.get_logger().error("Magnet inspect goal rejected")
    #         self.enter_error_state()
    #         return
    #     self.get_logger().info("Magnet inspect goal accepted")
    #     self._get_result_future = goal_handle.get_result_async()
    #     self._get_result_future.add_done_callback(self.inspect_result_callback)

    # def inspect_result_callback(self, future) -> None:
    #     result = future.result().result
    #     self.get_logger().info("Magnet inspect result received")
    #     self.task_counter += 1
    #     self.complete_action()

def main(args=None):
    rclpy.init(args=args)
    task_executor = TaskExecutor()
    rclpy.spin(task_executor)
    if task_executor.dispenser is not None:
        task_executor.dispenser.close()
    task_executor.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

