"""Plan camera-derived grasp poses with MoveItPy."""

import time

# generic ros libraries
import rclpy
from rclpy.duration import Duration
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.logging import get_logger
from geometry_msgs.msg import PoseStamped
from tf2_geometry_msgs import do_transform_pose_stamped
from tf2_ros import Buffer, TransformException, TransformListener

# moveit python library
from moveit.core.robot_state import RobotState
from moveit.planning import (
    MoveItPy,
    MultiPipelinePlanRequestParameters,
)


BASE_FRAME = "fr3_link0"
VISION_TOPICS = {
    "pregrasp_pose": "/vision_pose_server/pregrasp_pose",
    "grasp_pose": "/vision_pose_server/grasp_pose",
    "bracket_pose": "/vision_pose_server/bracket_pose",
}


def wait_for_vision_poses(node, timeout_s=10.0):
    """Return the latest latched PoseStamped from each vision topic."""
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    poses = {}
    for name, topic in VISION_TOPICS.items():
        node.create_subscription(
            PoseStamped, topic, lambda msg, key=name: poses.__setitem__(key, msg), latched
        )
    deadline = time.time() + timeout_s
    while len(poses) < len(VISION_TOPICS) and time.time() < deadline:
        time.sleep(0.05)
    return poses


def freeze_pose_goals_in_base(tf_buffer, sequence):
    """Convert all pose goals to the base frame before the sequence moves."""
    transforms = {}
    frozen_sequence = []
    for step in sequence:
        frozen_step = step.copy()
        if step["type"] == "pose":
            pose = step["pose"]
            source_frame = pose.header.frame_id
            if source_frame != BASE_FRAME:
                if source_frame not in transforms:
                    transforms[source_frame] = tf_buffer.lookup_transform(
                        BASE_FRAME,
                        source_frame,
                        rclpy.time.Time(),
                        timeout=Duration(seconds=5.0),
                    )
                pose = do_transform_pose_stamped(pose, transforms[source_frame])
            frozen_step["pose"] = pose
        frozen_sequence.append(frozen_step)
    return frozen_sequence

def plan_and_execute(
    robot,
    planning_component,
    logger,
    single_plan_parameters=None,
    multi_plan_parameters=None,
    sleep_time=0.0,
):
    """Helper function to plan and execute a motion."""
    # plan to goal
    logger.info("Planning trajectory")
    if multi_plan_parameters is not None:
        plan_result = planning_component.plan(
            multi_plan_parameters=multi_plan_parameters
        )
    elif single_plan_parameters is not None:
        plan_result = planning_component.plan(
            single_plan_parameters=single_plan_parameters
        )
    else:
        logger.info(f"Sleep time {sleep_time}")
        time.sleep(sleep_time)
        plan_result = planning_component.plan()

    # execute the plan
    if plan_result:
        logger.info(f"plan result: {plan_result}")
        logger.info(f"Planner ID: {plan_result.planner_id}")


        logger.info("Executing plan")
        robot_trajectory = plan_result.trajectory
        robot.execute(robot_trajectory, controllers=[])
    else:
        logger.error("Planning failed")

    logger.info(f"Sleep time {sleep_time}")
    time.sleep(sleep_time)


def main():

    ###################################################################
    # MoveItPy Setup
    ###################################################################
    rclpy.init()
    logger = get_logger("moveit_py.pose_goal")
    # logger.info("waiting for 30 seconds")
    # time.sleep(30)

    # instantiate MoveItPy instance and get planning component
    franka = MoveItPy(node_name="moveit_py")
    franka_arm = franka.get_planning_component("fr3_arm")
    logger.info("MoveItPy instance created")
    # convenience reference to the robot model used below
    robot_model = franka.get_robot_model()
    tf_node = rclpy.create_node("vision_pose_snapshot")
    tf_buffer = Buffer()
    tf_listener = TransformListener(tf_buffer, tf_node, spin_thread=True)

    # ###########################################################################
    # # Plan 1 - set states with predefined string
    # ###########################################################################

    # # set plan start state using predefined state
    # franka_arm.set_start_state(configuration_name="ready")

    # # set pose goal using predefined state
    # franka_arm.set_goal_state(configuration_name="Mid")

    # # plan to goal
    # plan_and_execute(franka, franka_arm, logger, sleep_time=3.0)

    ###########################################################################
    # Plan 1.2 - set states with predefined string and goes back...
    ###########################################################################

    # set plan start state using predefined state
    # franka_arm.set_start_state(configuration_name="Mid")
    # set plan start state to current state
    # franka_arm.set_start_state_to_current_state()

    # The old direct calls to named states are commented out so the
    # sequence below is the single canonical place to change goals.
    # To reinstate a single named-state call uncomment one of these:
    # franka_arm.set_goal_state(configuration_name="ready")
    # plan_and_execute(franka, franka_arm, logger, sleep_time=0.1)
    # franka_arm.set_goal_state(configuration_name="Mid")
    # plan_and_execute(franka, franka_arm, logger, sleep_time=0.0001)

        ###########################################################################
    # Plan 3 - set goal state with PoseStamped message
    ###########################################################################

    # set plan start state to current state
    # franka_arm.set_start_state_to_current_state()

    # set pose goal with PoseStamped message




    # franka_arm.set_goal_state(pose_stamped_msg=pose_goal, pose_link="fr3_link8")

    # plan to goal
    # plan_and_execute(franka, franka_arm, logger, sleep_time=3.0)

    # ------------------------------------------------------------------
    # Simple sequence example (minimal change)
    # - Shows how to call named states and a pose in sequence.
    # - To call a named state in code: `franka_arm.set_goal_state(configuration_name="ready")`
    # - To add a new named state: edit
    #   src/franka_description/robots/common/group_definition.xacro and add a
    #   `<group_state name="YOUR_NAME" group="fr3_arm">` with joint values.
    # ------------------------------------------------------------------

    # reuse the previously created `pose_goal` as one step in the sequence
    # Example joint values you can edit here (instead of changing the xacro):
    capture_pose = {
        # captured from `/joint_states` (omitting gripper joints)
        "fr3_joint1": 1.327052116394043,
        "fr3_joint2": -0.17129991948604584,
        "fr3_joint3": -0.681800901889801,
        "fr3_joint4": -1.8987122774124146,
        "fr3_joint5": -0.1145409345626831,
        "fr3_joint6": 1.7762380838394165,
        "fr3_joint7": 0.753194272518158,
    }
        
    # Latest poses published by vision_pose_server (latched topics).
    vision_poses = wait_for_vision_poses(tf_node)
    missing = set(VISION_TOPICS) - set(vision_poses)
    if missing:
        logger.error(f"No vision poses received for: {sorted(missing)}")
        tf_listener.unregister()
        tf_node.destroy_node()
        rclpy.shutdown()
        return
    pregrasp_pose = vision_poses["pregrasp_pose"]
    grasp_pose = vision_poses["grasp_pose"]
    bracket_pose = vision_poses["bracket_pose"]

    # ---------------------- Additional goal types ----------------------
    # RobotState example (editable here): create a RobotState and randomize
    robot_state_example = RobotState(robot_model)
    # useful when you want a full RobotState as a target (random here for demo)
    robot_state_example.set_to_random_positions()

    # Constraints example (joint constraints). We construct a joint constraint
    # from a RobotState. Import helper locally to keep top-level imports minimal.
    from moveit.core.kinematic_constraints import construct_joint_constraint

    # prepare a robot_state with desired joint values for the constraint
    constraint_state = RobotState(robot_model)
    constraint_state.joint_positions = {
        "fr3_joint1": 0.0,
        "fr3_joint2": -0.5,
        "fr3_joint3": 0.0,
        "fr3_joint4": -1.0,
        "fr3_joint5": 0.0,
        "fr3_joint6": 0.5,
        "fr3_joint7": 0.2,
    }
    joint_constraint = construct_joint_constraint(
        robot_state=constraint_state,
        joint_model_group=robot_model.get_joint_model_group("fr3_arm"),
    )

    # Multi-pipeline example: try multiple planners (tweak names for your setup)
    multi_pipeline_plan_request_params = MultiPipelinePlanRequestParameters(
        franka, ["ompl", "pilz_lin", "chomp_planner"]
    )
    # -------------------------------------------------------------------

    pose_goal = PoseStamped()
    pose_goal.header.frame_id = "fr3_link0"
    pose_goal.pose.orientation.x = 0.037
    pose_goal.pose.orientation.y = -0.035
    pose_goal.pose.orientation.z = 0.737
    pose_goal.pose.orientation.w = 0.674
    pose_goal.pose.position.x = -0.1789
    pose_goal.pose.position.y = 0.0736
    pose_goal.pose.position.z = 0.6748

    # Paste vision poses above, then freely reorder these steps. Keep
    # `freeze_pose_goals` immediately after the pose where vision ran: all
    # following camera-frame goals are converted to the base frame at that point.
    sequence = [
        # {"type": "named", "name": "ready"},
        {"type": "joints", "values": capture_pose},
        {"type": "freeze_pose_goals"},
        {"type": "pose", "pose": pregrasp_pose},
        # # {"type": "pose", "pose": bracket_pose},
        {"type": "pose", "pose": grasp_pose},
        {"type": "pose", "pose": pregrasp_pose},
        # {"type": "pose", "pose": pose_goal},

        # Optional examples below — uncomment any entry to enable that goal type
        # {"type": "robot_state", "state": robot_state_example},
        # {"type": "constraints", "constraints": [joint_constraint]},
        # {"type": "multi", "params": multi_pipeline_plan_request_params},
    ]

    for step_index, step in enumerate(sequence):
        if step["type"] == "freeze_pose_goals":
            try:
                sequence[step_index + 1:] = freeze_pose_goals_in_base(
                    tf_buffer, sequence[step_index + 1:]
                )
            except TransformException as error:
                logger.error(
                    f"Could not freeze vision pose goals in {BASE_FRAME}: {error}"
                )
                break
            logger.info(f"Frozen following pose goals in {BASE_FRAME}")
            continue

        # always start planning from the current robot state
        franka_arm.set_start_state_to_current_state()

        if step["type"] == "named":
            logger.info(f"Setting named goal: {step['name']}")
            franka_arm.set_goal_state(configuration_name=step["name"])
        elif step["type"] == "joints":
            logger.info("Setting joint-value goal from sequence (editable in this file)")
            # create a RobotState and assign joint positions for the group
            robot_model = franka.get_robot_model()
            robot_state = RobotState(robot_model)
            robot_state.joint_positions = step["values"]
            franka_arm.set_goal_state(robot_state=robot_state)
        elif step["type"] == "robot_state":
            logger.info("Setting full RobotState goal from sequence")
            franka_arm.set_goal_state(robot_state=step["state"])
        elif step["type"] == "constraints":
            logger.info("Setting motion-plan constraints goal from sequence")
            franka_arm.set_goal_state(motion_plan_constraints=step["constraints"])
        elif step["type"] == "multi":
            logger.info("Planning using multiple pipelines (multi-plan)")
            # for multi-pipeline planning we still need to set a goal; here we
            # reuse the named state 'ready' as an example — change as needed.
            franka_arm.set_goal_state(configuration_name="ready")
            plan_and_execute(
                franka,
                franka_arm,
                logger,
                multi_plan_parameters=step["params"],
                sleep_time=1.0,
            )
            # continue to next sequence item
            continue
        elif step["type"] == "pose":
            franka_arm.set_goal_state(pose_stamped_msg=step["pose"], pose_link="fr3_hand_tcp")

        # Plan and execute once for each sequence entry.
        plan_and_execute(
            franka,
            franka_arm,
            logger,
            sleep_time=1.0,
        )

    tf_listener.unregister()
    tf_node.destroy_node()
    rclpy.shutdown()

