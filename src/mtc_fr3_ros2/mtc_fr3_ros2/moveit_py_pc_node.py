"""
A script to outline the fundamentals of the moveit_py motion planning API.
"""

import time

# generic ros libraries
import rclpy
from rclpy.logging import get_logger

# moveit python library
from moveit.core.robot_state import RobotState
from moveit.planning import (
    MoveItPy,
    MultiPipelinePlanRequestParameters,
)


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
    franka_arm.set_start_state_to_current_state()

    # set pose goal using predefined state
    franka_arm.set_goal_state(configuration_name="ready")

    # plan to goal
    plan_and_execute(franka, franka_arm, logger, sleep_time=0.1)

    # set pose goal using predefined state
    franka_arm.set_goal_state(configuration_name="Mid")

    # plan to goal
    plan_and_execute(franka, franka_arm, logger, sleep_time=0.0001)