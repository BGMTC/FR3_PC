"""
Defines instances of tasks to be called by the task executor
"""
from copy import deepcopy

from mtc_fr3_ros2.task_execution.task import *
from mtc_fr3_ros2.task_execution.utils import (list_to_pose, list_to_pose_stamped,
                                               pose_to_homogenous,
                                               transform_pose_stamped)

# Common
base_frame = 'fr3_link0'
capture_pose = MoveNull(None, '')
move_ready = MoveConfiguration('ready', 'ompl', 1.0, 0.5)
move_mid = MoveConfiguration('Mid', 'ompl', 1.0, 0.5)
move_extended = MoveConfiguration('extended', 'ompl', 1.0, 0.5)
open_gripper = GripperTask(0.04, 0.1)
close_gripper = GripperTask(0.0, 0.1, 40)


########################################################################################
# CAPTURE_POSE_TASK
########################################################################################

capture_pose_task = [capture_pose]

above_j = JointTarget(0.54837, 0.03333, -2.84364, -1.25778, -0.01442, 1.25128, -0.67093)


########################################################################################
# CIRCULAR_FASHION_TASK
########################################################################################

# Above position
above_j = JointTarget(0.54837, 0.03333, -2.84364, -1.25778, -0.01442, 1.25128, -0.67093)
move_above_j = MoveJoint(goal=above_j,
                       planner='ompl',
                       vel_scale=1.0,
                       acc_scale=0.5)

# Vision task
vision_task = ServiceTask(type='mtc_panda_interfaces/srv/GetPose',
                          name='/circular_fashion_vision/find_grasp_pose',
                          request_data={'target_frame': base_frame})

# Pre-pick position

pre_pick = list_to_pose_stamped(vals=[-0.3318, -0.3743, 0.1, 0.9121, -0.4098, -0.0138, 0.0069],
                             frame_id=base_frame)
move_pre_pick= MovePose(goal=pre_pick,
                        planner='ompl',
                        vel_scale=1.0,
                        acc_scale=0.5)

# pre_pick = JointTarget(0.36471, -0.30622 , -2.61078, -2.18704 , -0.28741 , 2.45322 ,-0.42416)
# move_pre_pick= MoveJoint(goal=pre_pick,
#                        planner='ompl',
#                        vel_scale=1.0,
#                        acc_scale=0.5)



# Detected position
move_detected_position = MovePoseRegister(goal=None,
                                        #   planner='pilz_lin',
                                          planner='ompl',
                                          vel_scale=1.0,
                                        #   acc_scale=0.002)
                                        acc_scale=0.5)

circular_fashion_task = [
    move_above_j,
    vision_task,
    move_pre_pick,
    move_detected_position,
    move_pre_pick,
    move_above_j,
    move_ready,
]



########################################################################################
# Gripper_Test_Task
########################################################################################
gripper_test_task = [
    open_gripper,
    move_mid,
    close_gripper,
    move_ready,
    open_gripper,
]

########################################################################################
# Safran_Task
########################################################################################

# above_j = JointTarget(, , , , , , )
jig_entry_pose = JointTarget(0.19099, 0.93043, 0.00157, -1.46500, 0.24428, 0.99546, 0.95510)
# grasp_pose = JointTarget(0.23349, 0.69085, 0.00183, -1.99927, 0.20766, 1.34309, 0.92823)
# grasp_pose = JointTarget(0.23347, 0.69080, 0.00176, -1.99925, 0.20762, 1.34310, 0.92896)
grasp_pose = JointTarget(0.2338741,0.6894051,0.00174533,-2.0001473,0.2059489,1.3439,0.9285152)
jig_retract_pose = JointTarget(0.19301, 0.61287, 0.00087, -1.83051, 0.36802, 0.66274, 1.10470)
jig_to_lg_pose = JointTarget(0.30967, 0.48898, 0.34725, -1.81789, 0.54899, 1.31058, -2.11177)
lg_approach_pose = JointTarget(0.31683, 0.41569, 0.39576, -2.00407, 0.58936, 1.43544, -2.14049)
# lg_place_pose = JointTarget(0.34199, 0.79565, 0.34024, -1.68873, 0.54894, 1.37392, -2.11690)
# lg_place_pose = JointTarget(0.34199, 0.79563, 0.34024, -1.68871, 0.54890, 1.37389, -2.11690)
lg_place_pose = JointTarget(0.3420845, 0.7958701, 0.3403392, -1.687733, 0.5480334, 1.373574, -2.1170844)
lg_retract_pose = JointTarget(0.33235, 0.17575, 0.23914, -1.56971, 0.05779, 1.71521, -2.02906)
lg_pick_pose = lg_place_pose
lg_to_jig_pose = lg_approach_pose
jig_approach_pose = jig_retract_pose
jig_place_pose = grasp_pose

vel_scale = 0.25
acc_scale = 0.25

move_jig_entry_pose = MoveJoint(goal=jig_entry_pose,
                                  planner='pilz',
                                  vel_scale=vel_scale,
                                  acc_scale=acc_scale)
move_grasp_pose = MoveJoint(goal=grasp_pose,
                            planner='pilz',
                            vel_scale=vel_scale,
                            acc_scale=acc_scale)
move_jig_retract_pose = MoveJoint(goal=jig_retract_pose,
                                  planner='pilz',
                                  vel_scale=vel_scale,
                                  acc_scale=acc_scale)
move_jig_to_lg_pose = MoveJoint(goal=jig_to_lg_pose,
                                planner='pilz',
                                vel_scale=vel_scale,
                                acc_scale=acc_scale)
move_lg_approach_pose = MoveJoint(goal=lg_approach_pose,
                                  planner='pilz',
                                  vel_scale=vel_scale,
                                  acc_scale=acc_scale)
move_lg_place_pose = MoveJoint(goal=lg_place_pose,
                               planner='pilz',
                               vel_scale=vel_scale,
                               acc_scale=acc_scale)
move_lg_retract_pose = MoveJoint(goal=lg_retract_pose,
                                 planner='pilz',
                                 vel_scale=vel_scale,
                                 acc_scale=acc_scale)
move_lg_pick_pose = MoveJoint(goal=lg_pick_pose,
                              planner='pilz',
                              vel_scale=vel_scale,
                              acc_scale=acc_scale)
move_lg_to_jig_pose = MoveJoint(goal=lg_to_jig_pose,
                                planner='pilz',
                                vel_scale=vel_scale,
                                acc_scale=acc_scale)
move_jig_approach_pose = MoveJoint(goal=jig_approach_pose,
                                   planner='pilz',
                                   vel_scale=vel_scale,
                                   acc_scale=acc_scale)
move_jig_place_pose = MoveJoint(goal=jig_place_pose,
                                planner='pilz',
                                vel_scale=vel_scale,
                                acc_scale=acc_scale)

safran_task = [
    move_jig_entry_pose,
    move_grasp_pose,
    close_gripper,
    move_jig_retract_pose,
    move_jig_to_lg_pose,
    move_lg_approach_pose,
    move_lg_place_pose,
    open_gripper,
    move_lg_retract_pose,
    move_lg_pick_pose,
    close_gripper,
    move_lg_to_jig_pose,
    move_jig_approach_pose,
    move_jig_place_pose,
    open_gripper,
    move_jig_entry_pose,
]

########################################################################################
# Safran_pose_test
########################################################################################

safran_pose_test = [
    move_jig_entry_pose,
    move_grasp_pose,

]


########################################################################################
# SAFRAN_VISION_GRASP_TASK
########################################################################################

capture_position = JointTarget(
    -0.9001250863075256,
    -0.5289230942726135,
    0.000562789908144623,
    -2.431657552719116,
    -0.003615026827901602,
    1.8950767517089844,
    -0.9016358852386475,
)

move_capture_position = MoveJoint(
    goal=capture_position,
    planner='ompl',
    vel_scale=0.25,
    acc_scale=0.25,
)

prejig_joints = JointTarget(
    -1.9451135396957397,
    -1.2052239179611206,
    2.251129627227783,
    -1.1721606254577637,
    0.056724485009908676,
    0.5947109460830688,
    1.6595513820648193,
)

move_prejig = MoveJoint(
    goal=prejig_joints,
    planner='ompl',
    vel_scale=0.20,
    acc_scale=0.25,
)

jig_drop = JointTarget(
    -2.0047447681427,
    -1.4074825048446655,
    2.2390871047973633,
    -0.9784262776374817,
    0.14453436434268951,
    0.5684401988983154,
    1.6292592287063599,
)

jig_pick = JointTarget(
    -1.9377076625823975,
    -1.1993935108184814,
    2.2342276573181152,
    -1.5602731704711914,
    0.19238117337226868,
    1.1657687425613403,
    0.09594743698835373,
)

jig_lift = JointTarget(
    -1.8396543264389038,
    -1.0288890600204468,
    2.124293088912964,
    -1.68001127243042,
    0.07087015360593796,
    1.1154385805130005,
    0.041365623474121094,
)

glue = JointTarget(
    -2.091897964477539,
    -1.5374233722686768,
    1.7898290157318115,
    -0.5349746942520142,
    -0.6681462526321411,
    3.3829994201660156,
    -0.2523243725299835,
)

above_gear = JointTarget(
    -0.8007287979125977,
    -1.4367018938064575,
    1.4813690185546875,
    -2.5049891471862793,
    -0.24236658215522766,
    3.995760679244995,
    -0.7608001828193665,
)

pre_spin = list_to_pose_stamped(
    vals=[
        0.3397668801348933,
        0.4992248788077766,
        0.2468896447390923,
        -0.24849556483423754,
        0.7030730549482997,
        0.2264579171874623,
        0.6266219317949977,
    ],
    frame_id=base_frame,
)

jig_prepick = JointTarget(
    -2.2054872512817383,
    -1.3921136856079102,
    2.275181531906128,
    -0.8651434779167175,
    0.20635274052619934,
    0.8031491041183472,
    0.1365407109260559,
)

move_jig_drop = MoveJoint(
    goal=jig_drop,
    planner='ompl',
    vel_scale=0.25,
    acc_scale=0.25,
)

# RViz only: where a released bracket settles in the jig (part marker frame); not used for motion.
part_seat_poses = [
    list_to_pose_stamped(
        vals=[0.240310, 0.238965, 0.186102, -0.452053, 0.282875, -0.373202, 0.759178],
        frame_id=base_frame,
    ),
]

move_jig_prepick = MoveJoint(
    goal=jig_prepick,
    planner='ompl',
    vel_scale=0.25,
    acc_scale=0.25,
)

move_jig_pick = MoveJoint(
    goal=jig_pick,
    planner='ompl',
    vel_scale=0.25,
    acc_scale=0.25,
)

move_jig_lift = MoveJoint(
    goal=jig_lift,
    planner='ompl',
    vel_scale=0.25,
    acc_scale=0.25,
)

move_glue = MoveJoint(
    goal=glue,
    planner='ompl',
    vel_scale=0.25,
    acc_scale=0.25,
)

move_above_gear = MoveJoint(
    goal=above_gear,
    planner='ompl',
    vel_scale=0.25,
    acc_scale=0.25,
)

move_pre_spin = MovePose(
    goal=pre_spin,
    planner='ompl',
    vel_scale=0.25,
    acc_scale=0.25,
)

vision_capture_joints = JointTarget(
    1.327052116394043,
    -0.17129991948604584,
    -0.681800901889801,
    -1.8987122774124146,
    -0.1145409345626831,
    1.7762380838394165,
    0.753194272518158,
)
move_vision_capture = MoveJoint(
    goal=vision_capture_joints,
    planner='ompl',
    vel_scale=0.25,
    acc_scale=0.25,
)

safran_grasp_service = ServiceTask(
    type='safran_vision_msgs/srv/GetGraspPose',
    name='/get_grasp_pose',
    request_data={
        'expected_bracket': '2bracket_curved',
        'expected_orientation': '',
        'require_high_confidence': True,
        'save_debug': False,
    },
)

move_vision_pregrasp = MovePoseRegister(
    goal=None,
    pose_field='pregrasp_pose',
    planner='ompl',
    vel_scale=0.25,
    acc_scale=0.25,
)
move_vision_grasp = MovePoseRegister(
    goal=None,
    pose_field='grasp_pose',
    planner='pilz_lin',
    vel_scale=1.0,
    acc_scale=0.25,
)

# 30 x 30 mm X in base-frame XY, with a connecting stroke between the diagonals, executed as one trajectory.
glue_path = MoveRelativePath(
    goal=[
        (-0.03, -0.03, 0.0),
        (0.0, 0.03, 0.0),
        (0.03, -0.03, 0.0),
    ],
    planner='pilz_lin',
    vel_scale=0.35,
    acc_scale=0.35,
    dispense=True,
)

safran_vision_grasp_task = [
    open_gripper,
    move_capture_position,
    safran_grasp_service,
    move_vision_pregrasp,
    move_vision_grasp,
    close_gripper,
    move_capture_position,
    move_prejig,
    move_jig_drop,
    open_gripper,
    move_jig_prepick,
    move_jig_pick,
    close_gripper,
    move_jig_lift,
    move_glue,
    glue_path,
    move_above_gear,
    move_pre_spin,  
   
    # move_prejig,
    # move_jig_approach_pose,
    # open_gripper,
]


if __name__ == '__main__':
    pass
