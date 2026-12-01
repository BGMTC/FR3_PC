# pose_utils.py
# Convert 4x4 transforms to geometry_msgs/PoseStamped.

import numpy as np
from geometry_msgs.msg import PoseStamped
from scipy.spatial.transform import Rotation as R


def matrix_to_pose_stamped(T: np.ndarray, frame_id: str, stamp=None) -> PoseStamped:
    """Convert a 4x4 transform to a PoseStamped in ``frame_id``.

    ``stamp`` should be a ``builtin_interfaces/Time``; if ``None`` the header
    stamp is left at zero (the caller may prefer to stamp with the source
    image time).
    """
    pose = PoseStamped()
    pose.header.frame_id = frame_id
    if stamp is not None:
        pose.header.stamp = stamp

    pose.pose.position.x = float(T[0, 3])
    pose.pose.position.y = float(T[1, 3])
    pose.pose.position.z = float(T[2, 3])

    quat = R.from_matrix(np.asarray(T[:3, :3], dtype=np.float64)).as_quat()  # [x, y, z, w]
    pose.pose.orientation.x = float(quat[0])
    pose.pose.orientation.y = float(quat[1])
    pose.pose.orientation.z = float(quat[2])
    pose.pose.orientation.w = float(quat[3])
    return pose
