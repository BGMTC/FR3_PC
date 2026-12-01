# ros_image_utils.py
# Convert ROS image + camera_info messages to NumPy / intrinsics.

import cv2 as cv
import numpy as np
from cv_bridge import CvBridge
from sensor_msgs.msg import CameraInfo, Image


class ROSImageConverter:
    def __init__(self):
        self.bridge = CvBridge()

    def image_to_numpy(self, ros_image: Image) -> np.ndarray:
        """Convert a ROS Image to a NumPy array (BGR for color, uint16 for depth)."""
        if ros_image.encoding == "bgr8":
            return self.bridge.imgmsg_to_cv2(ros_image, desired_encoding="bgr8")
        if ros_image.encoding == "rgb8":
            rgb = self.bridge.imgmsg_to_cv2(ros_image, desired_encoding="rgb8")
            return cv.cvtColor(rgb, cv.COLOR_RGB2BGR)
        if ros_image.encoding in ("16UC1", "mono16"):
            return self.bridge.imgmsg_to_cv2(ros_image, desired_encoding="16UC1")
        raise ValueError(f"Unsupported image encoding: {ros_image.encoding}")

    def camera_info_to_intrinsics(self, camera_info: CameraInfo) -> tuple:
        """Return ``(width, height, fx, fy, cx, cy)`` from a CameraInfo message."""
        return (
            camera_info.width,
            camera_info.height,
            camera_info.k[0],  # fx
            camera_info.k[4],  # fy
            camera_info.k[2],  # cx
            camera_info.k[5],  # cy
        )
