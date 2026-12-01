"""Console entry point for the vision pose server node."""

from __future__ import annotations

import rclpy
from rclpy.executors import MultiThreadedExecutor

from . import dds_profile
from .vision_pose_server import VisionPoseServer


def main(args=None) -> None:
    dds_profile.apply_default()
    rclpy.init(args=args)
    node = VisionPoseServer()
    # Multi-threaded so image callbacks keep running while a service call
    # blocks waiting for the camera to settle after a profile change.
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.remove_node(node)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
