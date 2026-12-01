"""Save the current TF pose of a robot link as a PoseStamped JSON document."""

import json
from pathlib import Path

from geometry_msgs.msg import PoseStamped
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from tf2_ros import Buffer, TransformException, TransformListener


class CurrentPoseSaver(Node):
    """Wait for a link transform, persist it, and stop."""

    def __init__(self):
        super().__init__("save_current_pose")
        self.declare_parameter("base_frame", "fr3_link0")
        self.declare_parameter("link_frame", "fr3_hand_tcp")
        self.declare_parameter(
            "output_path", "/ros2_ws/captured_poses/corrected_grasp_pose.json"
        )
        self.declare_parameter("timeout_seconds", 10.0)

        self.base_frame = self.get_parameter("base_frame").value
        self.link_frame = self.get_parameter("link_frame").value
        self.output_path = Path(self.get_parameter("output_path").value)
        self.timeout_seconds = self.get_parameter("timeout_seconds").value
        self.started_at = self.get_clock().now()

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.timer = self.create_timer(0.1, self.save_pose)

    def save_pose(self):
        try:
            transform = self.tf_buffer.lookup_transform(
                self.base_frame,
                self.link_frame,
                rclpy.time.Time(),
                timeout=Duration(seconds=0.1),
            )
        except TransformException as error:
            elapsed = (self.get_clock().now() - self.started_at).nanoseconds / 1e9
            if elapsed >= self.timeout_seconds:
                self.get_logger().error(
                    f"Timed out waiting for {self.base_frame} -> {self.link_frame}: {error}"
                )
                rclpy.shutdown()
            return

        pose = PoseStamped()
        pose.header = transform.header
        pose.pose.position.x = transform.transform.translation.x
        pose.pose.position.y = transform.transform.translation.y
        pose.pose.position.z = transform.transform.translation.z
        pose.pose.orientation = transform.transform.rotation

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path.write_text(
            json.dumps(
                {
                    "header": {
                        "frame_id": pose.header.frame_id,
                        "stamp": {
                            "sec": pose.header.stamp.sec,
                            "nanosec": pose.header.stamp.nanosec,
                        },
                    },
                    "pose": {
                        "position": {
                            "x": pose.pose.position.x,
                            "y": pose.pose.position.y,
                            "z": pose.pose.position.z,
                        },
                        "orientation": {
                            "x": pose.pose.orientation.x,
                            "y": pose.pose.orientation.y,
                            "z": pose.pose.orientation.z,
                            "w": pose.pose.orientation.w,
                        },
                    },
                },
                indent=2,
            )
            + "\n"
        )
        self.get_logger().info(
            f"Saved corrected {self.link_frame} pose in {self.base_frame} to "
            f"{self.output_path}"
        )
        rclpy.shutdown()


def main():
    rclpy.init()
    node = CurrentPoseSaver()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()