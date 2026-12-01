"""``vision_pose_server`` — ROS 2 adapter over the vision_stack detection core.

Subscribes to a time-synchronized color + aligned-depth pair plus camera_info
from the ``realsense2_camera`` driver, caches the latest frame, and answers
``GetGraspPose`` service calls by running the headless
:func:`vision_stack.core.pipeline.detect_bracket` and returning the bracket,
grasp and pre-grasp poses in the camera optical frame.

The node is a thin adapter: all detection / pose / grasp logic lives in the
framework-free ``vision_stack.core`` package. Poses are returned in the camera
frame; transforming into the robot base (``fr3_link0``) is left to a
consumer via the separately-published hand-eye TF.
"""

from __future__ import annotations

import copy
import json
import threading
import time
from pathlib import Path
from typing import List, Optional, Tuple

import message_filters
import numpy as np
import rclpy
from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseStamped
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from visualization_msgs.msg import Marker

from safran_vision_msgs.srv import GetGraspPose
from vision_stack.core import grasps as gr
from vision_stack.core import templates as tmpl
from vision_stack.core.pipeline import DetectionResult, detect_bracket

from . import runtime_config as cfg
from .camera_profile import CameraProfile, CameraProfileApplier, load_profile
from .live_view import LiveView
from .pose_utils import matrix_to_pose_stamped
from .ros_image_utils import ROSImageConverter


def _pose_stamped_to_dict(pose: PoseStamped) -> dict:
    return {
        "frame_id": pose.header.frame_id,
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
    }


class VisionPoseServer(Node):
    def __init__(self) -> None:
        super().__init__(cfg.NODE_NAME)

        # --- parameters ---
        color_topic = self._param("color_topic", cfg.COLOR_TOPIC)
        depth_topic = self._param("depth_topic", cfg.DEPTH_TOPIC)
        info_topic = self._param("camera_info_topic", cfg.CAMERA_INFO_TOPIC)
        service_name = self._param("service_name", cfg.SERVICE_NAME)
        self._templates_root = Path(self._param("templates_root", cfg.TEMPLATES_ROOT))
        self._grasp_config_path = Path(self._param("grasp_config_path", cfg.GRASP_CONFIG_PATH))
        self._stl_roots = [
            Path(p) for p in str(self._param("stl_roots", cfg.STL_ROOTS)).split(":") if p
        ]
        self._debug_dir = Path(self._param("debug_dir", cfg.DEBUG_DIR))
        self._live_view = LiveView(Path(self._param("live_view_path", cfg.LIVE_VIEW_PATH)))
        camera_node = self._param("camera_node", cfg.CAMERA_NODE)
        settle_s = self._param_double("camera_settle_s", cfg.CAMERA_SETTLE_S)
        self._default_profile = CameraProfile(
            lock_exposure=cfg.DEFAULT_LOCK_EXPOSURE,
            exposure=self._param_double("default_exposure", cfg.DEFAULT_EXPOSURE),
            lock_wb=cfg.DEFAULT_LOCK_WB,
            white_balance=self._param_double(
                "default_white_balance", cfg.DEFAULT_WHITE_BALANCE
            ),
        )

        # The service handler blocks while the camera settles, so it runs in its
        # own callback group under a multi-threaded executor -- otherwise the
        # image subscriptions would stall and it would capture a stale frame.
        service_group = MutuallyExclusiveCallbackGroup()
        camera_group = MutuallyExclusiveCallbackGroup()

        # --- state ---
        self._converter = ROSImageConverter()
        self._lock = threading.Lock()
        self._frames_ready = threading.Condition(self._lock)
        self._latest_color: Optional[np.ndarray] = None
        self._latest_depth_m: Optional[np.ndarray] = None
        self._latest_intrinsics: Optional[Tuple[float, float, float, float]] = None
        self._latest_stamp = None
        self._latest_pair_stamp_ns = -1
        self._camera_frame = cfg.CAMERA_FRAME_ID
        self._camera = CameraProfileApplier(
            self, camera_node, settle_s, callback_group=camera_group
        )

        # --- subscriptions ---
        color_sub = message_filters.Subscriber(
            self, Image, color_topic, qos_profile=qos_profile_sensor_data
        )
        depth_sub = message_filters.Subscriber(
            self, Image, depth_topic, qos_profile=qos_profile_sensor_data
        )
        self._sync = message_filters.ApproximateTimeSynchronizer(
            [color_sub, depth_sub], queue_size=cfg.SYNC_QUEUE_SIZE, slop=cfg.SYNC_SLOP_S
        )
        self._sync.registerCallback(self._on_frames)
        self.create_subscription(
            CameraInfo, info_topic, self._on_camera_info, qos_profile_sensor_data
        )

        # --- RViz visualisation (latched so a late-opened RViz still sees the last result) ---
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._bracket_pose_pub = self.create_publisher(PoseStamped, "~/bracket_pose", latched)
        self._grasp_pose_pub = self.create_publisher(PoseStamped, "~/grasp_pose", latched)
        self._pregrasp_pose_pub = self.create_publisher(PoseStamped, "~/pregrasp_pose", latched)
        self._bracket_marker_pub = self.create_publisher(Marker, "~/bracket_marker", latched)

        # --- service ---
        self.create_service(
            GetGraspPose, service_name, self._on_request, callback_group=service_group
        )

        self.get_logger().info(
            f"{cfg.NODE_NAME} ready. service='{service_name}' "
            f"color='{color_topic}' depth='{depth_topic}' info='{info_topic}'"
        )
        self.get_logger().info(
            f"templates_root='{self._templates_root}' "
            f"grasp_config='{self._grasp_config_path}' "
            f"stl_roots={[str(p) for p in self._stl_roots]}"
        )
        self.get_logger().info(
            f"camera_node='{camera_node}' settle={settle_s:.2f}s "
            f"default profile: {self._default_profile.describe()}"
        )

    def _param(self, name: str, default):
        return self.declare_parameter(name, default).get_parameter_value().string_value or default

    def _param_double(self, name: str, default: float) -> float:
        return float(self.declare_parameter(name, float(default)).value)

    # --- subscription callbacks ---
    def _on_frames(self, color_msg: Image, depth_msg: Image) -> None:
        try:
            color = self._converter.image_to_numpy(color_msg)
            depth_raw = self._converter.image_to_numpy(depth_msg)
        except Exception as exc:  # malformed frame must not crash the node
            self.get_logger().warn(f"Frame conversion failed: {exc}")
            return
        depth_m = depth_raw.astype(np.float32) * cfg.DEPTH_SCALE_M
        with self._frames_ready:
            self._latest_color = color
            self._latest_depth_m = depth_m
            self._latest_stamp = color_msg.header.stamp
            self._latest_pair_stamp_ns = min(
                msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
                for msg in (color_msg, depth_msg)
            )
            self._frames_ready.notify_all()
        self._live_view.on_camera_frame(color)

    def _on_camera_info(self, msg: CameraInfo) -> None:
        _w, _h, fx, fy, cx, cy = self._converter.camera_info_to_intrinsics(msg)
        with self._lock:
            self._latest_intrinsics = (fx, fy, cx, cy)
            if msg.header.frame_id:
                self._camera_frame = msg.header.frame_id

    # --- service handler ---
    def _on_request(self, request: GetGraspPose.Request, response: GetGraspPose.Response):
        if not self._apply_camera_profile(request.expected_bracket):
            response.success = False
            response.status = "camera_profile_error"
            return response

        if not self._wait_for_fresh_frames(self.get_clock().now().nanoseconds):
            response.success = False
            response.status = "no_camera_data"
            self.get_logger().warn("No fresh camera frames after applying the capture profile.")
            return response

        with self._lock:
            color = None if self._latest_color is None else self._latest_color.copy()
            depth = None if self._latest_depth_m is None else self._latest_depth_m.copy()
            intrinsics = self._latest_intrinsics
            frame = self._camera_frame
            stamp = self._latest_stamp

        if color is None or depth is None or intrinsics is None:
            response.success = False
            response.status = "no_camera_data"
            self.get_logger().warn("Service call before camera data was available.")
            return response

        brackets = [request.expected_bracket] if request.expected_bracket else None
        self.get_logger().info(
            f"Detection request: bracket='{request.expected_bracket or 'any'}' "
            f"orientation='{request.expected_orientation or 'any'}' "
            f"high_conf={request.require_high_confidence}"
        )
        self._live_view.begin_detection(request.expected_bracket)

        try:
            result = detect_bracket(
                color,
                depth,
                intrinsics,
                templates_root=self._templates_root,
                stl_roots=self._stl_roots,
                brackets=brackets,
                grasp_config_path=self._grasp_config_path,
                debug_dir=self._debug_dir if request.save_debug else None,
                log=lambda m: self.get_logger().info(str(m)),
                on_stage=self._live_view.on_stage,
            )
        except Exception as exc:
            self.get_logger().error(f"Detection raised: {exc}")
            self._live_view.finish(False, f"detection_error: {exc}")
            response.success = False
            response.status = f"detection_error:{exc}"
            return response

        response = self._fill_response(response, result, frame, stamp, request)
        self._live_view.finish(
            response.success,
            f"{response.detected_bracket}:{response.detected_orientation}  "
            f"conf={response.confidence_score:.2f}  icp={response.icp_fitness:.2f}"
            if response.success
            else response.status,
        )
        self._publish_visualisation(response, result)
        if request.save_debug:
            self._write_debug_poses(response, request)
        return response

    def _wait_for_fresh_frames(self, min_stamp_ns: int) -> bool:
        deadline = time.monotonic() + cfg.CAMERA_FRAME_TIMEOUT_S
        with self._frames_ready:
            while self._latest_pair_stamp_ns < min_stamp_ns:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._frames_ready.wait(timeout=remaining)
            return True

    def _apply_camera_profile(self, bracket: str) -> bool:
        """Match the camera to the settings the requested bracket was tuned under."""
        profile = load_profile(self._templates_root, bracket) if bracket else None
        if profile is None:
            if bracket:
                self.get_logger().warn(
                    f"No saved camera settings for '{bracket}'; using the default profile."
                )
            profile = self._default_profile
        return self._camera.apply(profile)

    def _publish_visualisation(
        self, response: GetGraspPose.Response, result: DetectionResult
    ) -> None:
        """Publish the response poses and the bracket CAD mesh for RViz."""
        if result.T_cam_bracket is None:
            return
        self._bracket_pose_pub.publish(self._latest_tf(response.bracket_pose))
        if result.T_grasp_cam is not None:
            self._grasp_pose_pub.publish(self._latest_tf(response.grasp_pose))
        if result.T_pregrasp_cam is not None:
            self._pregrasp_pose_pub.publish(self._latest_tf(response.pregrasp_pose))

        try:
            stl_path = tmpl.find_bracket_stl(result.bracket or "", self._stl_roots)
            if stl_path is not None:
                self._bracket_marker_pub.publish(self._bracket_marker(result, response, stl_path))
        except Exception as exc:  # visualisation must never fail a service call
            self.get_logger().warn(f"Bracket marker not published: {exc}")

    @staticmethod
    def _latest_tf(pose: PoseStamped) -> PoseStamped:
        # Zero stamp = "latest TF"; the image stamp falls out of RViz's TF buffer
        # for moving frames, so nothing renders in a robot fixed frame.
        out = copy.deepcopy(pose)
        out.header.stamp = Time()
        return out

    def _bracket_marker(
        self, result: DetectionResult, response: GetGraspPose.Response, stl_path: Path
    ) -> Marker:
        # The STL is in the raw CAD frame; bracket_pose is the centred, flipped model frame.
        T_cm_cad = np.eye(4)
        T_cm_cad[:3, :3] = gr.RFIX_MODEL[:3, :3]
        T_cm_cad[:3, 3] = -gr.get_centered_model_origin(Path(stl_path))
        T_cam_cad = np.asarray(result.T_cam_bracket, dtype=np.float64) @ T_cm_cad
        cad_pose = matrix_to_pose_stamped(T_cam_cad, response.bracket_pose.header.frame_id, Time())

        marker = Marker()
        marker.header = cad_pose.header
        marker.ns = "detected_bracket"
        marker.id = 0
        marker.type = Marker.MESH_RESOURCE
        marker.action = Marker.ADD
        marker.pose = cad_pose.pose
        marker.scale.x = marker.scale.y = marker.scale.z = 1.0
        marker.color.r, marker.color.g, marker.color.b, marker.color.a = 0.1, 0.9, 0.2, 0.6
        marker.mesh_resource = f"file://{Path(stl_path).resolve()}"
        return marker

    def _write_debug_poses(
        self, response: GetGraspPose.Response, request: GetGraspPose.Request
    ) -> None:
        """Dump the response poses as a copyable JSON file alongside the debug images."""
        try:
            self._debug_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                "success": response.success,
                "status": response.status,
                "requested_bracket": request.expected_bracket,
                "requested_orientation": request.expected_orientation,
                "detected_bracket": response.detected_bracket,
                "detected_orientation": response.detected_orientation,
                "confidence_score": response.confidence_score,
                "detection_confidence": response.detection_confidence,
                "icp_fitness": response.icp_fitness,
                "bracket_pose": _pose_stamped_to_dict(response.bracket_pose),
                "grasp_pose": _pose_stamped_to_dict(response.grasp_pose),
                "pregrasp_pose": _pose_stamped_to_dict(response.pregrasp_pose),
            }
            stamp = time.strftime("%Y%m%d_%H%M%S")
            tag = response.detected_bracket or request.expected_bracket or "unknown"
            out_path = self._debug_dir / f"{stamp}_{tag}_poses.json"
            out_path.write_text(json.dumps(payload, indent=2))
            self.get_logger().info(f"[debug] Wrote grasp poses to {out_path}")
        except Exception as exc:
            self.get_logger().warn(f"[debug] Could not write pose JSON: {exc}")

    def _fill_response(
        self,
        response: GetGraspPose.Response,
        result: DetectionResult,
        frame: str,
        stamp,
        request: GetGraspPose.Request,
    ) -> GetGraspPose.Response:
        response.detected_bracket = result.bracket or ""
        response.detected_orientation = result.orientation or ""
        response.confidence_score = float(result.confidence_score)
        response.detection_confidence = float(result.detection_confidence)
        response.icp_fitness = float(result.icp_fitness)

        if result.T_cam_bracket is None:
            response.success = False
            response.status = result.status
            return response

        response.bracket_pose = matrix_to_pose_stamped(result.T_cam_bracket, frame, stamp)
        if result.T_grasp_cam is not None:
            response.grasp_pose = matrix_to_pose_stamped(result.T_grasp_cam, frame, stamp)
        if result.T_pregrasp_cam is not None:
            response.pregrasp_pose = matrix_to_pose_stamped(result.T_pregrasp_cam, frame, stamp)

        high_conf_ok = result.icp_ok
        if request.require_high_confidence and not high_conf_ok:
            response.success = False
            response.status = f"low_confidence:{result.status}"
        else:
            response.success = bool(result.success or not request.require_high_confidence)
            response.status = result.status

        self.get_logger().info(
            f"Detection result: success={response.success} "
            f"bracket={response.detected_bracket}:{response.detected_orientation} "
            f"conf={response.confidence_score:.3f} icp={response.icp_fitness:.3f}"
        )
        return response
