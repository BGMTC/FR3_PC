"""``hand_eye_calibrator`` — eye-in-hand calibration with a Charuco board.

Detects the board in the color stream, broadcasts it as TF (``hand_eye_board``)
and publishes an annotated image so both show in RViz. Samples pair the robot
pose (``base -> hand`` from TF) with the board pose in the camera.

Capture:
    * auto (default): when the robot has been still for ``still_time_s``, the
      board is detected and the pose differs enough from previous samples;
    * manual: ``ros2 service call /hand_eye_calibrator/capture std_srvs/srv/Trigger``.

``~/solve`` runs every OpenCV method, logs board-consistency + agreement,
saves a YAML and publishes ``hand -> camera_link`` as a static TF.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import rclpy
import yaml
from cv_bridge import CvBridge
from geometry_msgs.msg import TransformStamped
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from scipy.spatial.transform import Rotation as R
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_srvs.srv import Trigger
from tf2_ros import Buffer, StaticTransformBroadcaster, TransformBroadcaster, TransformListener

from . import dds_profile
from . import hand_eye_math as he
from . import hand_eye_tf
from . import runtime_config as cfg

BOARD_FRAME = "hand_eye_board"


def _tf_to_T(tf: TransformStamped) -> np.ndarray:
    t, q = tf.transform.translation, tf.transform.rotation
    return he.make_T(R.from_quat([q.x, q.y, q.z, q.w]).as_matrix(), [t.x, t.y, t.z])


def _T_to_tf(T: np.ndarray, parent: str, child: str, stamp) -> TransformStamped:
    xyz, q = he.T_to_xyz_quat(T)
    msg = TransformStamped()
    msg.header.frame_id = parent
    msg.header.stamp = stamp
    msg.child_frame_id = child
    msg.transform.translation.x, msg.transform.translation.y, msg.transform.translation.z = xyz
    (
        msg.transform.rotation.x,
        msg.transform.rotation.y,
        msg.transform.rotation.z,
        msg.transform.rotation.w,
    ) = q
    return msg


class HandEyeCalibrator(Node):
    def __init__(self) -> None:
        super().__init__("hand_eye_calibrator")
        p = self.declare_parameter
        self._image_topic = p("image_topic", cfg.COLOR_TOPIC).value
        info_topic = p("camera_info_topic", cfg.CAMERA_INFO_TOPIC).value
        joint_topic = p("joint_states_topic", "/joint_states").value
        self._base = p("robot_base_frame", "fr3_link0").value
        self._hand = p("robot_effector_frame", "fr3_hand").value
        self._camera_link = p("camera_link_frame", "camera_link").value
        self._auto = bool(p("auto_capture", True).value)
        self._still_time = float(p("still_time_s", 1.0).value)
        self._still_tol = float(p("still_joint_tol_rad_s", 0.01).value)
        self._min_rot = float(p("min_rotation_deg", 10.0).value)
        self._min_trans = float(p("min_translation_m", 0.05).value)
        self._min_corners = int(p("min_corners", 12).value)
        self._max_reproj = float(p("max_reproj_px", 1.0).value)
        self._detect_period = 1.0 / float(p("detect_rate_hz", 10.0).value)
        self._publish_result = bool(p("publish_result", True).value)
        self._output_dir = Path(p("output_dir", cfg.HAND_EYE_DIR).value)

        self._detector = he.CharucoBoardDetector(
            int(p("squares_x", 9).value),
            int(p("squares_y", 7).value),
            float(p("square_length_m", 0.025).value),
            float(p("marker_length_m", 0.018).value),
            str(p("aruco_dictionary", "DICT_4X4_100").value),
        )

        self._bridge = CvBridge()
        self._K: Optional[np.ndarray] = None
        self._D: Optional[np.ndarray] = None
        self._optical_frame = cfg.CAMERA_FRAME_ID
        self._last_detect_time = 0.0
        self._last_det: Optional[he.BoardDetection] = None
        self._last_det_stamp = None
        self._last_det_wall = 0.0
        self._prev_joints: Optional[np.ndarray] = None
        self._prev_joint_time = 0.0
        self._last_motion_time = time.monotonic()
        self._T_base_hand: List[np.ndarray] = []
        self._T_opt_board: List[np.ndarray] = []

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)
        self._tf_pub = TransformBroadcaster(self)
        self._static_pub = StaticTransformBroadcaster(self)
        self._annotated_pub = self.create_publisher(Image, "~/annotated", 1)

        self.create_subscription(Image, self._image_topic, self._on_image, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, info_topic, self._on_info, 10)
        self.create_subscription(JointState, joint_topic, self._on_joints, qos_profile_sensor_data)

        self.create_service(Trigger, "~/capture", self._srv_capture)
        self.create_service(Trigger, "~/undo", self._srv_undo)
        self.create_service(Trigger, "~/reset", self._srv_reset)
        self.create_service(Trigger, "~/solve", self._srv_solve)

        self.get_logger().info(
            f"hand_eye_calibrator ready: {self._base} -> {self._hand}, auto_capture={self._auto}. "
            f"Board TF '{BOARD_FRAME}', image '~/annotated'."
        )

    # --- callbacks ------------------------------------------------------------

    def _on_info(self, msg: CameraInfo) -> None:
        self._K = np.array(msg.k, dtype=np.float64).reshape(3, 3)
        self._D = np.array(msg.d, dtype=np.float64) if len(msg.d) else np.zeros(5)
        if msg.header.frame_id:
            self._optical_frame = msg.header.frame_id

    def _on_joints(self, msg: JointState) -> None:
        now = time.monotonic()
        q = np.array(msg.position, dtype=np.float64)
        if self._prev_joints is not None and q.shape == self._prev_joints.shape:
            dt = max(now - self._prev_joint_time, 1e-3)
            if np.max(np.abs(q - self._prev_joints)) / dt > self._still_tol:
                self._last_motion_time = now
        self._prev_joints, self._prev_joint_time = q, now

    def _robot_still(self) -> bool:
        return self._prev_joints is not None and (
            time.monotonic() - self._last_motion_time >= self._still_time
        )

    def _on_image(self, msg: Image) -> None:
        now = time.monotonic()
        if self._K is None or now - self._last_detect_time < self._detect_period:
            return
        self._last_detect_time = now

        bgr = self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        det = self._detector.detect(gray, self._K, self._D, self._min_corners)
        if det is not None and det.reproj_err_px > self._max_reproj:
            det = None

        self._last_det = det
        self._last_det_stamp = msg.header.stamp
        self._last_det_wall = now
        if det is not None:
            self._tf_pub.sendTransform(
                _T_to_tf(det.T_opt_board, self._optical_frame, BOARD_FRAME, msg.header.stamp)
            )
            self._detector.draw(bgr, det, self._K, self._D)

        still = self._robot_still()
        status = (
            f"samples {len(self._T_base_hand)} | "
            f"{'board %d px_err %.2f' % (det.n_corners, det.reproj_err_px) if det else 'NO BOARD'} | "
            f"{'still' if still else 'moving'}"
        )
        cv2.putText(bgr, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 255, 0) if det else (0, 0, 255), 2, cv2.LINE_AA)
        out = self._bridge.cv2_to_imgmsg(bgr, encoding="bgr8")
        out.header = msg.header
        self._annotated_pub.publish(out)

        if self._auto and det is not None and still:
            self._try_capture(auto=True)

    # --- sampling -------------------------------------------------------------

    def _lookup_base_hand(self) -> Optional[np.ndarray]:
        try:
            tf = self._tf_buffer.lookup_transform(
                self._base, self._hand, Time.from_msg(self._last_det_stamp),
                timeout=Duration(seconds=0.2),
            )
        except Exception:
            try:  # robot is still, so the latest pose is equivalent
                tf = self._tf_buffer.lookup_transform(self._base, self._hand, Time())
            except Exception as exc:
                self.get_logger().warn(f"TF {self._base} -> {self._hand} unavailable: {exc}")
                return None
        return _tf_to_T(tf)

    def _try_capture(self, auto: bool) -> str:
        det = self._last_det
        if det is None or time.monotonic() - self._last_det_wall > 0.5:
            return "no recent board detection"
        if not self._robot_still():
            return "robot is moving"
        T_bh = self._lookup_base_hand()
        if T_bh is None:
            return "robot TF unavailable"
        if not he.is_new_pose(T_bh, self._T_base_hand, self._min_rot, self._min_trans):
            return "pose too close to an existing sample"

        self._T_base_hand.append(T_bh)
        self._T_opt_board.append(det.T_opt_board)
        msg = (
            f"{'[auto] ' if auto else ''}captured sample {len(self._T_base_hand)} "
            f"({det.n_corners} corners, {det.reproj_err_px:.2f}px) — "
            f"{he.coverage_hint(self._T_base_hand)}"
        )
        self.get_logger().info(msg)
        return msg

    # --- services -------------------------------------------------------------

    def _srv_capture(self, _req, res):
        msg = self._try_capture(auto=False)
        res.success = msg.startswith("captured")
        res.message = msg
        return res

    def _srv_undo(self, _req, res):
        if self._T_base_hand:
            self._T_base_hand.pop()
            self._T_opt_board.pop()
        res.success = True
        res.message = f"{len(self._T_base_hand)} samples"
        return res

    def _srv_reset(self, _req, res):
        self._T_base_hand.clear()
        self._T_opt_board.clear()
        res.success = True
        res.message = "samples cleared"
        return res

    def _srv_solve(self, _req, res):
        n = len(self._T_base_hand)
        if n < 5:
            res.success, res.message = False, f"need at least 5 samples (have {n}); 15-25 recommended"
            return res

        results = he.solve_hand_eye(self._T_base_hand, self._T_opt_board)
        if not results:
            res.success, res.message = False, "all solvers failed"
            return res
        agree = he.agreement(results)
        log = self.get_logger()
        log.info(f"Hand-eye solve, {n} samples ({he.coverage_hint(self._T_base_hand)}):")
        for r in results:
            dt, dr = agree[r.name]
            log.info(
                f"  {r.name:<10} board spread {r.board_trans_rms_mm:6.2f} mm {r.board_rot_rms_deg:5.2f}° | "
                f"vs best {dt:6.2f} mm {dr:5.2f}°"
            )
        best = results[0]

        # Publish on camera_link so the driver stays the optical frame's only parent.
        try:
            T_link_opt = _tf_to_T(
                self._tf_buffer.lookup_transform(self._camera_link, self._optical_frame, Time())
            )
            child, T_hand_child = self._camera_link, best.T_hand_opt @ np.linalg.inv(T_link_opt)
        except Exception:
            log.warn(f"No TF {self._camera_link} -> {self._optical_frame}; publishing to the optical frame.")
            child, T_hand_child = self._optical_frame, best.T_hand_opt

        path, cmd = self._save(results, agree, child, T_hand_child)
        if self._publish_result:
            self._static_pub.sendTransform(
                _T_to_tf(T_hand_child, self._hand, child, self.get_clock().now().to_msg())
            )
        log.info(f"Best: {best.name}. Saved {path}\nPersistent TF:\n  {cmd}")

        res.success = True
        res.message = (
            f"{best.name}: board spread {best.board_trans_rms_mm:.2f} mm / "
            f"{best.board_rot_rms_deg:.2f}°, saved {path}"
        )
        return res

    def _save(self, results, agree, child: str, T_hand_child: np.ndarray) -> Tuple[Path, str]:
        self._output_dir.mkdir(parents=True, exist_ok=True)
        path = self._output_dir / f"hand_eye_{time.strftime('%Y%m%d_%H%M%S')}.yaml"
        xyz, q = he.T_to_xyz_quat(T_hand_child)
        best = results[0]
        data = {
            "parent_frame": self._hand,
            "child_frame": child,
            "translation_xyz_m": xyz,
            "rotation_xyzw": q,
        }
        cmd = hand_eye_tf.static_tf_command(data)
        data.update({
            "static_transform_publisher": cmd,
            "method": best.name,
            "board_spread_mm": best.board_trans_rms_mm,
            "board_spread_deg": best.board_rot_rms_deg,
            "n_samples": len(self._T_base_hand),
            "rotation_span_deg": [float(v) for v in he.rotation_coverage_deg(self._T_base_hand)],
            "T_hand_optical": best.T_hand_opt.tolist(),
            "methods": {
                r.name: {
                    "board_spread_mm": r.board_trans_rms_mm,
                    "board_spread_deg": r.board_rot_rms_deg,
                    "vs_best_mm": agree[r.name][0],
                    "vs_best_deg": agree[r.name][1],
                }
                for r in results
            },
            "samples": {
                "T_base_hand": [T.tolist() for T in self._T_base_hand],
                "T_optical_board": [T.tolist() for T in self._T_opt_board],
            },
        })
        path.write_text(yaml.safe_dump(data, sort_keys=False, width=1000))
        return path, cmd


def main(args=None) -> None:
    dds_profile.apply_default()
    rclpy.init(args=args)
    node = HandEyeCalibrator()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
