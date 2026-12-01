"""ROS-backed, context-managed capture for the interactive Python CLI."""

from __future__ import annotations

import os
import signal
import subprocess
import tempfile
import threading
import time
import warnings

import message_filters
import numpy as np
import rclpy
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

from . import dds_profile
from . import runtime_config as cfg
from .camera_profile import ALL_PARAMS, CameraProfile, CameraProfileApplier
from .ros_image_utils import ROSImageConverter


class ROSCameraSession:
    def __init__(
        self, width=640, height=480,
        lock_exposure=cfg.DEFAULT_LOCK_EXPOSURE,
        exposure_value=cfg.DEFAULT_EXPOSURE,
        lock_wb=cfg.DEFAULT_LOCK_WB,
        wb_value=cfg.DEFAULT_WHITE_BALANCE,
        camera_node=cfg.CAMERA_NODE,
        color_topic=None, depth_topic=None, info_topic=None,
        startup_timeout_s=25.0, frame_timeout_s=15.0,
        sync_slop_s=0.3, average_budget_s=8.0,
    ):
        self._width, self._height = int(width), int(height)
        self.profile = CameraProfile(lock_exposure, exposure_value, lock_wb, wb_value)
        self._camera_node = "/" + camera_node.strip("/")
        self._color_topic = color_topic or f"{self._camera_node}/color/image_raw"
        self._depth_topic = depth_topic or f"{self._camera_node}/aligned_depth_to_color/image_raw"
        self._info_topic = info_topic or f"{self._camera_node}/color/camera_info"
        self._startup_timeout_s = startup_timeout_s
        self._frame_timeout_s = frame_timeout_s
        self._sync_slop_s = sync_slop_s
        self._average_budget_s = average_budget_s
        self._condition = threading.Condition()
        self._latest = None
        self._latest_color = None
        self._sequence = 0
        self._consumed = 0
        self._min_stamp_ns = 0
        self._last_stamp_ns = -1
        self._frame_error = None
        self.intrinsics = None
        self._context = None
        self._node = None
        self._executor = None
        self._thread = None
        self._process = None
        self._driver_log = None

    def __enter__(self):
        try:
            dds_profile.apply_default()
            self._context = Context()
            rclpy.init(context=self._context)
            self._node = Node(
                f"vision_cli_camera_{os.getpid()}_{time.monotonic_ns()}",
                context=self._context,
            )
            self._converter = ROSImageConverter()
            self._camera = CameraProfileApplier(
                self._node, self._camera_node, cfg.CAMERA_SETTLE_S,
            )
            self._color_sub = message_filters.Subscriber(
                self._node, Image, self._color_topic, qos_profile=qos_profile_sensor_data,
            )
            self._depth_sub = message_filters.Subscriber(
                self._node, Image, self._depth_topic, qos_profile=qos_profile_sensor_data,
            )
            # Aligned depth can arrive at <1 Hz; a deep queue keeps rare depth frames matchable.
            self._sync = message_filters.ApproximateTimeSynchronizer(
                [self._color_sub, self._depth_sub], 30, self._sync_slop_s,
            )
            self._sync.registerCallback(self._on_frames)
            self._color_sub.registerCallback(self._on_color)
            self._node.create_subscription(
                CameraInfo, self._info_topic, self._on_info, qos_profile_sensor_data,
            )
            self._executor = SingleThreadedExecutor(context=self._context)
            self._executor.add_node(self._node)
            self._thread = threading.Thread(target=self._executor.spin, daemon=True)
            self._thread.start()
            self._ensure_driver()
            if not self._camera.apply(self.profile):
                raise RuntimeError("Exposure/white-balance settings could not be verified.")
            verified = self._camera.read_profile()
            if verified is None or not self._camera._matches(self.profile):
                raise RuntimeError("Camera settings changed while verifying the capture profile.")
            self.profile = verified
            with self._condition:
                self._min_stamp_ns = self._node.get_clock().now().nanoseconds
                self._latest = None
                self._latest_color = None
            self._wait_for_color()
            return self
        except BaseException:
            self.close()
            raise

    def _ensure_driver(self):
        if not self._camera._get.wait_for_service(timeout_sec=2.0):
            nodes = {
                f"{namespace.rstrip('/')}/{name}"
                for name, namespace in self._node.get_node_names_and_namespaces()
            }
            if self._camera_node not in nodes:
                self._start_driver()
        deadline = time.monotonic() + self._startup_timeout_s
        while time.monotonic() < deadline:
            self._check_driver()
            if self._camera._get.wait_for_service(timeout_sec=0.1):
                types = self._camera._resolve_types()
                if all(name in types for name in ALL_PARAMS):
                    return
                with self._condition:
                    self._condition.wait(timeout=0.1)
        raise RuntimeError(
            f"Camera parameter services unavailable at {self._camera_node}. "
            "Check ROS_DOMAIN_ID, the camera connection, and the ROS environment.\n"
            + self._driver_output()
        )

    def _start_driver(self):
        namespace, name = self._camera_node.rsplit("/", 1)
        profile = f"{self._width}x{self._height}x30"
        self._driver_log = tempfile.TemporaryFile(mode="w+b")
        self._process = subprocess.Popen([
            "ros2", "launch", "safran_vision_ros2", "camera.launch.py",
            f"camera_namespace:={namespace.lstrip('/')}", f"camera_name:={name}",
            f"color_profile:={profile}", f"depth_profile:={profile}",
        ], stdout=self._driver_log, stderr=subprocess.STDOUT, start_new_session=True)

    def _check_driver(self):
        if self._process is not None and self._process.poll() is not None:
            raise RuntimeError(f"RealSense ROS driver exited:\n{self._driver_output()}")

    def _driver_output(self):
        if self._driver_log is None:
            return ""
        self._driver_log.seek(0)
        return self._driver_log.read().decode(errors="replace")[-4000:]

    @staticmethod
    def _stamp_ns(message):
        return message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec

    def _on_info(self, message):
        width, height, fx, fy, cx, cy = self._converter.camera_info_to_intrinsics(message)
        with self._condition:
            if (width, height) != (self._width, self._height):
                self._frame_error = (
                    f"CameraInfo is {width}x{height}, expected {self._width}x{self._height}. "
                    "Restart the camera driver with the matching stream profile."
                )
            else:
                self.intrinsics = (fx, fy, cx, cy)
            self._condition.notify_all()

    def _on_color(self, message):
        if self._stamp_ns(message) < self._min_stamp_ns:
            return
        try:
            color = self._converter.image_to_numpy(message)
        except Exception as exc:
            with self._condition:
                self._frame_error = str(exc)
                self._condition.notify_all()
            return
        with self._condition:
            self._latest_color = color
            self._condition.notify_all()

    def _wait_for_color(self):
        deadline = time.monotonic() + self._frame_timeout_s
        with self._condition:
            while self._latest_color is None or self.intrinsics is None:
                self._check_driver()
                if self._frame_error:
                    raise RuntimeError(self._frame_error)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError(
                        f"No color frame or CameraInfo within {self._frame_timeout_s:.0f}s. "
                        "Check the camera driver is publishing."
                    )
                self._condition.wait(timeout=min(remaining, 0.1))
            return self._latest_color.copy()

    def _on_frames(self, color_message, depth_message):
        try:
            color = self._converter.image_to_numpy(color_message)
            depth = self._converter.image_to_numpy(depth_message).astype(np.float32)
            if color.shape != (self._height, self._width, 3) or depth.shape != (
                self._height, self._width,
            ):
                raise ValueError("Camera image dimensions do not match the template stream profile.")
            depth *= cfg.DEPTH_SCALE_M
            color_stamp = self._stamp_ns(color_message)
            depth_stamp = self._stamp_ns(depth_message)
            with self._condition:
                if min(color_stamp, depth_stamp) < self._min_stamp_ns:
                    return
                if color_stamp <= self._last_stamp_ns:
                    return
                self._last_stamp_ns = color_stamp
                self._sequence += 1
                self._latest = (self._sequence, color.copy(), depth)
                self._condition.notify_all()
        except Exception as exc:
            with self._condition:
                self._frame_error = str(exc)
                self._condition.notify_all()

    def _take_frame(self, timeout_s=None):
        timeout_s = self._frame_timeout_s if timeout_s is None else timeout_s
        deadline = time.monotonic() + timeout_s
        with self._condition:
            while True:
                self._check_driver()
                if self._frame_error:
                    raise RuntimeError(self._frame_error)
                if self.intrinsics is not None and self._latest is not None:
                    sequence, color, depth = self._latest
                    if sequence > self._consumed:
                        self._consumed = sequence
                        return color.copy(), depth.copy()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError(
                        f"No matched color + aligned depth pair within "
                        f"{self._frame_timeout_s:.0f}s. The camera frame rate may be very "
                        "low (try a lower exposure) or align_depth.enable is off."
                    )
                self._condition.wait(timeout=min(remaining, 0.1))

    def _verify_profile(self):
        if not self._camera._matches(self.profile):
            raise RuntimeError(
                "Camera settings changed during capture. Stop concurrent detection requests "
                "or other camera-parameter writers before tuning."
            )

    def read_color(self):
        """Latest color frame; never waits for depth, may repeat a frame."""
        return self._wait_for_color()

    def read_aligned(self):
        self._verify_profile()
        return self._take_frame()

    def read_aligned_averaged(self, n_frames=15):
        self._verify_profile()
        color, depth = self._take_frame()
        depth_stack = [depth]
        deadline = time.monotonic() + self._average_budget_s
        while len(depth_stack) < max(1, int(n_frames)) and time.monotonic() < deadline:
            try:
                color, depth = self._take_frame(max(0.0, deadline - time.monotonic()))
            except RuntimeError:
                break
            depth_stack.append(depth)
        self._verify_profile()
        depths = np.stack(depth_stack)
        valid = (depths >= 0.10) & (depths <= 2.50)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            median = np.nanmedian(np.where(valid, depths, np.nan), axis=0)
        return color, np.nan_to_num(median, nan=0.0).astype(np.float32)

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self._executor is not None:
            self._executor.shutdown(timeout_sec=2.0)
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._node is not None:
            self._node.destroy_node()
            self._node = None
        if self._context is not None and self._context.ok():
            self._context.shutdown()
        if self._process is not None:
            try:
                os.killpg(self._process.pid, signal.SIGINT)
                self._process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                os.killpg(self._process.pid, signal.SIGKILL)
                self._process.wait()
            except ProcessLookupError:
                self._process.wait()
            self._process = None
        if self._driver_log is not None:
            self._driver_log.close()
            self._driver_log = None