"""Static configuration defaults for the vision adapter node.

Topic and frame defaults match the ``realsense2_camera`` driver conventions
used on the robot PC. Asset locations default to the bundled
``vision_stack/assets/`` folder (resolved relative to this file, which works
both in a colcon ``--symlink-install`` devcontainer and in the Docker image)
but can be overridden via environment variables or ROS parameters at launch.
"""

from __future__ import annotations

import os
from pathlib import Path

def _resolve_assets_root() -> Path:
    """Find the bundled assets folder in source and installed layouts."""
    here = Path(__file__).resolve()

    for candidate in [parent / "assets" for parent in here.parents]:
        if (candidate / "templates").is_dir() and (candidate / "grasps").is_dir():
            return candidate

    cwd = Path.cwd().resolve()
    for candidate in (
        cwd / "assets",
        cwd / "vision_stack" / "assets",
    ):
        if (candidate / "templates").is_dir() and (candidate / "grasps").is_dir():
            return candidate

    return here.parents[4] / "assets"


_ASSETS_ROOT = _resolve_assets_root()

NODE_NAME = "vision_pose_server"
SERVICE_NAME = "/get_grasp_pose"

# realsense2_camera default topics (aligned depth registered to color).
COLOR_TOPIC = "/camera/camera/color/image_raw"
DEPTH_TOPIC = "/camera/camera/aligned_depth_to_color/image_raw"
CAMERA_INFO_TOPIC = "/camera/camera/color/camera_info"

# Fallback camera optical frame when CameraInfo carries no frame_id.
CAMERA_FRAME_ID = "camera_color_optical_frame"

# realsense2_camera node whose exposure/white-balance parameters are driven
# per request from the requested bracket's color_thresholds.json.
CAMERA_NODE = os.environ.get("VISION_CAMERA_NODE", "/camera/camera")

# Seconds to wait after changing exposure/white balance before trusting frames.
CAMERA_SETTLE_S = 0.5
CAMERA_FRAME_TIMEOUT_S = 5.0

# Profile used when a request names no bracket (all brackets are searched) or
# the named bracket has no saved settings. Must match the CLI's capture
# defaults (vision_stack.main._RS_EXPOSURE_VALUE / _RS_WB_VALUE) since the
# HSV thresholds baked into each template pack were tuned under those values.
DEFAULT_LOCK_EXPOSURE = True
DEFAULT_EXPOSURE = 150.0
DEFAULT_LOCK_WB = True
DEFAULT_WHITE_BALANCE = 3800.0

# Sync tolerances for the color+depth pair.
SYNC_QUEUE_SIZE = 10
SYNC_SLOP_S = 0.1

# ROS aligned depth is 16UC1 in millimetres.
DEPTH_SCALE_M = 0.001

# Asset locations (overridable via env; default to bundled vision_stack/assets/).
TEMPLATES_ROOT = os.environ.get("VISION_TEMPLATES_ROOT", str(_ASSETS_ROOT / "templates"))
GRASP_CONFIG_PATH = os.environ.get(
    "VISION_GRASP_CONFIG", str(_ASSETS_ROOT / "grasps" / "grasp_config.yaml")
)
# Colon-separated list of roots searched for the bracket CAD (STL) files.
STL_ROOTS = os.environ.get("VISION_STL_ROOTS", str(_ASSETS_ROOT / "Brackets"))

# Folder debug overlays are written to when a request sets save_debug=true.
DEBUG_DIR = os.environ.get("VISION_DEBUG_DIR", str(_ASSETS_ROOT.parent / "debug"))

# Single PNG overwritten with the live camera / detection stages (workspace root).
LIVE_VIEW_PATH = os.environ.get(
    "VISION_LIVE_VIEW_PATH", str(_ASSETS_ROOT.parent.parent / "live_view.png")
)

# Where hand_eye_calibrator writes its result YAMLs.
HAND_EYE_DIR = os.environ.get("VISION_HAND_EYE_DIR", str(_ASSETS_ROOT / "hand_eye"))
