"""Point Fast DDS at the bundled large-image transport profile."""

from __future__ import annotations

import os
from pathlib import Path

PROFILE_ENV = "FASTRTPS_DEFAULT_PROFILES_FILE"


def profile_path() -> Path:
    try:
        from ament_index_python.packages import get_package_share_directory

        return Path(get_package_share_directory("safran_vision_ros2")) / "config" / "fastdds.xml"
    except Exception:
        return Path(__file__).resolve().parents[1] / "config" / "fastdds.xml"


def apply_default() -> None:
    """Must run before rclpy.init(); a user-supplied profile is left untouched."""
    path = profile_path()
    if path.is_file():
        os.environ.setdefault(PROFILE_ENV, str(path))
