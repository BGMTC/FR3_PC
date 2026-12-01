"""Load saved hand-eye calibrations and turn them into static-TF arguments."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import yaml


def latest_calibration(directory: Path) -> Optional[Path]:
    """Newest ``hand_eye_<YYYYmmdd_HHMMSS>.yaml`` in ``directory`` (names sort by time)."""
    files = sorted(Path(directory).glob("hand_eye_*.yaml"))
    return files[-1] if files else None


def load_calibration(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def static_tf_args(data: dict) -> List[str]:
    """``static_transform_publisher`` CLI arguments for a saved calibration."""
    x, y, z = data["translation_xyz_m"]
    qx, qy, qz, qw = data["rotation_xyzw"]
    values = {"x": x, "y": y, "z": z, "qx": qx, "qy": qy, "qz": qz, "qw": qw}
    args = [item for k, v in values.items() for item in (f"--{k}", f"{float(v):.6f}")]
    return args + ["--frame-id", data["parent_frame"], "--child-frame-id", data["child_frame"]]


def static_tf_command(data: dict) -> str:
    return "ros2 run tf2_ros static_transform_publisher " + " ".join(static_tf_args(data))
