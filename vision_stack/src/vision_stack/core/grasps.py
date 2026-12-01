"""Grasp-pose configuration and 3D grasp geometry.

A *grasp config* is a YAML file mapping ``bracket -> orientation -> grasp``
where each grasp carries a TCP pose (``xyz_m`` + ``quat_xyzw``) in the CAD
model frame and a pre-grasp approach offset. This module loads that config
and builds Open3D geometry (frame axes, spheres, approach line) placed in
the camera frame given a solved model->camera transform.

Framework-free apart from Open3D (geometry only, no GUI) and SciPy (quaternion
math). The on-disk YAML layout matches the legacy ``grasps/grasp_config.yaml``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import open3d as o3d
import yaml
from scipy.spatial.transform import Rotation


# CAD -> camera convention as a 4x4 (flip Y and Z). Matches the legacy
# ``Rfix_model`` used everywhere else in the pipeline.
RFIX_MODEL = np.array(
    [[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
    float,
)

# Default relative location of the grasp config within the legacy tree.
_LEGACY_GRASP_REL = ("grasps", "grasp_config.yaml")


def find_grasp_config(search_roots: List[Path]) -> Optional[Path]:
    """Locate ``grasp_config.yaml`` within any of ``search_roots``.

    Each root is checked directly and for a nested ``grasps/`` folder.
    Returns the first match or ``None``.
    """
    for root in search_roots:
        root = Path(root)
        for candidate in (root / "grasp_config.yaml", root.joinpath(*_LEGACY_GRASP_REL)):
            if candidate.is_file():
                return candidate
    return None


def load_grasp_config(path: Path) -> dict:
    """Parse the grasp-config YAML file."""
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


_GRASP_CONFIG_HEADER = """\
# Grasp Configuration for Bracket Picking
# All coordinates in metres / quaternion (x, y, z, w), authored in the raw CAD frame.
# grasp.xyz_m + grasp.quat_xyzw: where the gripper TCP should be at the moment of close.
#   The frame matches the Franka fr3_hand_tcp convention: +Z is the approach axis
#   (points from the gripper toward the part) and the fingers close along +/-Y.
# pregrasp_offset_m: applied in the grasp-local frame; a -Z value backs the TCP off
#   along the approach axis to the pre-grasp start.
# align_part_z: editor mode; the saved quaternion already includes this alignment.
#
# Managed by the interactive grasp editor ("Edit grasp pose"). Values are the pick
# point clicked on the CAD surface with a surface-normal or part-Z approach + roll.
"""


def _fmt_num(value: float) -> str:
    """Compact fixed-point formatting used for the YAML numeric vectors."""
    v = float(value)
    if abs(v) < 1e-9:
        return "0.0"
    s = f"{v:.6f}".rstrip("0").rstrip(".")
    return s if "." in s else s + ".0"


def _fmt_vec(vals: Any) -> str:
    return "[" + ", ".join(_fmt_num(v) for v in vals) + "]"


def upsert_grasp(
    config: dict,
    bracket: str,
    tag: str,
    xyz_m: Any,
    quat_xyzw: Any,
    pregrasp_offset_m: Any,
    align_part_z: bool = False,
) -> dict:
    """Return ``config`` with ``grasps[bracket][tag]`` inserted/updated.

    Existing brackets/orientations are preserved; only the target entry is
    replaced. Input vectors are coerced to plain float lists.
    """
    config = dict(config) if config else {}
    grasps = dict(config.get("grasps") or {})
    bracket_map = dict(grasps.get(bracket) or {})
    bracket_map[tag] = {
        "grasp": {
            "xyz_m": [float(v) for v in xyz_m],
            "quat_xyzw": [float(v) for v in quat_xyzw],
        },
        "pregrasp_offset_m": [float(v) for v in pregrasp_offset_m],
        "align_part_z": bool(align_part_z),
    }
    grasps[bracket] = bracket_map
    config["grasps"] = grasps
    return config


def write_grasp_config(path: Path, config: dict) -> None:
    """Write ``config`` back to disk in the canonical inline-list layout.

    Uses a hand-rolled serializer (rather than ``yaml.safe_dump``) so grasp
    vectors stay on one line and the documented header comment is preserved.
    """
    grasps = config.get("grasps") or {}
    lines: List[str] = [_GRASP_CONFIG_HEADER.rstrip("\n"), "", "grasps:"]
    for bracket, orients in grasps.items():
        lines.append(f"  {bracket}:")
        for tag, data in (orients or {}).items():
            grasp = (data or {}).get("grasp", {}) or {}
            lines.append(f'    "{tag}":')
            lines.append("      grasp:")
            lines.append(f"        xyz_m: {_fmt_vec(grasp.get('xyz_m', [0.0, 0.0, 0.0]))}")
            lines.append(
                f"        quat_xyzw: {_fmt_vec(grasp.get('quat_xyzw', [0.0, 0.0, 0.0, 1.0]))}"
            )
            lines.append(
                f"      pregrasp_offset_m: {_fmt_vec(data.get('pregrasp_offset_m', [0.0, 0.0, 0.0]))}"
            )
            if data.get("align_part_z", False):
                lines.append("      align_part_z: true")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def get_grasp_candidates(bracket: str, grasp_config: dict) -> List[Tuple[str, dict]]:
    """Return ``[(orientation_label, grasp_data), ...]`` sorted by label."""
    bracket_data = grasp_config.get("grasps", {}).get(bracket, {})
    if not isinstance(bracket_data, dict):
        return []
    return sorted(bracket_data.items(), key=lambda kv: kv[0])


def quat_xyzw_to_rotation_matrix(quat_xyzw: np.ndarray) -> np.ndarray:
    """Convert an ``(x, y, z, w)`` quaternion to a 3x3 rotation matrix."""
    return Rotation.from_quat(quat_xyzw).as_matrix()


def create_frame_geometry(
    position: np.ndarray,
    rotation_matrix: np.ndarray,
    size: float = 0.02,
) -> List[o3d.geometry.LineSet]:
    """Build RGB coordinate-axis line segments at ``position`` (camera frame)."""
    origin_world = np.array(position, dtype=np.float64)
    x_world = origin_world + rotation_matrix @ np.array([size, 0.0, 0.0], dtype=np.float64)
    y_world = origin_world + rotation_matrix @ np.array([0.0, size, 0.0], dtype=np.float64)
    z_world = origin_world + rotation_matrix @ np.array([0.0, 0.0, size], dtype=np.float64)

    line_x = o3d.geometry.LineSet()
    line_x.points = o3d.utility.Vector3dVector(np.vstack([origin_world, x_world]))
    line_x.lines = o3d.utility.Vector2iVector(np.array([[0, 1]]))
    line_x.colors = o3d.utility.Vector3dVector(np.array([[1.0, 0.0, 0.0]]))

    line_y = o3d.geometry.LineSet()
    line_y.points = o3d.utility.Vector3dVector(np.vstack([origin_world, y_world]))
    line_y.lines = o3d.utility.Vector2iVector(np.array([[0, 1]]))
    line_y.colors = o3d.utility.Vector3dVector(np.array([[0.0, 1.0, 0.0]]))

    line_z = o3d.geometry.LineSet()
    line_z.points = o3d.utility.Vector3dVector(np.vstack([origin_world, z_world]))
    line_z.lines = o3d.utility.Vector2iVector(np.array([[0, 1]]))
    line_z.colors = o3d.utility.Vector3dVector(np.array([[0.0, 0.0, 1.0]]))

    return [line_x, line_y, line_z]


def get_centered_model_origin(stl_path: Path) -> np.ndarray:
    """Return the CAD centroid (after the CAD->camera flip) for ``stl_path``.

    Grasp coordinates are authored in the raw CAD frame; the pose pipeline
    works in a centred, flipped model frame, so grasp points must be shifted
    by this origin to line up with the solved pose.
    """
    mesh = o3d.io.read_triangle_mesh(str(stl_path))
    if mesh.is_empty():
        raise RuntimeError(f"Failed to load STL for grasp origin: {stl_path}")
    mesh.transform(RFIX_MODEL)
    return np.array(mesh.get_center(), dtype=np.float64)


def transform_model_point_to_centered_model(
    point: np.ndarray,
    model_center: np.ndarray,
) -> np.ndarray:
    """Map a raw-CAD point into the centred, flipped model frame."""
    point_h = np.ones(4, dtype=np.float64)
    point_h[:3] = point
    transformed = RFIX_MODEL @ point_h
    return transformed[:3] - model_center


def compute_grasp_pose(
    T_model_to_cam: np.ndarray,
    grasp_data: dict,
    model_center: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(T_grasp_cam, T_pregrasp_cam)`` as 4x4 grasp->camera transforms.

    The grasp/pre-grasp TCP poses are authored in the *raw CAD* frame
    (``xyz_m`` + ``quat_xyzw``), whereas the solved pose ``T_model_to_cam`` is
    expressed in the *centred, flipped* model frame the detector works in.
    This bridges the two conventions and returns full 6-DoF grasp and
    pre-grasp poses in the camera frame.

    The grasp math mirrors the tested legacy ``grasp_utils``: ``T_cad_grasp``
    is built directly from the raw quaternion and translation, and the
    pre-grasp is ``T_cad_grasp @ T_offset`` (offset along the grasp-local
    approach axis). Both are then composed through the CAD->centred-model
    bridge and the solved ``T_model_to_cam``.

    :func:`create_grasp_geometries` renders the same two transforms, so the
    debug markers match the pose a robot acts on.
    """
    grasp_xyz = np.array(grasp_data["grasp"]["xyz_m"], dtype=np.float64)
    grasp_quat = np.array(grasp_data["grasp"]["quat_xyzw"], dtype=np.float64)
    pregrasp_offset = np.array(grasp_data["pregrasp_offset_m"], dtype=np.float64)

    # CAD -> centred/flipped model frame: p_cm = RFIX_R @ p_cad - model_center.
    T_cm_cad = np.eye(4, dtype=np.float64)
    T_cm_cad[:3, :3] = RFIX_MODEL[:3, :3]
    T_cm_cad[:3, 3] = -np.asarray(model_center, dtype=np.float64)
    T_cam_cad = np.asarray(T_model_to_cam, dtype=np.float64) @ T_cm_cad

    # Grasp + pre-grasp in the raw CAD frame (legacy convention).
    T_cad_grasp = np.eye(4, dtype=np.float64)
    T_cad_grasp[:3, :3] = quat_xyzw_to_rotation_matrix(grasp_quat)
    T_cad_grasp[:3, 3] = grasp_xyz
    T_offset = np.eye(4, dtype=np.float64)
    T_offset[:3, 3] = pregrasp_offset
    T_cad_pregrasp = T_cad_grasp @ T_offset

    T_grasp_cam = T_cam_cad @ T_cad_grasp
    T_pregrasp_cam = T_cam_cad @ T_cad_pregrasp
    return T_grasp_cam, T_pregrasp_cam


def create_grasp_geometries(
    T_model_to_cam: np.ndarray,
    grasp_data: dict,
    model_center: np.ndarray,
) -> List[o3d.geometry.Geometry]:
    """Build grasp + pre-grasp markers and approach line in the camera frame.

    Uses :func:`compute_grasp_pose` so the drawn axes, spheres, and approach
    line reflect the exact grasp/pre-grasp poses returned to the robot
    (orientation included, pre-grasp offset applied in the grasp-local frame).
    """
    T_grasp_cam, T_pregrasp_cam = compute_grasp_pose(
        T_model_to_cam, grasp_data, model_center
    )
    grasp_world = T_grasp_cam[:3, 3]
    pregrasp_world = T_pregrasp_cam[:3, 3]

    frame_geoms = create_frame_geometry(grasp_world, T_grasp_cam[:3, :3], size=0.035)

    sphere_grasp = o3d.geometry.TriangleMesh.create_sphere(radius=0.010)
    sphere_grasp.translate(grasp_world)
    sphere_grasp.paint_uniform_color([1.0, 1.0, 0.0])

    sphere_pregrasp = o3d.geometry.TriangleMesh.create_sphere(radius=0.007)
    sphere_pregrasp.translate(pregrasp_world)
    sphere_pregrasp.paint_uniform_color([0.0, 1.0, 1.0])

    approach_line = o3d.geometry.LineSet()
    approach_line.points = o3d.utility.Vector3dVector(np.vstack([grasp_world, pregrasp_world]))
    approach_line.lines = o3d.utility.Vector2iVector(np.array([[0, 1]]))
    approach_line.colors = o3d.utility.Vector3dVector(np.array([[1.0, 0.5, 0.0]]))

    return frame_geoms + [sphere_grasp, sphere_pregrasp, approach_line]
