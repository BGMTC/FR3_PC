"""CAD-silhouette template generation for bracket pose matching.

A *template pack* is a set of 2D object silhouettes rendered from a CAD
mesh at many in-plane rotations about a chosen viewing axis. At runtime the
detector matches a live camera silhouette against these templates to recover
the bracket's orientation.

This module is framework-free: it does pure geometry (mesh loading, rotation,
projection, rasterisation) and pack I/O. Interactive tuning windows live in
:mod:`vision_stack.interactive`; RealSense capture lives in the CLI layer.

The on-disk ``.npz`` schema and ``color_thresholds.json`` layout are kept
byte-compatible with the legacy ``generate_templates.py`` so existing
downstream matchers can load packs produced here unchanged.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2 as cv
import numpy as np


# Default capture geometry. Legacy packs were generated at 640x480; keep it so
# runtime detection resolution stays consistent with existing packs.
DEFAULT_IMG_W = 640
DEFAULT_IMG_H = 480

# Angular sampling for the pack (degrees). Smaller = more templates, finer match.
DEFAULT_ANGLE_STEP_DEG = 2

# Angles at which a labelled debug silhouette is written for eyeballing.
SAVE_EXAMPLES_AT = (-180, -90, 0, 90, 180)

# Fallbacks when no RealSense is present.
DEFAULT_F = 600.0
DEFAULT_Z_REF = 0.60

# CAD -> camera convention: flip Y and Z (180 deg about X). Matches legacy
# ``Rfix_model`` so silhouettes are rendered the same way up.
_R_FIX = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], np.float32)

# Bracket folder name -> STL filename. Folder names match templates/<bracket>/.
BRACKET_STL_FILENAMES = {
    "1bracket": "1bracket.STL",
    "2bracket_curved": "2bracket(curved).STL",
    "3bracket_planar": "3bracket(planar).STL",
    "4bracket_sidestay": "4bracket(sidestay).STL",
}


# ---------------------------------------------------------------------------
# Rotation / projection helpers
# ---------------------------------------------------------------------------


def rotx(theta_deg: float) -> np.ndarray:
    t = math.radians(theta_deg)
    c, s = math.cos(t), math.sin(t)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], np.float32)


def roty(theta_deg: float) -> np.ndarray:
    t = math.radians(theta_deg)
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], np.float32)


def rotz(theta_deg: float) -> np.ndarray:
    t = math.radians(theta_deg)
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], np.float32)


def view_to_axis(axis: str, sign: int) -> np.ndarray:
    """Rotation that points the model's ``axis`` toward the camera.

    ``axis`` is one of ``"x"``, ``"y"``, ``"z"``; ``sign`` is ``+1`` or ``-1``.
    Templates then spin about the view (Z) axis on top of this base pose.
    """
    axis = (axis or "z").lower()
    sgn = 1 if int(sign) >= 0 else -1
    if axis == "z":
        return rotx(0.0 if sgn > 0 else 180.0).astype(np.float32)
    if axis == "x":
        return roty(-90.0 if sgn > 0 else 90.0).astype(np.float32)
    if axis == "y":
        return rotx(90.0 if sgn > 0 else -90.0).astype(np.float32)
    return np.eye(3, dtype=np.float32)


def rotation_for_angle(axis: str, sign: int, angle_deg: float) -> np.ndarray:
    """Full model->camera rotation: spin ``angle_deg`` about the view axis."""
    return rotz(float(angle_deg)) @ view_to_axis(axis, sign)


def euler_yaw_pitch_roll(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Compose a rotation from yaw (Z), pitch (X), roll (Y) in degrees.

    Used to define an arbitrary, non-axis-aligned base orientation.
    """
    return (rotz(yaw_deg) @ rotx(pitch_deg) @ roty(roll_deg)).astype(np.float32)


def project_points(K: np.ndarray, xyz: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pinhole-project camera-space points. Returns ``(uv, Z)``."""
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    z = np.where(z <= 1e-6, 1e-6, z)
    u = K[0, 0] * x / z + K[0, 2]
    v = K[1, 1] * y / z + K[1, 2]
    return np.stack([u, v], 1), z


def rasterise_silhouette(
    img_w: int,
    img_h: int,
    K: np.ndarray,
    v_cam: np.ndarray,
    faces: np.ndarray,
) -> np.ndarray:
    """Fill every visible triangle to produce a filled binary silhouette."""
    mask = np.zeros((img_h, img_w), np.uint8)
    for tri in faces:
        verts = v_cam[tri]
        if np.any(verts[:, 2] <= 1e-4):
            continue
        pts2d, _ = project_points(K, verts)
        poly = pts2d.astype(np.int32).reshape(-1, 1, 2)
        cv.fillPoly(mask, [poly], 255)
    return mask


def extract_edge_points(mask: np.ndarray) -> np.ndarray:
    """Return the largest external contour of ``mask`` as ``Nx2`` float32."""
    cnts, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    if not cnts:
        return np.zeros((0, 2), np.float32)
    cnt = max(cnts, key=cv.contourArea)
    return cnt[:, 0, :].astype(np.float32)


def make_montage(
    images: List[np.ndarray],
    cols: int = 6,
    pad: int = 6,
    bg: int = 20,
) -> Optional[np.ndarray]:
    """Tile ``images`` into a single grid image (for quick visual review)."""
    if not images:
        return None
    h, w = images[0].shape[:2]
    rows = int(math.ceil(len(images) / cols))
    out = np.full(
        (rows * h + (rows + 1) * pad, cols * w + (cols + 1) * pad, 3), bg, np.uint8
    )
    i = 0
    for r in range(rows):
        for c in range(cols):
            if i >= len(images):
                break
            y0 = r * h + (r + 1) * pad
            x0 = c * w + (c + 1) * pad
            im = images[i]
            if im.ndim == 2:
                im = cv.cvtColor(im, cv.COLOR_GRAY2BGR)
            out[y0 : y0 + h, x0 : x0 + w] = im
            i += 1
    return out


# ---------------------------------------------------------------------------
# Mesh + intrinsics
# ---------------------------------------------------------------------------


def load_mesh_centered(stl_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load an STL, apply the CAD->camera flip, and centre it on its centroid.

    Returns ``(vertices, faces)`` as ``float32`` (N,3) and ``int32`` (M,3).
    Raises ``FileNotFoundError`` / ``ValueError`` on bad input.
    """
    stl_path = Path(stl_path)
    if not stl_path.is_file():
        raise FileNotFoundError(f"STL not found: {stl_path}")

    import trimesh

    mesh = trimesh.load(str(stl_path), force="mesh")
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    if verts.size == 0 or faces.size == 0:
        raise ValueError(f"No triangles read from: {stl_path}")

    verts = verts @ _R_FIX.T
    verts = verts - verts.mean(axis=0, keepdims=True)
    return verts, faces


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole intrinsics for a fixed capture resolution."""

    img_w: int
    img_h: int
    fx: float
    fy: float
    cx: float
    cy: float

    def matrix(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            np.float32,
        )

    @classmethod
    def default(
        cls,
        img_w: int = DEFAULT_IMG_W,
        img_h: int = DEFAULT_IMG_H,
        f: float = DEFAULT_F,
    ) -> "CameraIntrinsics":
        return cls(img_w, img_h, f, f, img_w / 2.0, img_h / 2.0)


@dataclass(frozen=True)
class CameraSettings:
    """Camera lock metadata persisted alongside a pack (informational)."""

    lock_exposure: bool = False
    exposure_value: float = 150.0
    lock_wb: bool = False
    wb_value: float = 4600.0


# ---------------------------------------------------------------------------
# Template pack generation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Orientation:
    """A pack's base orientation. Templates spin about the view Z on top of it.

    Two flavours:

    * ``axis`` — the model's ``+X/-X/+Y/-Y/+Z/-Z`` axis faces the camera.
    * ``free`` — an arbitrary ``r_base`` matrix (e.g. from yaw/pitch/roll) that
      is not aligned with any of the six axes.
    """

    mode: str
    axis: str = ""
    sign: int = 0
    r_base: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float32))

    @classmethod
    def from_axis(cls, axis: str, sign: int) -> "Orientation":
        axis = (axis or "z").lower()
        sgn = 1 if int(sign) >= 0 else -1
        return cls("axis", axis, sgn, view_to_axis(axis, sgn))

    @classmethod
    def free(cls, r_base: np.ndarray) -> "Orientation":
        return cls("free", "", 0, np.asarray(r_base, dtype=np.float32).reshape(3, 3))

    @property
    def tag(self) -> str:
        if self.mode == "free":
            return "free"
        return f"{'+' if self.sign > 0 else '-'}{self.axis.upper()}"


@dataclass(frozen=True)
class TemplatePack:
    """In-memory result of a template generation run."""

    bracket: str
    rotation_mode: str
    rotation_axis: str
    rotation_sign: int
    r_base: np.ndarray
    intrinsics: CameraIntrinsics
    z_ref: float
    theta_deg: np.ndarray
    edge_points: List[np.ndarray]
    hsv_low: Tuple[int, int, int]
    hsv_high: Tuple[int, int, int]
    settings: CameraSettings = field(default_factory=CameraSettings)

    @property
    def axis_tag(self) -> str:
        if self.rotation_mode == "free":
            return "free"
        return f"{'+' if self.rotation_sign > 0 else '-'}{self.rotation_axis.upper()}"

    @property
    def num_templates(self) -> int:
        return len(self.edge_points)


def _object_array(list_of_arrays: List[np.ndarray]) -> np.ndarray:
    arr = np.empty(len(list_of_arrays), dtype=object)
    for i, a in enumerate(list_of_arrays):
        arr[i] = a
    return arr


def generate_template_pack(
    bracket: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    orientation: Orientation,
    intrinsics: CameraIntrinsics,
    z_ref: float,
    hsv_low: Tuple[int, int, int],
    hsv_high: Tuple[int, int, int],
    settings: Optional[CameraSettings] = None,
    angle_step_deg: int = DEFAULT_ANGLE_STEP_DEG,
    progress: Optional[Callable[[int, int], None]] = None,
) -> Tuple[TemplatePack, Dict[int, np.ndarray], Optional[np.ndarray]]:
    """Render silhouettes over a full 360 deg spin about the view axis.

    Works for both axis-aligned and free ``orientation``: each template is
    ``rotz(theta) @ orientation.r_base``. Returns ``(pack, debug_examples,
    montage)`` where ``debug_examples`` maps a subset of angles to labelled
    preview images and ``montage`` is a grid of previews for a quick sanity
    check.
    """
    settings = settings or CameraSettings()
    k = intrinsics.matrix()
    img_w, img_h = intrinsics.img_w, intrinsics.img_h
    t_cam = np.array([0.0, 0.0, float(z_ref)], np.float32)
    r_base = np.asarray(orientation.r_base, dtype=np.float32).reshape(3, 3)
    tag = orientation.tag

    angles = list(range(-180, 181, int(angle_step_deg)))
    edge_points: List[np.ndarray] = []
    theta: List[float] = []
    examples: Dict[int, np.ndarray] = {}
    previews: List[np.ndarray] = []

    total = len(angles)
    for i, ang in enumerate(angles):
        r = rotz(float(ang)) @ r_base
        v_cam = (vertices @ r.T) + t_cam
        mask = rasterise_silhouette(img_w, img_h, k, v_cam, faces)
        pts = extract_edge_points(mask)
        edge_points.append(pts)
        theta.append(float(ang))

        if ang in SAVE_EXAMPLES_AT:
            vis = cv.cvtColor(mask, cv.COLOR_GRAY2BGR)
            if pts.shape[0] > 0:
                cv.polylines(vis, [pts.astype(np.int32)], True, (0, 255, 0), 2)
            cv.putText(
                vis,
                f"{tag}  theta={ang:+d} deg",
                (16, 32),
                cv.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 174, 239),
                2,
                cv.LINE_AA,
            )
            examples[ang] = vis

        if ang % 20 == 0:
            vis = cv.cvtColor(mask, cv.COLOR_GRAY2BGR)
            cv.putText(
                vis,
                f"{ang:+d}",
                (12, 28),
                cv.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 174, 239),
                2,
                cv.LINE_AA,
            )
            previews.append(vis)

        if progress is not None:
            progress(i + 1, total)

    pack = TemplatePack(
        bracket=bracket,
        rotation_mode=orientation.mode,
        rotation_axis=orientation.axis,
        rotation_sign=int(orientation.sign),
        r_base=r_base,
        intrinsics=intrinsics,
        z_ref=float(z_ref),
        theta_deg=np.array(theta, np.float32),
        edge_points=edge_points,
        hsv_low=tuple(int(v) for v in hsv_low),
        hsv_high=tuple(int(v) for v in hsv_high),
        settings=settings,
    )
    montage = make_montage(previews, cols=6, pad=6, bg=20)
    return pack, examples, montage


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def _pack_filename(pack: TemplatePack) -> str:
    return f"template_pack_{pack.bracket}_{pack.axis_tag}.npz"


def save_template_pack(
    pack: TemplatePack,
    out_dir: Path,
    debug_examples: Optional[Dict[int, np.ndarray]] = None,
    montage: Optional[np.ndarray] = None,
) -> Dict[str, Path]:
    """Write the ``.npz`` pack, update ``color_thresholds.json``, save debug.

    Returns a dict of the written paths. The JSON is merged into any existing
    file so unrelated keys (e.g. ``yoloe_prompt``) are preserved.
    """
    out_dir = Path(out_dir)
    dbg_dir = out_dir / "debug"
    dbg_dir.mkdir(parents=True, exist_ok=True)

    intr = pack.intrinsics
    pack_path = out_dir / _pack_filename(pack)

    np.savez_compressed(
        pack_path,
        bracket=np.array([pack.bracket]),
        rotation_mode=np.array([pack.rotation_mode]),
        rotation_axis=np.array([pack.rotation_axis]),
        rotation_sign=np.array([int(pack.rotation_sign)], np.int32),
        R_base=np.asarray(pack.r_base, np.float32).reshape(3, 3),
        edge_points=_object_array(pack.edge_points),
        theta_deg=pack.theta_deg.astype(np.float32),
        img_w=np.array([intr.img_w], np.int32),
        img_h=np.array([intr.img_h], np.int32),
        fx=np.array([intr.fx], np.float32),
        fy=np.array([intr.fy], np.float32),
        cx=np.array([intr.cx], np.float32),
        cy=np.array([intr.cy], np.float32),
        Z_ref=np.array([pack.z_ref], np.float32),
        hsv_low=np.array(pack.hsv_low, np.int32),
        hsv_high=np.array(pack.hsv_high, np.int32),
        lock_exposure=np.array([int(pack.settings.lock_exposure)], np.int32),
        exposure_value=np.array([float(pack.settings.exposure_value)], np.float32),
        lock_wb=np.array([int(pack.settings.lock_wb)], np.int32),
        wb_value=np.array([float(pack.settings.wb_value)], np.float32),
    )

    json_path = out_dir / "color_thresholds.json"
    meta: Dict = {}
    if json_path.is_file():
        try:
            meta = json.loads(json_path.read_text())
        except (OSError, ValueError):
            meta = {}
    meta.update(
        {
            "bracket": pack.bracket,
            "rotation_mode": pack.rotation_mode,
            "hsv_low": list(pack.hsv_low),
            "hsv_high": list(pack.hsv_high),
            "lock_exposure": bool(pack.settings.lock_exposure),
            "exposure_value": float(pack.settings.exposure_value),
            "lock_wb": bool(pack.settings.lock_wb),
            "wb_value": float(pack.settings.wb_value),
            "spin_about": "view_z",
            "img_w": intr.img_w,
            "img_h": intr.img_h,
            "fx": float(intr.fx),
            "fy": float(intr.fy),
            "cx": float(intr.cx),
            "cy": float(intr.cy),
            "Z_ref": float(pack.z_ref),
        }
    )
    if pack.rotation_mode == "axis":
        meta["rotation_axis"] = pack.rotation_axis
        meta["rotation_sign"] = int(pack.rotation_sign)
        meta.pop("R_base", None)
    else:
        meta["R_base"] = np.asarray(pack.r_base, np.float32).reshape(3, 3).tolist()
        meta.pop("rotation_axis", None)
        meta.pop("rotation_sign", None)
    json_path.write_text(json.dumps(meta, indent=2))

    written = {"pack": pack_path, "json": json_path}

    if debug_examples:
        for ang, img in debug_examples.items():
            p = dbg_dir / f"template_{pack.axis_tag}_theta{ang:+d}.png"
            cv.imwrite(str(p), img)
    if montage is not None:
        montage_path = dbg_dir / f"templates_montage_{pack.axis_tag}.png"
        cv.imwrite(str(montage_path), montage)
        written["montage"] = montage_path

    written["debug_dir"] = dbg_dir
    return written


def find_bracket_stl(bracket: str, search_roots: List[Path]) -> Optional[Path]:
    """Locate a bracket's STL file within any of ``search_roots``.

    Uses :data:`BRACKET_STL_FILENAMES` for known brackets; also tries a
    ``<bracket>.STL`` fallback. Returns the first match or ``None``.
    """
    candidates = []
    known = BRACKET_STL_FILENAMES.get(bracket)
    if known:
        candidates.append(known)
    candidates.append(f"{bracket}.STL")

    for root in search_roots:
        root = Path(root)
        for name in candidates:
            p = root / name
            if p.is_file():
                return p
    return None
