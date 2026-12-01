"""Bracket detection: 2D silhouette matching + 3D pose refinement.

Given a live RGB-D capture and a set of CAD-silhouette template packs (see
:mod:`vision_stack.core.templates`), this module recovers a bracket's class,
in-plane orientation and full 6-DoF pose:

1. **2D stage** — segment the scene (HSV), then match the mask against every
   pack's silhouettes with a coarse-then-fine angle scan scored by
   silhouette IoU/coverage. The best pack yields the bracket, orientation
   tag, in-plane angle and image position.
2. **3D stage** — back-project the 2D match to a seed pose (using the pack's
   stored rotation prior and depth-derived range), then run multiscale ICP
   (point-to-plane, Huber loss, rotation gates) of the CAD point cloud
   against the scene point cloud. A projected-mask consistency gate rejects
   poses whose rendered silhouette disagrees with the segmentation.

This module is framework-free (NumPy / OpenCV / Open3D / SciPy) and does no
GUI work; interactive review + pose overlay windows live in
:mod:`vision_stack.interactive`. The template ``.npz`` schema is the one
produced by :mod:`vision_stack.core.templates`.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2 as cv
import numpy as np
import open3d as o3d

from vision_stack.core.segmentation import HsvSegmenter, HsvThresholds
from vision_stack.core.templates import rotz, view_to_axis


# ---------------------------------------------------------------------------
# 2D matching parameters
# ---------------------------------------------------------------------------

MIN_MASK_AREA = 1500
COARSE_ANGLE_STEP = 10
FINE_ANGLE_WINDOW = 8
TOP_K = 5
DEBUG_TOP_CANDIDATES = 5
TRANSLATION_NUDGE = 3
NUDGE_STEP = 1
AREA_MIN_VALID_TEMPLATE_FRAC = 0.25
MIN_INLIER_FOR_2D_ACCEPT = 0.08

# ---------------------------------------------------------------------------
# 3D refinement parameters
# ---------------------------------------------------------------------------

VOXEL_SIZE = 0.0025
DEPTH_TRUNC_M = 1.0

ICP_LEVELS: List[Dict[str, Any]] = [
    {
        "name": "coarse",
        "voxel": VOXEL_SIZE * 2.0,
        "dist": VOXEL_SIZE * 9.0,
        "roi_pad": None,
        "max_rot_deg": 55.0,
        "min_fitness": 0.03,
        "max_iter": 80,
    },
    {
        "name": "medium",
        "voxel": VOXEL_SIZE,
        "dist": VOXEL_SIZE * 5.0,
        "roi_pad": 0.05,
        "max_rot_deg": 40.0,
        "min_fitness": 0.05,
        "max_iter": 40,
    },
    {
        "name": "fine",
        "voxel": VOXEL_SIZE / 2.0,
        "dist": VOXEL_SIZE * 1.8,
        "roi_pad": 0.04,
        "max_rot_deg": 30.0,
        "min_fitness": 0.08,
        "max_iter": 30,
    },
]

ICP_MIN_FINAL_FITNESS = 0.10
PCD_AVG_FRAMES = 15
PCD_MIN_VALID_DEPTH_M = 0.10
PCD_MAX_VALID_DEPTH_M = 2.50
SCALE_MIN_OK = 0.70
SCALE_MAX_OK = 1.40
MAX_3D_RETRIES = 2
REQUIRE_FINE_STAGE_ACCEPTED = True

COARSE_EARLY_STOP_FITNESS = 0.90
COARSE_EARLY_STOP_RMSE = 0.010
COARSE_EARLY_STOP_ROT_ERR_DEG = 10.0
MEDIUM_EARLY_STOP_FITNESS = 0.80
MEDIUM_EARLY_STOP_RMSE = 0.006
MEDIUM_EARLY_STOP_ROT_ERR_DEG = 12.0

CONSISTENCY_GATE_ENABLED = True
CONSISTENCY_MIN_COVERAGE = 0.90


# ---------------------------------------------------------------------------
# Segmentation helper
# ---------------------------------------------------------------------------


def segment_hsv(
    image_bgr: np.ndarray,
    hsv_low,
    hsv_high,
    min_area: int = MIN_MASK_AREA,
) -> np.ndarray:
    """Return the largest-contour HSV mask as a ``uint8`` array.

    Thin wrapper over :class:`HsvSegmenter` so the detector's mask matches
    template generation exactly (same morphology + min-area rules).
    """
    thresholds = HsvThresholds(
        low=tuple(int(v) for v in hsv_low),
        high=tuple(int(v) for v in hsv_high),
    )
    seg = HsvSegmenter(thresholds=thresholds, min_area_px=int(min_area))
    return seg.segment(image_bgr).data


# ---------------------------------------------------------------------------
# Template pack loading
# ---------------------------------------------------------------------------


def load_template_pack(
    path: str,
) -> Tuple[List[Tuple[float, np.ndarray, Optional[Tuple[float, float]]]], Tuple[int, int, float, float, float, float, float]]:
    """Load a ``.npz`` pack into ``(bank, dims)``.

    ``bank`` is ``[(theta_deg, edge_points_Nx2, centroid_uv_or_None), ...]``
    and ``dims`` is ``(W, H, fx, fy, cx, cy, Z_ref)``.
    """
    path = str(path)
    if not Path(path).is_file():
        raise FileNotFoundError(f"Missing template pack: {path}")
    npz = np.load(path, allow_pickle=True)
    edge_points = list(npz["edge_points"])
    theta_deg = npz["theta_deg"].astype(float)
    W, H = int(npz["img_w"][0]), int(npz["img_h"][0])
    fx, fy = float(npz["fx"][0]), float(npz["fy"][0])
    cx, cy = float(npz["cx"][0]), float(npz["cy"][0])
    z_ref = float(npz["Z_ref"][0])

    bank: List[Tuple[float, np.ndarray, Optional[Tuple[float, float]]]] = []
    for th, pts in zip(theta_deg, edge_points):
        pts = np.asarray(pts, dtype=np.float32)
        if pts.shape[0] == 0:
            bank.append((float(th), pts, None))
        else:
            u0 = float(pts[:, 0].mean())
            v0 = float(pts[:, 1].mean())
            bank.append((float(th), pts, (u0, v0)))
    return bank, (W, H, fx, fy, cx, cy, z_ref)


def _pack_tag_from_path(pack_path: Path, bracket: str) -> str:
    """Extract the orientation tag (e.g. ``+X``, ``free``) from a pack name."""
    stem = Path(pack_path).stem  # template_pack_<bracket>_<tag>
    prefix = f"template_pack_{bracket}_"
    if stem.startswith(prefix):
        return stem[len(prefix):]
    return stem.rsplit("_", 1)[-1]


def load_pack_entries(
    brackets: List[str],
    templates_root: Path,
    log: Callable[[str], None] = print,
) -> List[Dict[str, Any]]:
    """Build a flat list of pack entries across ``brackets``.

    Each entry is a dict with keys ``bracket, tag, pack_path, thresholds,
    bank, dims``. Skips brackets missing packs or a ``color_thresholds.json``.
    """
    import json

    templates_root = Path(templates_root)
    entries: List[Dict[str, Any]] = []
    for bracket in brackets:
        folder = templates_root / bracket
        pack_list = sorted(folder.glob(f"template_pack_{bracket}_*.npz"))
        if not pack_list:
            log(f"[WARN] No packs found for bracket '{bracket}'. Skipping.")
            continue
        json_path = folder / "color_thresholds.json"
        if not json_path.is_file():
            log(f"[WARN] Skipping '{bracket}': missing {json_path.name}")
            continue
        try:
            meta = json.loads(json_path.read_text())
            thresholds = {
                "hsv_low": tuple(int(v) for v in meta["hsv_low"]),
                "hsv_high": tuple(int(v) for v in meta["hsv_high"]),
                "lock_exposure": bool(meta.get("lock_exposure", True)),
                "exposure_value": float(meta.get("exposure_value", 150.0)),
                "lock_wb": bool(meta.get("lock_wb", True)),
                "wb_value": float(meta.get("wb_value", 3800.0)),
            }
        except (OSError, ValueError, KeyError) as exc:
            log(f"[WARN] Skipping '{bracket}': bad thresholds ({exc})")
            continue

        for pack_path in pack_list:
            tag = _pack_tag_from_path(pack_path, bracket)
            try:
                bank, dims = load_template_pack(str(pack_path))
            except Exception as exc:
                log(f"[WARN] Failed to load pack '{pack_path}': {exc}")
                continue
            entries.append(
                {
                    "bracket": bracket,
                    "tag": tag,
                    "pack_path": str(pack_path),
                    "thresholds": thresholds,
                    "bank": bank,
                    "dims": dims,
                }
            )
            log(f"[INFO] Loaded {bracket}:{tag} -> {dims[0]}x{dims[1]}, |templates|={len(bank)}")
    return entries


# ---------------------------------------------------------------------------
# 2D silhouette matching
# ---------------------------------------------------------------------------


def _centroid_from_mask(mask: np.ndarray) -> Optional[Tuple[float, float]]:
    m = cv.moments(mask, binaryImage=True)
    if m["m00"] <= 1e-6:
        return None
    return (m["m10"] / m["m00"], m["m01"] / m["m00"])


def mask_anchor_points(mask: np.ndarray) -> List[Tuple[float, float]]:
    """Candidate template-centre anchors: centroid, bbox/min-rect centres, image centre."""
    h, w = mask.shape[:2]
    anchors: List[Tuple[float, float]] = []

    cen = _centroid_from_mask(mask)
    if cen is not None:
        anchors.append((float(cen[0]), float(cen[1])))

    cnts, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if cnts:
        big = max(cnts, key=cv.contourArea)
        x, y, bw, bh = cv.boundingRect(big)
        anchors.append((float(x + bw * 0.5), float(y + bh * 0.5)))
        rect = cv.minAreaRect(big)
        anchors.append((float(rect[0][0]), float(rect[0][1])))

    anchors.append((float(w) * 0.5, float(h) * 0.5))

    uniq: List[Tuple[float, float]] = []
    seen = set()
    for u, v in anchors:
        key = (int(round(u)), int(round(v)))
        if key in seen:
            continue
        seen.add(key)
        uniq.append((u, v))
    return uniq


def area_score_template_at_center(
    mask_scene: np.ndarray,
    templ_pts: np.ndarray,
    templ_center: Optional[Tuple[float, float]],
    target_center: Tuple[float, float],
    scene_area_px: Optional[int] = None,
) -> Tuple[float, float]:
    """Silhouette-overlap cost + coverage of a template placed at a centre.

    Cost = ``(1 - IoU) + 0.35 * (1 - coverage)`` (lower is better); coverage
    is intersection over scene area. Returns ``(cost, coverage)``.
    """
    if templ_center is None or templ_pts.shape[0] == 0:
        return 1e9, 0.0

    du = float(target_center[0]) - float(templ_center[0])
    dv = float(target_center[1]) - float(templ_center[1])
    pts = templ_pts + np.array([du, dv], np.float32)

    h, w = mask_scene.shape
    valid = (
        (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
    )
    n_all = int(pts.shape[0])
    n_valid = int(valid.sum())
    if n_all <= 0:
        return 1e9, 0.0

    frac_valid = n_valid / float(n_all)
    if frac_valid < AREA_MIN_VALID_TEMPLATE_FRAC or n_valid < 30:
        return 1e9, 0.0

    templ_mask = np.zeros_like(mask_scene)
    poly = np.round(pts).astype(np.int32).reshape(-1, 1, 2)
    cv.fillPoly(templ_mask, [poly], 255)

    scene_bin = mask_scene > 0
    templ_bin = templ_mask > 0
    inter = int(np.count_nonzero(scene_bin & templ_bin))
    union = int(np.count_nonzero(scene_bin | templ_bin))
    scene_area = int(scene_area_px) if scene_area_px is not None else int(np.count_nonzero(scene_bin))
    if union <= 0 or scene_area <= 0:
        return 1e9, 0.0

    iou = float(inter) / float(union)
    coverage = float(inter) / float(scene_area)
    area_cost = (1.0 - iou) + 0.35 * (1.0 - coverage)
    return area_cost, coverage


def local_nudge_refine_area(
    mask_scene: np.ndarray,
    templ_pts: np.ndarray,
    templ_center: Optional[Tuple[float, float]],
    target_center: Tuple[float, float],
    scene_area_px: Optional[int] = None,
    nudge: int = TRANSLATION_NUDGE,
    step: int = NUDGE_STEP,
) -> Tuple[float, float, float, float]:
    """Refine placement by searching a small translation window. Returns ``(u, v, cost, coverage)``."""
    if templ_center is None or templ_pts.shape[0] == 0:
        return target_center[0], target_center[1], 1e9, 0.0

    u0, v0 = target_center
    best = (1e9, 0.0, (u0, v0))
    for du in range(-nudge, nudge + 1, step):
        for dv in range(-nudge, nudge + 1, step):
            sc, cov = area_score_template_at_center(
                mask_scene, templ_pts, templ_center, (u0 + du, v0 + dv), scene_area_px=scene_area_px
            )
            if (sc < best[0]) or (np.isclose(sc, best[0]) and cov > best[1]):
                best = (sc, cov, (u0 + du, v0 + dv))

    sc, cov, (ub, vb) = best
    return ub, vb, sc, cov


def _empty_result(entry: Dict[str, Any], dims: Tuple) -> Dict[str, Any]:
    Wb, Hb, _fx, _fy, pack_cx, pack_cy, z_ref = dims
    return {
        "bracket": entry["bracket"], "tag": entry["tag"], "pack_path": entry["pack_path"],
        "best_sc": 1e9, "inlier": 0.0, "best_th": 0.0, "du": 0.0, "dv": 0.0,
        "best_pts": np.zeros((0, 2), np.float32),
        "Wb": Wb, "Hb": Hb,
        "hsv_low": entry["thresholds"]["hsv_low"], "hsv_high": entry["thresholds"]["hsv_high"],
        "pack_cx": pack_cx, "pack_cy": pack_cy, "Z_ref": z_ref,
    }


def evaluate_packs_on_capture(
    pack_entries: List[Dict[str, Any]],
    color_capture: np.ndarray,
    log: Callable[[str], None] = print,
) -> List[Dict[str, Any]]:
    """Score every pack against ``color_capture`` and return per-pack results."""
    results: List[Dict[str, Any]] = []
    for entry in pack_entries:
        b = entry["bracket"]
        tag = entry["tag"]
        bank = entry["bank"]
        dims = entry["dims"]
        (Wb, Hb, _fx, _fy, _pack_cx, _pack_cy, _z_ref) = dims
        hsv_low = entry["thresholds"]["hsv_low"]
        hsv_high = entry["thresholds"]["hsv_high"]

        log(f"[{b}:{tag}] Evaluating...")

        color_b = cv.resize(color_capture, (Wb, Hb), interpolation=cv.INTER_AREA)
        mask_b = segment_hsv(color_b, hsv_low, hsv_high)
        if mask_b.sum() == 0:
            log(f"[{b}:{tag}] Segmentation empty; skipping.")
            results.append(_empty_result(entry, dims))
            continue

        scene_area_px = int(np.count_nonzero(mask_b))
        anchor_pts = mask_anchor_points(mask_b)
        if not anchor_pts:
            log(f"[{b}:{tag}] No anchor points; skipping.")
            results.append(_empty_result(entry, dims))
            continue

        cand = []
        for th, pts, center in bank:
            if int(th) % COARSE_ANGLE_STEP != 0:
                continue
            best_sc_seed = 1e9
            best_cov_seed = 0.0
            best_seed = anchor_pts[0]
            for (u_seed, v_seed) in anchor_pts:
                sc, cov = area_score_template_at_center(
                    mask_b, pts, center, (u_seed, v_seed), scene_area_px=scene_area_px
                )
                if sc < best_sc_seed:
                    best_sc_seed = sc
                    best_cov_seed = cov
                    best_seed = (u_seed, v_seed)
            cand.append((best_sc_seed, th, pts, center, best_seed, best_cov_seed))
        if not cand:
            log(f"[{b}:{tag}] No coarse candidates.")
            results.append(_empty_result(entry, dims))
            continue
        cand.sort(key=lambda x: x[0])
        top = cand[:TOP_K]

        coarse_preview = ", ".join(
            f"{th:+.1f}:{sc:.3f},cov={cov:.3f}"
            for (sc, th, _pts, _center, _seed, cov) in cand[:DEBUG_TOP_CANDIDATES]
        )
        log(f"[{b}:{tag}] coarse top -> {coarse_preview}")

        fine_all = []
        for _sc0, th0, pts0, _center0, (u_seed, v_seed), _cov0 in top:
            fine_angles = [(th, pts, center) for (th, pts, center) in bank if abs(th - th0) <= FINE_ANGLE_WINDOW]
            best_local = (1e9, th0, (u_seed, v_seed), pts0, 0.0)
            for (th, pts, center) in fine_angles:
                ub, vb, sc, cov = local_nudge_refine_area(
                    mask_b, pts, center, (u_seed, v_seed), scene_area_px=scene_area_px
                )
                if sc < best_local[0]:
                    best_local = (sc, th, (ub, vb), pts, cov)
            fine_all.append(best_local)
        fine_all.sort(key=lambda x: x[0])

        best_sc, best_th, (u_best, v_best), best_pts, best_cov = fine_all[0]
        du = u_best - float(best_pts[:, 0].mean()) if best_pts.shape[0] > 0 else 0.0
        dv = v_best - float(best_pts[:, 1].mean()) if best_pts.shape[0] > 0 else 0.0
        best_pts_shifted = best_pts.copy()
        if best_pts_shifted.shape[0] > 0:
            best_pts_shifted = best_pts_shifted + np.array([du, dv], dtype=np.float32)

        results.append(
            {
                "bracket": b, "tag": tag, "pack_path": entry["pack_path"],
                "best_sc": best_sc, "inlier": float(best_cov),
                "best_th": best_th, "du": du, "dv": dv,
                "best_pts": best_pts_shifted.astype(np.float32),
                "Wb": Wb, "Hb": Hb, "hsv_low": hsv_low, "hsv_high": hsv_high,
                "pack_cx": _pack_cx, "pack_cy": _pack_cy, "Z_ref": _z_ref,
            }
        )
        log(f"[{b}:{tag}] score={best_sc:.3f}  inliers={best_cov:.3f}  theta={best_th:.1f}")

    return results


def choose_best_candidate(results: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Pick the lowest-cost viable, confident match (tie-broken by coverage)."""
    if not results:
        return None
    viable = [
        r for r in results
        if r.get("best_pts") is not None
        and r["best_pts"].shape[0] > 0
        and r.get("best_sc", 1e9) < 1e8
    ]
    if not viable:
        return None
    confident = [r for r in viable if float(r.get("inlier", 0.0)) >= MIN_INLIER_FOR_2D_ACCEPT]
    if not confident:
        return None
    return sorted(confident, key=lambda r: (float(r.get("best_sc", 1e9)), -float(r.get("inlier", 0.0))))[0]


# ---------------------------------------------------------------------------
# Point-cloud helpers
# ---------------------------------------------------------------------------


def has_points(pcd: o3d.geometry.PointCloud, min_pts: int = 50) -> bool:
    return (pcd is not None) and (len(pcd.points) >= min_pts)


def safe_voxel_down(pcd: o3d.geometry.PointCloud, voxel: float, min_pts: int = 50) -> o3d.geometry.PointCloud:
    if not has_points(pcd, 1):
        return o3d.geometry.PointCloud()
    out = pcd.voxel_down_sample(max(voxel, 1e-6))
    if not has_points(out, min_pts):
        return pcd
    return out


def safe_estimate_and_orient_normals(
    pcd: o3d.geometry.PointCloud,
    radius: float,
    max_nn: int = 50,
    k_consistent: int = 50,
) -> bool:
    if not has_points(pcd, 3):
        return False
    try:
        pcd.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=max(radius, 1e-4), max_nn=max_nn)
        )
        if len(pcd.normals) != len(pcd.points) or len(pcd.normals) == 0:
            return False
        k_eff = min(k_consistent, max(3, len(pcd.points) - 1))
        pcd.orient_normals_consistent_tangent_plane(k=k_eff)
        return len(pcd.normals) == len(pcd.points)
    except Exception:
        return False


def build_model_icp_cache(model_pcd: o3d.geometry.PointCloud) -> Dict[str, o3d.geometry.PointCloud]:
    cache: Dict[str, o3d.geometry.PointCloud] = {}
    for lvl in ICP_LEVELS:
        name = str(lvl["name"])
        voxel = float(lvl["voxel"])
        m = safe_voxel_down(model_pcd, voxel)
        if has_points(m, 40):
            rad = max(voxel * 3.0, 1e-4)
            if safe_estimate_and_orient_normals(m, radius=rad, max_nn=50) and has_points(m, 40):
                cache[name] = m
    return cache


def rotation_delta_deg(R_ref: np.ndarray, R_test: np.ndarray) -> float:
    dR = R_ref.T @ R_test
    tr = np.clip((np.trace(dR) - 1.0) * 0.5, -1.0, 1.0)
    return float(np.degrees(np.arccos(tr)))


def crop_scene_to_model_bbox(
    scene_pcd: o3d.geometry.PointCloud,
    model_pcd: o3d.geometry.PointCloud,
    T: np.ndarray,
    pad_m: float,
) -> o3d.geometry.PointCloud:
    if not has_points(scene_pcd, 10) or not has_points(model_pcd, 10):
        return o3d.geometry.PointCloud()
    m_tmp = deepcopy(model_pcd)
    m_tmp.transform(T)
    aabb = m_tmp.get_axis_aligned_bounding_box()
    minb = aabb.get_min_bound() - np.array([pad_m, pad_m, pad_m])
    maxb = aabb.get_max_bound() + np.array([pad_m, pad_m, pad_m])
    cropped = scene_pcd.crop(o3d.geometry.AxisAlignedBoundingBox(minb, maxb))
    return cropped if has_points(cropped, 100) else scene_pcd


def make_o3d_intrinsic(
    width: int, height: int, fx: float, fy: float, cx: float, cy: float
) -> o3d.camera.PinholeCameraIntrinsic:
    return o3d.camera.PinholeCameraIntrinsic(
        int(width), int(height), float(fx), float(fy), float(cx), float(cy)
    )


def build_scene_pcd(
    color_bgr: np.ndarray,
    depth_m: np.ndarray,
    o3d_intr: o3d.camera.PinholeCameraIntrinsic,
) -> o3d.geometry.PointCloud:
    """Build a denoised scene point cloud from an aligned BGR + depth(m) pair."""
    depth_u16 = np.clip(np.asarray(depth_m, dtype=np.float32) * 1000.0, 0, 65535).astype(np.uint16)
    color_np = color_bgr[:, :, ::-1].copy()  # BGR -> RGB

    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        o3d.geometry.Image(color_np),
        o3d.geometry.Image(depth_u16),
        depth_scale=1000.0,
        depth_trunc=DEPTH_TRUNC_M,
        convert_rgb_to_intensity=False,
    )
    pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, o3d_intr)
    if has_points(pcd, 10):
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=30, std_ratio=1.5)
    if has_points(pcd, 100):
        pcd_radius, _ = pcd.remove_radius_outlier(nb_points=10, radius=0.01)
        if has_points(pcd_radius, int(0.5 * len(pcd.points))):
            pcd = pcd_radius
    return pcd


def median_depth_in_mask_m(depth_m: np.ndarray, mask: np.ndarray) -> Optional[float]:
    """Median depth (m) inside ``mask``, ignoring out-of-range values."""
    zs = np.asarray(depth_m, dtype=np.float32)[mask > 0]
    zs = zs[(zs > 0.05) & (zs < 5.0)]
    if zs.size == 0:
        return None
    return float(np.median(zs))


# ---------------------------------------------------------------------------
# Model assets (mesh / point cloud)
# ---------------------------------------------------------------------------


def load_model_mesh_centered(stl_path: Path) -> o3d.geometry.TriangleMesh:
    """Load an STL, apply the CAD->camera flip, centre on its centroid."""
    mesh = o3d.io.read_triangle_mesh(str(stl_path))
    if mesh.is_empty():
        raise RuntimeError(f"Failed to load STL: {stl_path}")
    mesh.compute_vertex_normals()
    from vision_stack.core.grasps import RFIX_MODEL

    mesh.transform(RFIX_MODEL)
    mesh.translate(-mesh.get_center())
    return mesh


def load_model_point_cloud(stl_path: Path, n_points: int = 20000) -> o3d.geometry.PointCloud:
    mesh = load_model_mesh_centered(stl_path)
    model_pcd = mesh.sample_points_poisson_disk(n_points)
    if not has_points(model_pcd, 100):
        raise RuntimeError("Model sampling produced too few points.")
    return model_pcd


def get_model_assets(stl_path: Path) -> Dict[str, Any]:
    """Return ``{'model_pcd', 'model_icp_cache'}`` for a bracket STL."""
    model_pcd = load_model_point_cloud(stl_path)
    return {"model_pcd": model_pcd, "model_icp_cache": build_model_icp_cache(model_pcd)}


# ---------------------------------------------------------------------------
# Seed pose + ICP
# ---------------------------------------------------------------------------


def rotation_prior_from_template(pack_path: str, theta_deg: float) -> np.ndarray:
    """Reconstruct the model->camera rotation prior for a matched template."""
    npz = np.load(pack_path, allow_pickle=True)
    mode = str(npz.get("rotation_mode", np.array(["axis"]))[0])
    if mode == "axis":
        axis = str(npz.get("rotation_axis", np.array(["z"]))[0]).lower()
        sign = int(npz.get("rotation_sign", np.array([1], dtype=np.int32))[0])
        r_base = view_to_axis(axis, sign)
    else:
        r_base = np.array(npz.get("R_base", np.eye(3, dtype=np.float32)), dtype=np.float32)
    return (rotz(float(theta_deg)) @ r_base).astype(np.float64)


def center_from_template_result(best: Dict[str, Any], capture_wh: Tuple[int, int]) -> Tuple[float, float]:
    """Image-space centre of the matched template, scaled to capture resolution."""
    Wc, Hc = capture_wh
    Wb = float(best.get("Wb", Wc))
    Hb = float(best.get("Hb", Hc))
    if Wb <= 0 or Hb <= 0:
        return float(Wc) * 0.5, float(Hc) * 0.5
    pack_cx = float(best.get("pack_cx", 0.5 * Wb))
    pack_cy = float(best.get("pack_cy", 0.5 * Hb))
    ub = pack_cx + float(best.get("du", 0.0))
    vb = pack_cy + float(best.get("dv", 0.0))
    su = Wc / Wb
    sv = Hc / Hb
    return ub * su, vb * sv


def initial_transform_from_template(
    best: Dict[str, Any],
    o3d_intr: o3d.camera.PinholeCameraIntrinsic,
    z_m: Optional[float],
) -> Tuple[np.ndarray, np.ndarray]:
    """Back-project the 2D match to a seed ``(T_init, R_prior)``."""
    Wc, Hc = o3d_intr.width, o3d_intr.height
    u, v = center_from_template_result(best, (Wc, Hc))

    z_use = float(z_m) if (z_m is not None and z_m > 0.05) else float(best["Z_ref"])
    fx = float(o3d_intr.intrinsic_matrix[0, 0])
    fy = float(o3d_intr.intrinsic_matrix[1, 1])
    cx = float(o3d_intr.intrinsic_matrix[0, 2])
    cy = float(o3d_intr.intrinsic_matrix[1, 2])

    tx = (u - cx) * z_use / fx
    ty = (v - cy) * z_use / fy
    tz = z_use

    r_prior = rotation_prior_from_template(best["pack_path"], float(best["best_th"]))
    T_init = np.eye(4, dtype=np.float64)
    T_init[:3, :3] = r_prior
    T_init[:3, 3] = np.array([tx, ty, tz], dtype=np.float64)
    return T_init, r_prior


def run_multiscale_icp_with_orientation_prior(
    model_pcd: o3d.geometry.PointCloud,
    scene_pcd: o3d.geometry.PointCloud,
    T_init: np.ndarray,
    R_prior: np.ndarray,
    model_icp_cache: Optional[Dict[str, o3d.geometry.PointCloud]] = None,
    allow_early_stop: bool = True,
    log: Callable[[str], None] = print,
) -> Tuple[np.ndarray, List[Tuple[str, float, float, bool, float]], List[Dict[str, Any]]]:
    """Coarse->medium->fine point-to-plane ICP with rotation-error gates."""
    T = T_init.copy()
    metrics: List[Tuple[str, float, float, bool, float]] = []
    stage_history: List[Dict[str, Any]] = []
    prev_fitness: Optional[float] = None
    prev_rmse: Optional[float] = None

    for lvl in ICP_LEVELS:
        scene_use = (
            crop_scene_to_model_bbox(scene_pcd, model_pcd, T, pad_m=float(lvl["roi_pad"]))
            if lvl["roi_pad"] is not None
            else scene_pcd
        )
        lvl_name = str(lvl["name"])

        m = model_icp_cache.get(lvl_name) if model_icp_cache is not None else None
        if m is None:
            m = safe_voxel_down(model_pcd, float(lvl["voxel"]))
        s = safe_voxel_down(scene_use, float(lvl["voxel"]))
        if not has_points(m, 40) or not has_points(s, 40):
            metrics.append((lvl_name, 0.0, float("inf"), False, 999.0))
            stage_history.append(_stage_row(lvl_name, False, 0.0, float("inf"), 999.0, T, T, "insufficient points"))
            log(f"[ICP {lvl_name}] skipped (insufficient points)")
            continue

        rad = max(float(lvl["voxel"]) * 3.0, 1e-4)
        ok_m = True if (model_icp_cache is not None and lvl_name in model_icp_cache) else safe_estimate_and_orient_normals(m, radius=rad, max_nn=50)
        ok_s = safe_estimate_and_orient_normals(s, radius=rad, max_nn=50)
        if not (ok_m and ok_s):
            metrics.append((lvl_name, 0.0, float("inf"), False, 999.0))
            stage_history.append(_stage_row(lvl_name, False, 0.0, float("inf"), 999.0, T, T, "normals unavailable"))
            log(f"[ICP {lvl_name}] skipped (normals unavailable)")
            continue

        estimation = o3d.pipelines.registration.TransformationEstimationPointToPlane(
            o3d.pipelines.registration.HuberLoss(k=float(lvl["dist"]) / 2.0)
        )
        try:
            res = o3d.pipelines.registration.registration_icp(
                m, s, float(lvl["dist"]), T, estimation,
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=int(lvl.get("max_iter", 30))),
            )
        except Exception as exc:
            metrics.append((lvl_name, 0.0, float("inf"), False, 999.0))
            stage_history.append(_stage_row(lvl_name, False, 0.0, float("inf"), 999.0, T, T, f"icp failure: {exc}"))
            log(f"[ICP {lvl_name}] failed: {exc}")
            continue

        R_new = res.transformation[:3, :3]
        rot_err = rotation_delta_deg(R_prior, R_new)
        max_rot = float(lvl["max_rot_deg"])
        min_fit = float(lvl.get("min_fitness", 0.03))

        accept = (
            (rot_err <= max_rot)
            and np.isfinite(res.fitness)
            and np.isfinite(res.inlier_rmse)
            and (float(res.fitness) >= min_fit)
        )
        if float(res.fitness) <= 1e-9 or float(res.inlier_rmse) <= 1e-9:
            accept = False
        if prev_fitness is not None and prev_rmse is not None:
            fitness_collapsed = float(res.fitness) < (0.5 * float(prev_fitness))
            rmse_not_better = float(res.inlier_rmse) > (1.05 * float(prev_rmse))
            if fitness_collapsed and rmse_not_better:
                accept = False

        if accept:
            T = res.transformation
            prev_fitness = float(res.fitness)
            prev_rmse = float(res.inlier_rmse)
            log(f"[ICP {lvl_name}] fitness={res.fitness:.3f}, rmse={res.inlier_rmse:.4f}, rot_err={rot_err:.2f} deg (accepted)")
        else:
            log(f"[ICP {lvl_name}] fitness={res.fitness:.3f}, rmse={res.inlier_rmse:.4f}, rot_err={rot_err:.2f} deg (rejected)")

        metrics.append((lvl_name, float(res.fitness), float(res.inlier_rmse), accept, float(rot_err)))
        stage_history.append(
            _stage_row(
                lvl_name, bool(accept), float(res.fitness), float(res.inlier_rmse), float(rot_err),
                np.array(res.transformation, dtype=np.float64), T.copy(),
                "accepted" if accept else "stage thresholds not met",
            )
        )

        if allow_early_stop and accept and lvl_name == "coarse":
            if (
                float(res.fitness) >= COARSE_EARLY_STOP_FITNESS
                and float(res.inlier_rmse) <= COARSE_EARLY_STOP_RMSE
                and float(rot_err) <= COARSE_EARLY_STOP_ROT_ERR_DEG
            ):
                log("[ICP coarse] early-stop: coarse stage is already strong.")
                break
        if allow_early_stop and accept and lvl_name == "medium":
            if (
                float(res.fitness) >= MEDIUM_EARLY_STOP_FITNESS
                and float(res.inlier_rmse) <= MEDIUM_EARLY_STOP_RMSE
                and float(rot_err) <= MEDIUM_EARLY_STOP_ROT_ERR_DEG
            ):
                log("[ICP medium] early-stop: medium stage is already strong.")
                break

    return T, metrics, stage_history


def _stage_row(name, accepted, fitness, rmse, rot_err, T_candidate, T_after, reason) -> Dict[str, Any]:
    return {
        "name": name, "accepted": bool(accepted), "fitness": float(fitness),
        "rmse": float(rmse), "rot_err": float(rot_err),
        "T_candidate": np.array(T_candidate, dtype=np.float64),
        "T_after": np.array(T_after, dtype=np.float64), "reason": reason,
    }


# ---------------------------------------------------------------------------
# Projection + overlay
# ---------------------------------------------------------------------------


def build_projected_model_mask(
    model_mesh: o3d.geometry.TriangleMesh,
    T_model_to_cam: np.ndarray,
    o3d_intr: o3d.camera.PinholeCameraIntrinsic,
    image_shape_hw: Tuple[int, int],
) -> np.ndarray:
    """Rasterise the CAD mesh at ``T_model_to_cam`` into a filled silhouette."""
    fx = float(o3d_intr.intrinsic_matrix[0, 0])
    fy = float(o3d_intr.intrinsic_matrix[1, 1])
    cx = float(o3d_intr.intrinsic_matrix[0, 2])
    cy = float(o3d_intr.intrinsic_matrix[1, 2])

    R = T_model_to_cam[:3, :3]
    t = T_model_to_cam[:3, 3]

    verts_model = np.asarray(model_mesh.vertices, dtype=np.float64)
    tris = np.asarray(model_mesh.triangles, dtype=np.int32)
    verts_cam = (verts_model @ R.T) + t.reshape(1, 3)

    z_all = verts_cam[:, 2]
    valid_z = z_all > 1e-6
    u_all = np.full(verts_cam.shape[0], -1.0, dtype=np.float64)
    v_all = np.full(verts_cam.shape[0], -1.0, dtype=np.float64)
    if np.any(valid_z):
        vv = verts_cam[valid_z]
        u_all[valid_z] = (vv[:, 0] * fx / vv[:, 2]) + cx
        v_all[valid_z] = (vv[:, 1] * fy / vv[:, 2]) + cy

    h_img, w_img = int(image_shape_hw[0]), int(image_shape_hw[1])
    solid_mask = np.zeros((h_img, w_img), dtype=np.uint8)
    for tri in tris:
        i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
        if not (valid_z[i0] and valid_z[i1] and valid_z[i2]):
            continue
        pts = np.array(
            [[u_all[i0], v_all[i0]], [u_all[i1], v_all[i1]], [u_all[i2], v_all[i2]]],
            dtype=np.float32,
        )
        if (pts[:, 0].max() < 0) or (pts[:, 0].min() >= w_img) or (pts[:, 1].max() < 0) or (pts[:, 1].min() >= h_img):
            continue
        cv.fillConvexPoly(solid_mask, np.rint(pts).astype(np.int32), 255, lineType=cv.LINE_AA)
    return solid_mask


def projected_mask_overlap_metrics(mask_scene: np.ndarray, mask_model: np.ndarray) -> Tuple[float, float]:
    """Return ``(coverage, iou)`` between a scene mask and a projected model mask."""
    scene_bin = mask_scene > 0
    model_bin = mask_model > 0
    scene_area = int(np.count_nonzero(scene_bin))
    model_area = int(np.count_nonzero(model_bin))
    if scene_area <= 0 or model_area <= 0:
        return 0.0, 0.0
    inter = int(np.count_nonzero(scene_bin & model_bin))
    union = int(np.count_nonzero(scene_bin | model_bin))
    if union <= 0:
        return 0.0, 0.0
    return float(inter) / float(scene_area), float(inter) / float(union)


def apply_colored_overlay_from_mask(
    camera_bgr: np.ndarray,
    solid_mask: np.ndarray,
    color_bgr: Tuple[int, int, int],
    alpha: float = 0.45,
    contour_color: Optional[Tuple[int, int, int]] = None,
) -> np.ndarray:
    out = camera_bgr.copy()
    if np.any(solid_mask):
        overlay = out.copy()
        overlay[solid_mask > 0] = color_bgr
        out = cv.addWeighted(overlay, alpha, out, 1.0 - alpha, 0.0)
        contours, _ = cv.findContours(solid_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        if contours:
            edge_color = contour_color if contour_color is not None else color_bgr
            cv.drawContours(out, contours, -1, edge_color, 2, cv.LINE_AA)
    return out


def render_final_green_overlay_image(
    model_mesh: o3d.geometry.TriangleMesh,
    camera_bgr: np.ndarray,
    o3d_intr: o3d.camera.PinholeCameraIntrinsic,
    T_final: np.ndarray,
    alpha: float = 0.45,
) -> Tuple[np.ndarray, np.ndarray]:
    solid_mask = build_projected_model_mask(
        model_mesh=model_mesh,
        T_model_to_cam=T_final,
        o3d_intr=o3d_intr,
        image_shape_hw=(camera_bgr.shape[0], camera_bgr.shape[1]),
    )
    out = apply_colored_overlay_from_mask(
        camera_bgr, solid_mask, color_bgr=(0, 255, 0), alpha=alpha, contour_color=(0, 220, 0)
    )
    return out, solid_mask


# ---------------------------------------------------------------------------
# Confidence gates
# ---------------------------------------------------------------------------


def scale_is_reasonable(scale_val: Optional[float]) -> bool:
    if scale_val is None:
        return False
    return SCALE_MIN_OK <= float(scale_val) <= SCALE_MAX_OK


def accepted_icp_stages(metrics: List[Tuple[str, float, float, bool, float]]) -> int:
    return int(sum(1 for (_, _, _, accepted, _) in metrics if accepted))


def is_stage_accepted(metrics: List[Tuple[str, float, float, bool, float]], stage_name: str) -> bool:
    for name, _, _, accepted, _ in metrics:
        if str(name) == str(stage_name):
            return bool(accepted)
    return False


def has_stage_metric(metrics: List[Tuple[str, float, float, bool, float]], stage_name: str) -> bool:
    for name, *_ in metrics:
        if str(name) == str(stage_name):
            return True
    return False


def should_retry_with_new_capture(
    scale_ok: bool,
    z_med_avg: Optional[float],
    accepted_stages: int,
    final_fitness: float,
    overlay_ok: bool = True,
) -> bool:
    if not overlay_ok:
        return True
    if z_med_avg is None:
        return True
    if not scale_ok:
        return True
    if accepted_stages <= 0:
        return True
    if final_fitness < (0.70 * ICP_MIN_FINAL_FITNESS):
        return True
    return False


def attempt_status_label(scale_ok: bool, icp_ok: bool) -> str:
    return "ACCEPTED" if (scale_ok and icp_ok) else "REJECTED"


def coverage_banner(coverage: Optional[float], threshold: float, passed: bool) -> str:
    if coverage is None:
        return "=== COVERAGE: N/A (NO DATA) ==="
    return (
        f"=== COVERAGE: {100.0 * float(coverage):.1f}% "
        f"({'PASS' if passed else 'FAIL'}; min={100.0 * float(threshold):.1f}%) ==="
    )


# ---------------------------------------------------------------------------
# High-level 3D refinement (capture-driven, with retries)
# ---------------------------------------------------------------------------


def run_pose_refinement(
    best: Dict[str, Any],
    capture_averaged: Callable[[], Tuple[np.ndarray, np.ndarray]],
    o3d_intr: o3d.camera.PinholeCameraIntrinsic,
    stl_path: Path,
    model_assets: Dict[str, Any],
    max_retries: int = MAX_3D_RETRIES,
    force_all_icp_stages: bool = True,
    log: Callable[[str], None] = print,
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]], Optional[int]]:
    """Seed from the 2D match and refine to a 6-DoF pose over up to N captures.

    ``capture_averaged()`` must return a fresh ``(color_bgr, depth_m)`` pair
    (ideally temporally averaged). Returns ``(best_attempt, history, idx)``;
    ``best_attempt`` is ``None`` only if no usable scene was captured.
    """
    model_pcd = model_assets["model_pcd"]
    model_icp_cache = model_assets["model_icp_cache"]
    model_mesh = load_model_mesh_centered(stl_path)
    fallback_z = best.get("_z_med_2d")

    best_attempt: Optional[Dict[str, Any]] = None
    selected_idx: Optional[int] = None
    history: List[Dict[str, Any]] = []

    for attempt in range(max_retries + 1):
        log(f"\n[3D] Attempt {attempt + 1}/{max_retries + 1}: capturing averaged RGBD...")
        color_avg_bgr, depth_avg_m = capture_averaged()

        scene_try = build_scene_pcd(color_avg_bgr, depth_avg_m, o3d_intr)
        if not has_points(scene_try, 500):
            log("[3D] Attempt skipped: scene point cloud too sparse.")
            history.append(
                {
                    "attempt_idx": attempt, "status": "SKIPPED", "coverage": None,
                    "overlap_ok": False, "fitness": 0.0, "accepted_stages": 0,
                    "scale": None, "scale_ok": False, "icp_ok": False,
                    "reason": "scene point cloud too sparse",
                }
            )
            continue

        mask_avg = segment_hsv(color_avg_bgr, best["hsv_low"], best["hsv_high"])
        z_med_avg = median_depth_in_mask_m(depth_avg_m, mask_avg)
        s_try = (best["Z_ref"] / z_med_avg) if (z_med_avg is not None and z_med_avg > 0) else fallback_z_scale(best, fallback_z)

        T_init_try, R_prior_try = initial_transform_from_template(
            best, o3d_intr, z_med_avg if z_med_avg is not None else fallback_z
        )
        log(f"[3D] Seed translation (m): {np.round(T_init_try[:3, 3], 4)}")

        T_try, icp_metrics_try, icp_stage_history_try = run_multiscale_icp_with_orientation_prior(
            model_pcd, scene_try, T_init_try, R_prior_try,
            model_icp_cache=model_icp_cache, allow_early_stop=(not force_all_icp_stages), log=log,
        )

        final_fitness_try = 0.0
        for _, fit, _, accepted, _ in icp_metrics_try:
            if accepted:
                final_fitness_try = fit

        projected_mask_try = build_projected_model_mask(
            model_mesh=model_mesh, T_model_to_cam=T_try, o3d_intr=o3d_intr,
            image_shape_hw=(color_avg_bgr.shape[0], color_avg_bgr.shape[1]),
        )
        overlap_coverage_try, overlap_iou_try = projected_mask_overlap_metrics(mask_avg, projected_mask_try)
        overlap_ok_try = (overlap_coverage_try >= CONSISTENCY_MIN_COVERAGE) if CONSISTENCY_GATE_ENABLED else True
        log(
            f"[3D] Overlay check: coverage={overlap_coverage_try:.3f}, iou={overlap_iou_try:.3f} -> "
            f"{'PASS' if overlap_ok_try else 'FAIL'} (min={CONSISTENCY_MIN_COVERAGE:.2f})"
        )

        accepted_stages_try = accepted_icp_stages(icp_metrics_try)
        scale_ok_try = scale_is_reasonable(s_try)
        fine_present_try = has_stage_metric(icp_metrics_try, "fine")
        fine_ok_try = is_stage_accepted(icp_metrics_try, "fine") if fine_present_try else True
        if REQUIRE_FINE_STAGE_ACCEPTED:
            icp_ok_try = (final_fitness_try >= ICP_MIN_FINAL_FITNESS) and fine_ok_try and (accepted_stages_try >= 1) and overlap_ok_try
        else:
            icp_ok_try = (final_fitness_try >= ICP_MIN_FINAL_FITNESS) and (accepted_stages_try >= 1) and overlap_ok_try

        rank_key_try = (1 if icp_ok_try else 0, float(overlap_coverage_try), float(final_fitness_try))

        reason_bits: List[str] = []
        if not scale_ok_try:
            reason_bits.append(f"scale out of range ({s_try})")
        if not icp_ok_try:
            if REQUIRE_FINE_STAGE_ACCEPTED and not fine_ok_try:
                reason_bits.append(f"fine ICP rejected (fitness={final_fitness_try:.3f}, stages={accepted_stages_try})")
            if not overlap_ok_try:
                reason_bits.append(f"overlay mismatch (coverage={overlap_coverage_try:.3f} < {CONSISTENCY_MIN_COVERAGE:.2f})")
            if (REQUIRE_FINE_STAGE_ACCEPTED and fine_ok_try) and overlap_ok_try:
                reason_bits.append(f"ICP weak (fitness={final_fitness_try:.3f}, stages={accepted_stages_try})")
        if not reason_bits:
            reason_bits.append("all gates satisfied")

        attempt_data = {
            "attempt_idx": attempt, "T_init": T_init_try, "T_final": T_try,
            "scene_pcd": scene_try, "color_bgr": color_avg_bgr.copy(),
            "fitness": final_fitness_try, "accepted_stages": accepted_stages_try,
            "fine_ok": fine_ok_try, "scale": s_try, "scale_ok": scale_ok_try,
            "icp_ok": icp_ok_try, "overlap_ok": overlap_ok_try,
            "overlap_coverage": overlap_coverage_try, "overlap_iou": overlap_iou_try,
            "rank_key": rank_key_try, "icp_stage_history": icp_stage_history_try,
            "reason": ", ".join(reason_bits),
        }

        if best_attempt is None or rank_key_try > best_attempt.get("rank_key", (0, 0.0, 0.0)):
            best_attempt = attempt_data
            selected_idx = attempt

        history.append(
            {
                "attempt_idx": attempt, "status": attempt_status_label(scale_ok_try, icp_ok_try),
                "coverage": overlap_coverage_try, "overlap_ok": overlap_ok_try,
                "fitness": final_fitness_try, "rank_key": rank_key_try,
                "accepted_stages": accepted_stages_try, "scale": s_try,
                "scale_ok": scale_ok_try, "icp_ok": icp_ok_try, "reason": ", ".join(reason_bits),
            }
        )

        if scale_ok_try and icp_ok_try:
            log(f"[3D] Attempt accepted: scale={s_try:.3f}, fitness={final_fitness_try:.3f}, stages={accepted_stages_try}")
            break

        log(f"[3D] Attempt rejected: {', '.join(reason_bits)}")
        if attempt < max_retries:
            if should_retry_with_new_capture(scale_ok_try, z_med_avg, accepted_stages_try, float(final_fitness_try), overlap_ok_try):
                log("[3D] Recapturing scene: diagnostics suggest a new capture may help.")
                continue
            log("[3D] Skipping further recaptures: low expected benefit.")
            break

    return best_attempt, history, selected_idx


def fallback_z_scale(best: Dict[str, Any], fallback_z: Optional[float]) -> Optional[float]:
    if fallback_z is not None and fallback_z > 0:
        return best["Z_ref"] / fallback_z
    return None
