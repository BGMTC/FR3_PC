"""Headless detection orchestration — the stable API a ROS 2 node calls.

:func:`detect_bracket` runs the full non-interactive pipeline (2D silhouette
match -> template-seeded multiscale ICP 6-DoF refinement -> grasp-pose
composition) on a single RGB-D capture and returns a plain
:class:`DetectionResult`. It mirrors the sequence in the CLI ``action_detect``
but drops all UI / ``input()`` / camera code so it can be driven from ROS
image subscriptions (or any other frame source).

Framework-free (NumPy / OpenCV / Open3D / SciPy). No GUI, no ROS, no camera.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2 as cv
import numpy as np

from vision_stack.core import detection as det
from vision_stack.core import grasps as gr
from vision_stack.core import templates as tmpl

# Fallback debug folder when detect_bracket() isn't given one explicitly;
# unset (the default) writes nothing.
_DEBUG_DIR_ENV = "VISION_DEBUG_DIR"


def _build_hsv_overlay(color_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    overlay = color_bgr.copy()
    overlay[mask == 0] = (overlay[mask == 0] * 0.35).astype("uint8")
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if contours:
        cv.drawContours(overlay, contours, -1, (0, 255, 255), 2, cv.LINE_AA)
    return overlay


def _match_panel_size(image_bgr: np.ndarray, size_wh: Tuple[int, int]) -> np.ndarray:
    if (image_bgr.shape[1], image_bgr.shape[0]) == size_wh:
        return image_bgr
    return cv.resize(image_bgr, size_wh, interpolation=cv.INTER_AREA)


def _label_panel(image_bgr: np.ndarray, title: str) -> np.ndarray:
    out = image_bgr.copy()
    cv.rectangle(out, (0, 0), (out.shape[1], 34), (0, 0, 0), -1)
    cv.putText(out, title, (12, 24), cv.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv.LINE_AA)
    return out


def _write_debug_composite(
    color_bgr: np.ndarray,
    hsv_mask: np.ndarray,
    hsv_overlay: np.ndarray,
    final_overlay: np.ndarray,
    tag: str,
    debug_dir: Path,
    log: Callable[[str], None],
) -> None:
    try:
        debug_dir.mkdir(parents=True, exist_ok=True)
        size_wh = (color_bgr.shape[1], color_bgr.shape[0])
        mask_bgr = cv.cvtColor(hsv_mask, cv.COLOR_GRAY2BGR)
        panels = [
            _label_panel(color_bgr, "Original capture"),
            _label_panel(_match_panel_size(mask_bgr, size_wh), "HSV mask"),
            _label_panel(_match_panel_size(hsv_overlay, size_wh), "HSV overlay"),
            _label_panel(_match_panel_size(final_overlay, size_wh), "Final CAD reprojection"),
        ]
        top = cv.hconcat(panels[:2])
        bottom = cv.hconcat(panels[2:])
        composite = cv.vconcat([top, bottom])
        stamp = time.strftime("%Y%m%d_%H%M%S")
        cv.imwrite(str(debug_dir / f"{stamp}_{tag}_debug_grid.png"), composite)
        log(f"[debug] Wrote detection debug grid to {debug_dir}")
    except Exception as exc:
        log(f"[debug] Could not write debug grid: {exc}")


def _write_debug_capture(
    color_bgr: np.ndarray, tag: str, debug_dir: Path, log: Callable[[str], None]
) -> None:
    """Dump the raw resized capture — written even when no 2D match is found."""
    try:
        debug_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        cv.imwrite(str(debug_dir / f"{stamp}_{tag}_capture.png"), color_bgr)
        log(f"[debug] Wrote raw capture to {debug_dir}")
    except Exception as exc:
        log(f"[debug] Could not write debug capture: {exc}")


def run_smoke_pipeline() -> dict:
    """Return a deterministic smoke-test payload."""
    return {
        "status": "ok",
        "stage": "core_smoke",
        "message": "Core pipeline scaffold is runnable.",
    }


@dataclass
class DetectionResult:
    """Outcome of :func:`detect_bracket`.

    Poses are 4x4 homogeneous transforms in the **camera optical frame**
    (i.e. ``x`` right, ``y`` down, ``z`` forward). ``T_cam_bracket`` is the
    refined object pose; ``T_grasp_cam`` / ``T_pregrasp_cam`` are the TCP
    poses to act on (``None`` when no grasp config matched).
    """

    success: bool
    status: str
    bracket: Optional[str] = None
    orientation: Optional[str] = None
    T_cam_bracket: Optional[np.ndarray] = None
    T_grasp_cam: Optional[np.ndarray] = None
    T_pregrasp_cam: Optional[np.ndarray] = None
    detection_confidence: float = 0.0
    icp_fitness: float = 0.0
    confidence_score: float = 0.0
    overlap_coverage: float = 0.0
    icp_ok: bool = False
    scale: Optional[float] = None
    diagnostics: Dict[str, Any] = field(default_factory=dict)


def discover_brackets(templates_root: Path) -> List[str]:
    """List bracket folders under ``templates_root`` that have a threshold file."""
    templates_root = Path(templates_root)
    if not templates_root.is_dir():
        return []
    found: List[str] = []
    for child in sorted(templates_root.iterdir()):
        if child.is_dir() and (child / "color_thresholds.json").is_file():
            if any(child.glob(f"template_pack_{child.name}_*.npz")):
                found.append(child.name)
    return found


def _resize_capture(
    color_bgr: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: Tuple[float, float, float, float],
    target_w: int,
    target_h: int,
) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float, float]]:
    """Resize color+depth to the pack resolution and scale intrinsics to match.

    The 3D stage assumes the capture resolution and intrinsics correspond to
    the template packs (the CLI achieves this by opening the RealSense at the
    pack resolution). ROS frames arrive at the driver's native resolution, so
    we rescale here to keep the seed-pose back-projection consistent.
    """
    src_h, src_w = color_bgr.shape[:2]
    fx, fy, cx, cy = intrinsics
    if (src_w, src_h) == (target_w, target_h):
        return color_bgr, depth_m, (fx, fy, cx, cy)

    sx = target_w / float(src_w)
    sy = target_h / float(src_h)
    color_r = cv.resize(color_bgr, (target_w, target_h), interpolation=cv.INTER_AREA)
    depth_r = cv.resize(depth_m, (target_w, target_h), interpolation=cv.INTER_NEAREST)
    scaled = (fx * sx, fy * sy, cx * sx, cy * sy)
    return color_r, depth_r, scaled


def detect_bracket(
    color_bgr: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: Tuple[float, float, float, float],
    *,
    templates_root: Path,
    stl_roots: Sequence[Path],
    brackets: Optional[List[str]] = None,
    grasp_config_path: Optional[Path] = None,
    force_all_icp_stages: bool = True,
    debug_dir: Optional[Path] = None,
    log: Callable[[str], None] = print,
    on_stage: Optional[Callable[[str, np.ndarray], None]] = None,
) -> DetectionResult:
    """Run the full headless detection pipeline on one RGB-D capture.

    Parameters
    ----------
    color_bgr:
        ``(H, W, 3)`` uint8 BGR image.
    depth_m:
        ``(H, W)`` float32 depth in **metres**, registered/aligned to color.
    intrinsics:
        ``(fx, fy, cx, cy)`` for ``color_bgr`` at its native resolution.
    templates_root:
        Folder containing ``<bracket>/`` template packs + thresholds.
    stl_roots:
        Candidate roots searched for the bracket CAD (STL) file.
    brackets:
        Restrict matching to these brackets; ``None`` = auto-discover.
    grasp_config_path:
        ``grasp_config.yaml`` for grasp/pre-grasp composition; ``None`` skips
        grasp output.
    force_all_icp_stages:
        Passed through to :func:`detection.run_pose_refinement`.
    debug_dir:
        When given, write a segmenter overlay + mask for this call there.
        Falls back to the ``VISION_DEBUG_DIR`` env var; unset/``None`` writes
        nothing.
    log:
        Injectable line logger (route to the ROS logger from a node).
    on_stage:
        Optional ``(stage_name, image_bgr)`` callback fired as each intermediate
        image is produced (for live visualisation).
    """
    def _emit(name: str, image: np.ndarray) -> None:
        if on_stage is None:
            return
        try:
            on_stage(name, image)
        except Exception as exc:
            log(f"[live] on_stage('{name}') failed: {exc}")

    templates_root = Path(templates_root)
    if brackets is None:
        brackets = discover_brackets(templates_root)
    if not brackets:
        return DetectionResult(False, "no_templates")

    pack_entries = det.load_pack_entries(brackets, templates_root, log=log)
    if not pack_entries:
        return DetectionResult(False, "no_template_packs")

    max_w = max(e["dims"][0] for e in pack_entries)
    max_h = max(e["dims"][1] for e in pack_entries)

    color_r, depth_r, (fx, fy, cx, cy) = _resize_capture(
        color_bgr, depth_m, intrinsics, max_w, max_h
    )
    o3d_intr = det.make_o3d_intrinsic(max_w, max_h, fx, fy, cx, cy)
    _emit("Captured frame", color_r)

    effective_debug_dir = debug_dir or os.environ.get(_DEBUG_DIR_ENV)

    # --- 2D silhouette stage ---
    results = det.evaluate_packs_on_capture(pack_entries, color_r, log=log)
    best = det.choose_best_candidate(results)
    if best is None:
        if effective_debug_dir:
            _write_debug_capture(color_r, "no_2d_match", Path(effective_debug_dir), log)
        return DetectionResult(False, "no_2d_match")

    detection_confidence = float(best.get("inlier", 0.0))
    mask = det.segment_hsv(color_r, best["hsv_low"], best["hsv_high"])
    hsv_overlay = _build_hsv_overlay(color_r, mask)
    _emit("HSV mask", mask)
    _emit("HSV overlay", hsv_overlay)
    z_med = det.median_depth_in_mask_m(depth_r, mask)
    scale_2d = (best["Z_ref"] / z_med) if (z_med and z_med > 0) else None
    log(
        f"[2D] {best['bracket']}:{best['tag']} score={best['best_sc']:.3f} "
        f"inliers={detection_confidence:.3f} theta={best['best_th']:.2f}"
    )

    # --- 3D pose refinement stage ---
    stl_path = tmpl.find_bracket_stl(best["bracket"], list(stl_roots))
    if stl_path is None:
        return DetectionResult(
            False,
            "no_cad_model",
            bracket=best["bracket"],
            orientation=best["tag"],
            detection_confidence=detection_confidence,
        )

    assets = det.get_model_assets(stl_path)

    def _capture_averaged() -> Tuple[np.ndarray, np.ndarray]:
        return color_r, depth_r

    best_attempt, _history, _idx = det.run_pose_refinement(
        best,
        _capture_averaged,
        o3d_intr,
        stl_path,
        assets,
        force_all_icp_stages=force_all_icp_stages,
        log=log,
    )
    if best_attempt is None:
        return DetectionResult(
            False,
            "pose_refinement_failed",
            bracket=best["bracket"],
            orientation=best["tag"],
            detection_confidence=detection_confidence,
        )

    T_final = np.asarray(best_attempt["T_final"], dtype=np.float64)
    icp_ok = bool(best_attempt.get("icp_ok", False))
    icp_fitness = float(best_attempt.get("fitness", 0.0))
    overlap_coverage = float(best_attempt.get("overlap_coverage") or 0.0)
    scale = best_attempt.get("scale")

    if effective_debug_dir or on_stage is not None:
        model_mesh = det.load_model_mesh_centered(stl_path)
        final_overlay, _final_mask = det.render_final_green_overlay_image(
            model_mesh,
            np.asarray(best_attempt.get("color_bgr", color_r)),
            o3d_intr,
            T_final,
        )
        _emit("Final CAD reprojection", final_overlay)
    if effective_debug_dir:
        debug_color = np.asarray(best_attempt.get("color_bgr", color_r))
        _write_debug_composite(
            debug_color,
            mask,
            hsv_overlay,
            final_overlay,
            f"{best['bracket']}_{best['tag']}",
            Path(effective_debug_dir),
            log,
        )

    result = DetectionResult(
        success=icp_ok,
        status="ok" if icp_ok else f"low_confidence:{best_attempt.get('reason', 'gates')}",
        bracket=best["bracket"],
        orientation=best["tag"],
        T_cam_bracket=T_final,
        detection_confidence=detection_confidence,
        icp_fitness=icp_fitness,
        confidence_score=(
            min(detection_confidence, overlap_coverage)
            if overlap_coverage
            else detection_confidence
        ),
        overlap_coverage=overlap_coverage,
        icp_ok=icp_ok,
        scale=float(scale) if scale is not None else None,
        diagnostics={
            "z_med_m": z_med,
            "scale_2d": scale_2d,
            "accepted_stages": int(best_attempt.get("accepted_stages", 0)),
            "reason": best_attempt.get("reason"),
        },
    )

    # --- grasp composition (optional) ---
    if grasp_config_path is not None:
        try:
            _add_grasp_pose(result, T_final, stl_path, best["tag"], grasp_config_path, log)
        except Exception as exc:  # grasp config errors must not sink a good detection
            log(f"[grasp] Skipped grasp pose: {exc}")

    return result


def _add_grasp_pose(
    result: DetectionResult,
    T_cam_bracket: np.ndarray,
    stl_path: Path,
    tag: str,
    grasp_config_path: Path,
    log: Callable[[str], None],
) -> None:
    """Populate ``result`` with grasp/pre-grasp poses if a matching entry exists."""
    grasp_config = gr.load_grasp_config(Path(grasp_config_path))
    candidates = dict(gr.get_grasp_candidates(result.bracket or "", grasp_config))
    if not candidates:
        log(f"[grasp] No grasp entries for bracket '{result.bracket}'.")
        return
    grasp_data = candidates.get(tag)
    if grasp_data is None:
        log(f"[grasp] No grasp entry for orientation '{tag}' (have {sorted(candidates)}).")
        return

    model_center = gr.get_centered_model_origin(Path(stl_path))
    T_grasp_cam, T_pregrasp_cam = gr.compute_grasp_pose(T_cam_bracket, grasp_data, model_center)
    result.T_grasp_cam = T_grasp_cam
    result.T_pregrasp_cam = T_pregrasp_cam
