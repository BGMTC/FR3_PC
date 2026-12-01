"""Basic OpenCV tuning + review windows for the vision stack.

Deliberately simple (native trackbars/highgui, no custom chrome):

* :func:`hsv_calibration_ui` — live HSV threshold sliders over a camera feed so
  you can dial in the colour mask in the actual environment.
* :func:`orientation_preview_ui` — spin the CAD silhouette about any view axis
  to confirm the orientation before rendering a full template pack.
* :func:`free_orientation_ui` — dial in an arbitrary base orientation.
* :func:`detection_review_ui` — show the 2D template match and let the user
  accept it, refresh the frame, or quit before 3D refinement.
* :func:`pose_overlay_ui` — Open3D + camera-overlay window showing the seed and
  ICP-refined pose plus grasp markers.

These require an OpenCV built with highgui (a desktop session). They are kept
out of :mod:`vision_stack.core` so the core stays headless-importable.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import cv2 as cv
import numpy as np

from vision_stack.core.templates import (
    CameraIntrinsics,
    euler_yaw_pitch_roll,
    rasterise_silhouette,
    rotation_for_angle,
    rotz,
)

_CYAN = (239, 174, 0)
_WHITE = (245, 245, 245)
_NAVY = (40, 13, 11)
_GREY_TEXT = (192, 174, 160)

# Axis trackbar index -> (axis letter, sign).
_AXIS_CHOICES = [
    ("x", 1),
    ("x", -1),
    ("y", 1),
    ("y", -1),
    ("z", 1),
    ("z", -1),
]

# One-click starting points for the HSV context panel below.
_HSV_PRESETS: Dict[str, Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = {
    "Green": ((40, 60, 50), (85, 255, 255)),
    "Blue": ((90, 60, 50), (130, 255, 255)),
    "Orange": ((10, 90, 70), (25, 255, 255)),
    "White": ((0, 0, 200), (179, 60, 255)),
}

# Context-panel layout constants (shared by the HSV calibration window).
_PANEL_PAD = 16
_BAR_H = 22
_BAR_GAP = 26
_PANEL_HEADER = 34
_PRESET_W = 110
_PRESET_H = 30
_PANEL_H = _PANEL_HEADER + 3 * (_BAR_H + _BAR_GAP) + 40


def _make_hue_gradient(width: int, height: int) -> np.ndarray:
    """Full-hue strip at max S/V, for the Hue context bar."""
    grad = np.zeros((height, max(width, 1), 3), np.uint8)
    for x in range(grad.shape[1]):
        grad[:, x] = [int((x / max(grad.shape[1] - 1, 1)) * 179), 255, 255]
    return cv.cvtColor(grad, cv.COLOR_HSV2BGR)


def _make_sat_gradient(width: int, height: int, h_mid: float) -> np.ndarray:
    """Saturation ramp at the currently selected hue, for visual context."""
    grad = np.zeros((height, max(width, 1), 3), np.uint8)
    for x in range(grad.shape[1]):
        grad[:, x] = [int(h_mid), int((x / max(grad.shape[1] - 1, 1)) * 255), 255]
    return cv.cvtColor(grad, cv.COLOR_HSV2BGR)


def _make_val_gradient(width: int, height: int, h_mid: float) -> np.ndarray:
    """Brightness ramp at the currently selected hue, for visual context."""
    grad = np.zeros((height, max(width, 1), 3), np.uint8)
    for x in range(grad.shape[1]):
        grad[:, x] = [int(h_mid), 255, int((x / max(grad.shape[1] - 1, 1)) * 255)]
    return cv.cvtColor(grad, cv.COLOR_HSV2BGR)


def _draw_tick(canvas: np.ndarray, x0: int, y: int, bar_w: int, bar_h: int, value: float, vmax: float) -> None:
    px = int((value / float(vmax)) * (bar_w - 1))
    cv.line(canvas, (x0 + px, y - 5), (x0 + px, y + bar_h + 5), _CYAN, 2)


def _draw_gradient_row(
    canvas: np.ndarray,
    x0: int,
    y_label: int,
    y_bar: int,
    bar_w: int,
    bar_h: int,
    label: str,
    gradient: np.ndarray,
    lo: float,
    hi: float,
    vmax: float,
) -> None:
    cv.putText(canvas, label, (x0, y_label), cv.FONT_HERSHEY_SIMPLEX, 0.6, _GREY_TEXT, 2, cv.LINE_AA)
    canvas[y_bar : y_bar + bar_h, x0 : x0 + bar_w] = gradient
    _draw_tick(canvas, x0, y_bar, bar_w, bar_h, lo, vmax)
    _draw_tick(canvas, x0, y_bar, bar_w, bar_h, hi, vmax)


def _draw_chip(canvas: np.ndarray, rect: Tuple[int, int, int, int], label: str, active: bool = False) -> None:
    """Small bordered button/legend entry, filled cyan when ``active``."""
    x0, y0, x1, y1 = rect
    cv.rectangle(canvas, (x0, y0), (x1, y1), _CYAN if active else (25, 30, 60), -1 if active else -1)
    if not active:
        cv.rectangle(canvas, (x0, y0), (x1, y1), _CYAN, 2)
    (tw, th), _ = cv.getTextSize(label, cv.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    text_color = _NAVY if active else _WHITE
    cv.putText(
        canvas,
        label,
        (x0 + (x1 - x0 - tw) // 2, y0 + (y1 - y0 + th) // 2),
        cv.FONT_HERSHEY_SIMPLEX,
        0.55,
        text_color,
        2,
        cv.LINE_AA,
    )


def _hsv_mask(
    img_bgr: np.ndarray,
    low: Tuple[int, int, int],
    high: Tuple[int, int, int],
    open_sz: int,
    close_sz: int,
    min_area: int = 1500,
) -> np.ndarray:
    """Largest-contour HSV mask — mirrors the legacy ``segment_hsv``."""
    hsv = cv.cvtColor(img_bgr, cv.COLOR_BGR2HSV)
    mask = cv.inRange(hsv, np.array(low, np.uint8), np.array(high, np.uint8))
    if open_sz > 0:
        mask = cv.morphologyEx(
            mask,
            cv.MORPH_OPEN,
            cv.getStructuringElement(cv.MORPH_ELLIPSE, (open_sz, open_sz)),
        )
    if close_sz > 0:
        mask = cv.morphologyEx(
            mask,
            cv.MORPH_CLOSE,
            cv.getStructuringElement(cv.MORPH_ELLIPSE, (close_sz, close_sz)),
            iterations=2,
        )
    cnts, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return np.zeros_like(mask)
    big = max(cnts, key=cv.contourArea)
    if cv.contourArea(big) < min_area:
        return np.zeros_like(mask)
    out = np.zeros_like(mask)
    cv.drawContours(out, [big], -1, 255, cv.FILLED)
    return out


def hsv_calibration_ui(
    frame_source: Union[np.ndarray, Callable[[], Optional[np.ndarray]]],
    init_low: Tuple[int, int, int] = (90, 30, 40),
    init_high: Tuple[int, int, int] = (130, 255, 255),
    bracket_name: Optional[str] = None,
) -> Optional[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]:
    """Interactively tune HSV thresholds against a live or static frame.

    ``frame_source`` is either a BGR image or a callable returning the latest
    BGR frame (for a live camera). Native trackbars set the H/S/V bounds and
    the open/close morphology kernel sizes; a context panel below mirrors them
    as colour-gradient bars with tick markers (so the raw numbers have visual
    meaning) and offers one-click colour presets. Keys: ``Enter`` accept,
    ``Esc`` cancel, ``r`` refresh the frame (live sources).

    Returns ``(low, high)`` on accept, or ``None`` if cancelled.
    """
    live = callable(frame_source)

    def grab() -> Optional[np.ndarray]:
        return frame_source() if live else frame_source  # type: ignore[operator]

    frame = grab()
    if frame is None or getattr(frame, "size", 0) == 0:
        return None

    win = "HSV Calibration"
    cv.namedWindow(win, cv.WINDOW_NORMAL)
    trackbars = [
        ("H low", int(init_low[0]), 179),
        ("H high", int(init_high[0]), 179),
        ("S low", int(init_low[1]), 255),
        ("S high", int(init_high[1]), 255),
        ("V low", int(init_low[2]), 255),
        ("V high", int(init_high[2]), 255),
        ("Open", 3, 25),
        ("Close", 5, 25),
    ]
    for name, val, maxv in trackbars:
        cv.createTrackbar(name, win, val, maxv, lambda _v: None)

    h, w = frame.shape[:2]
    cv.resizeWindow(win, min(w * 2 + 30, 1600), min(h + 120, 900) + _PANEL_H)

    presets_layout: List[Tuple[Tuple[int, int, int, int], str]] = []
    click_state: Dict[str, Optional[Tuple[int, int]]] = {"pos": None}

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        if event == cv.EVENT_LBUTTONDOWN:
            click_state["pos"] = (x, y)

    cv.setMouseCallback(win, on_mouse)

    result: Optional[Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = None
    while True:
        if live:
            latest = grab()
            if latest is not None and getattr(latest, "size", 0):
                frame = latest

        h_lo = cv.getTrackbarPos("H low", win)
        h_hi = cv.getTrackbarPos("H high", win)
        s_lo = cv.getTrackbarPos("S low", win)
        s_hi = cv.getTrackbarPos("S high", win)
        v_lo = cv.getTrackbarPos("V low", win)
        v_hi = cv.getTrackbarPos("V high", win)
        open_sz = cv.getTrackbarPos("Open", win) | 1
        close_sz = cv.getTrackbarPos("Close", win) | 1

        low = (min(h_lo, h_hi), min(s_lo, s_hi), min(v_lo, v_hi))
        high = (max(h_lo, h_hi), max(s_lo, s_hi), max(v_lo, v_hi))

        mask = _hsv_mask(frame, low, high, open_sz, close_sz)
        masked = frame.copy()
        masked[mask == 0] = (masked[mask == 0] * 0.25).astype(np.uint8)
        cnts, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        if cnts:
            cv.drawContours(masked, cnts, -1, (255, 255, 255), 2)

        combo = np.hstack([frame, masked])
        title = "Enter=accept  R=refresh  Esc=cancel"
        if bracket_name:
            title = f"[{bracket_name}]  {title}"
        cv.putText(
            combo, title, (12, 26), cv.FONT_HERSHEY_SIMPLEX, 0.7, _CYAN, 2, cv.LINE_AA
        )

        # --- Context panel: colour-gradient bars, tick markers, presets ---
        panel_w = combo.shape[1]
        h_mid = 0.5 * (low[0] + high[0])
        preset_col_w = _PRESET_W + _PANEL_PAD
        bar_w = max(200, panel_w - 2 * _PANEL_PAD - preset_col_w)
        panel = np.full((_PANEL_H, panel_w, 3), _NAVY, np.uint8)

        x0 = _PANEL_PAD
        y = _PANEL_HEADER
        _draw_gradient_row(panel, x0, y, y + 14, bar_w, _BAR_H, "Hue",
                            _make_hue_gradient(bar_w, _BAR_H), low[0], high[0], 179)
        y += _BAR_H + _BAR_GAP
        _draw_gradient_row(panel, x0, y, y + 14, bar_w, _BAR_H, "Saturation",
                            _make_sat_gradient(bar_w, _BAR_H, h_mid), low[1], high[1], 255)
        y += _BAR_H + _BAR_GAP
        _draw_gradient_row(panel, x0, y, y + 14, bar_w, _BAR_H, "Value",
                            _make_val_gradient(bar_w, _BAR_H, h_mid), low[2], high[2], 255)

        preset_x = x0 + bar_w + _PANEL_PAD
        if not presets_layout:
            py = _PANEL_HEADER - 6
            for name in _HSV_PRESETS:
                presets_layout.append(((preset_x, py, preset_x + _PRESET_W, py + _PRESET_H), name))
                py += _PRESET_H + 8
        cv.putText(panel, "Presets", (preset_x, _PANEL_HEADER - 16),
                   cv.FONT_HERSHEY_SIMPLEX, 0.55, _GREY_TEXT, 1, cv.LINE_AA)
        for rect, name in presets_layout:
            _draw_chip(panel, rect, name)

        footer_y = y + _BAR_H + 34
        cv.putText(
            panel,
            f"low={low}  high={high}  open={open_sz} close={close_sz}  area={int(np.count_nonzero(mask))}px",
            (x0, footer_y),
            cv.FONT_HERSHEY_SIMPLEX,
            0.55,
            _WHITE,
            1,
            cv.LINE_AA,
        )

        canvas = np.vstack([combo, panel])
        cv.imshow(win, canvas)

        if click_state["pos"] is not None:
            mx, my = click_state["pos"]
            click_state["pos"] = None
            my_panel = my - combo.shape[0]
            for (rx0, ry0, rx1, ry1), name in presets_layout:
                if rx0 <= mx <= rx1 and ry0 <= my_panel <= ry1:
                    preset_lo, preset_hi = _HSV_PRESETS[name]
                    cv.setTrackbarPos("H low", win, preset_lo[0])
                    cv.setTrackbarPos("H high", win, preset_hi[0])
                    cv.setTrackbarPos("S low", win, preset_lo[1])
                    cv.setTrackbarPos("S high", win, preset_hi[1])
                    cv.setTrackbarPos("V low", win, preset_lo[2])
                    cv.setTrackbarPos("V high", win, preset_hi[2])
                    break

        key = cv.waitKey(30) & 0xFF
        if key in (13, 10, ord("s"), ord("S")):  # Enter accepts; S kept as alias
            result = (low, high)
            break
        if key in (27, ord("q"), ord("Q")):  # Esc cancels; Q kept as alias
            result = None
            break
        if key in (ord("r"), ord("R")) and live:
            refreshed = grab()
            if refreshed is not None and getattr(refreshed, "size", 0):
                frame = refreshed

    cv.destroyWindow(win)
    cv.waitKey(1)
    return result


def orientation_preview_ui(
    vertices: np.ndarray,
    faces: np.ndarray,
    intrinsics: CameraIntrinsics,
    z_ref: float,
    init_axis: str = "z",
    init_sign: int = 1,
) -> Optional[Tuple[str, int]]:
    """Spin the CAD silhouette about a view axis to pick the pack orientation.

    Trackbars choose the view axis/sign and an in-plane spin angle so you can
    confirm the bracket looks right before generating. Keys: ``Enter`` accept,
    ``Esc`` cancel.

    Returns ``(axis, sign)`` on accept, or ``None`` if cancelled.
    """
    k = intrinsics.matrix()
    img_w, img_h = intrinsics.img_w, intrinsics.img_h
    t_cam = np.array([0.0, 0.0, float(z_ref)], np.float32)

    try:
        init_idx = _AXIS_CHOICES.index(
            ((init_axis or "z").lower(), 1 if int(init_sign) >= 0 else -1)
        )
    except ValueError:
        init_idx = 4  # +Z

    win = "Orientation Preview"
    cv.namedWindow(win, cv.WINDOW_NORMAL)
    cv.createTrackbar("Axis", win, init_idx, len(_AXIS_CHOICES) - 1, lambda _v: None)
    cv.createTrackbar("Spin", win, 180, 360, lambda _v: None)
    legend_h = 50
    cv.resizeWindow(win, min(img_w + 40, 1200), min(img_h + 120, 900) + legend_h)

    result: Optional[Tuple[str, int]] = None
    while True:
        idx = cv.getTrackbarPos("Axis", win)
        idx = max(0, min(idx, len(_AXIS_CHOICES) - 1))
        axis, sign = _AXIS_CHOICES[idx]
        spin = cv.getTrackbarPos("Spin", win) - 180

        r = rotation_for_angle(axis, sign, spin)
        v_cam = (vertices @ r.T) + t_cam
        mask = rasterise_silhouette(img_w, img_h, k, v_cam, faces)
        vis = cv.cvtColor(mask, cv.COLOR_GRAY2BGR)
        pts, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        if pts:
            cv.drawContours(vis, pts, -1, (0, 255, 0), 2)

        tag = f"{'+' if sign > 0 else '-'}{axis.upper()}"
        cv.putText(
            vis,
            f"Axis {tag}  spin={spin:+d} deg  Z={z_ref:.3f}m",
            (12, 28),
            cv.FONT_HERSHEY_SIMPLEX,
            0.7,
            _CYAN,
            2,
            cv.LINE_AA,
        )
        cv.putText(
            vis,
            "Enter=accept axis   Esc=cancel",
            (12, img_h - 14),
            cv.FONT_HERSHEY_SIMPLEX,
            0.6,
            _WHITE,
            2,
            cv.LINE_AA,
        )

        # --- Axis legend: highlights which of the six views is selected ---
        legend = np.full((legend_h, img_w, 3), _NAVY, np.uint8)
        n = len(_AXIS_CHOICES)
        gap = 8
        chip_w = min(90, (img_w - 2 * _PANEL_PAD - (n - 1) * gap) // n)
        lx = _PANEL_PAD
        ly0 = (legend_h - _PRESET_H) // 2
        for i, (ax_letter, ax_sign) in enumerate(_AXIS_CHOICES):
            label = f"{'+' if ax_sign > 0 else '-'}{ax_letter.upper()}"
            rect = (lx, ly0, lx + chip_w, ly0 + _PRESET_H)
            _draw_chip(legend, rect, label, active=(i == idx))
            lx += chip_w + gap

        cv.imshow(win, np.vstack([vis, legend]))

        key = cv.waitKey(30) & 0xFF
        if key in (13, 10, ord("s"), ord("S")):  # Enter accepts; S kept as alias
            result = (axis, sign)
            break
        if key in (27, ord("q"), ord("Q")):  # Esc cancels; Q kept as alias
            result = None
            break

    cv.destroyWindow(win)
    cv.waitKey(1)
    return result


def free_orientation_ui(
    vertices: np.ndarray,
    faces: np.ndarray,
    intrinsics: CameraIntrinsics,
    z_ref: float,
) -> Optional[np.ndarray]:
    """Dial in an arbitrary (non-axis-aligned) base orientation.

    Yaw/Pitch/Roll sliders build the base pose; the Spin slider previews the
    in-plane rotation that generation will sweep (it is *not* part of the saved
    base). Keys: ``Enter`` accept, ``Esc`` cancel.

    Returns the ``3x3`` base rotation matrix on accept, or ``None`` if
    cancelled.
    """
    k = intrinsics.matrix()
    img_w, img_h = intrinsics.img_w, intrinsics.img_h
    t_cam = np.array([0.0, 0.0, float(z_ref)], np.float32)

    win = "Free Orientation"
    cv.namedWindow(win, cv.WINDOW_NORMAL)
    # Sliders are 0..360, mapped to -180..180 (centre = 180).
    for name in ("Yaw", "Pitch", "Roll", "Spin"):
        cv.createTrackbar(name, win, 180, 360, lambda _v: None)
    cv.resizeWindow(win, min(img_w + 40, 1200), min(img_h + 140, 900))

    result: Optional[np.ndarray] = None
    while True:
        yaw = cv.getTrackbarPos("Yaw", win) - 180
        pitch = cv.getTrackbarPos("Pitch", win) - 180
        roll = cv.getTrackbarPos("Roll", win) - 180
        spin = cv.getTrackbarPos("Spin", win) - 180

        r_base = euler_yaw_pitch_roll(yaw, pitch, roll)
        r = rotz(float(spin)) @ r_base
        v_cam = (vertices @ r.T) + t_cam
        mask = rasterise_silhouette(img_w, img_h, k, v_cam, faces)
        vis = cv.cvtColor(mask, cv.COLOR_GRAY2BGR)
        cnts, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        if cnts:
            cv.drawContours(vis, cnts, -1, (0, 255, 0), 2)

        cv.putText(
            vis,
            f"yaw={yaw:+d} pitch={pitch:+d} roll={roll:+d}  spin={spin:+d} deg",
            (12, 28),
            cv.FONT_HERSHEY_SIMPLEX,
            0.65,
            _CYAN,
            2,
            cv.LINE_AA,
        )
        cv.putText(
            vis,
            "Enter=accept orientation   Esc=cancel",
            (12, img_h - 14),
            cv.FONT_HERSHEY_SIMPLEX,
            0.6,
            _WHITE,
            2,
            cv.LINE_AA,
        )
        cv.imshow(win, vis)

        key = cv.waitKey(30) & 0xFF
        if key in (13, 10, ord("s"), ord("S")):  # Enter accepts; S kept as alias
            result = r_base
            break
        if key in (27, ord("q"), ord("Q")):  # Esc cancels; Q kept as alias
            result = None
            break

    cv.destroyWindow(win)
    cv.waitKey(1)
    return result


# ---------------------------------------------------------------------------
# Detection review + pose overlay
# ---------------------------------------------------------------------------


def _draw_detection_overlay(
    color_capture: np.ndarray,
    mask: np.ndarray,
    best: Dict[str, Any],
    bracket: str,
    tag: str,
    scale_value: Optional[float],
) -> Tuple[np.ndarray, List[str]]:
    """Draw the segmentation contour + matched template silhouette + info text."""
    dbg = color_capture.copy()
    hc, wc = dbg.shape[:2]

    cnts, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if cnts:
        cv.drawContours(dbg, cnts, -1, (0, 180, 255), 2)

    # ``best_pts`` are already placed in bank pixel coords; scale to capture.
    pts = np.asarray(best.get("best_pts"), dtype=np.float32)
    if pts.shape[0] > 1:
        wb = float(best.get("Wb", wc)) or wc
        hb = float(best.get("Hb", hc)) or hc
        su, sv = wc / wb, hc / hb
        pts_scaled = pts.copy()
        pts_scaled[:, 0] *= su
        pts_scaled[:, 1] *= sv
        cv.polylines(dbg, [pts_scaled.astype(np.int32)], True, (0, 0, 255), 2)
        uc = float(pts_scaled[:, 0].mean())
        vc = float(pts_scaled[:, 1].mean())
        cv.circle(dbg, (int(uc), int(vc)), 4, (0, 0, 255), -1)

    lines = [
        f"Bracket: {bracket}",
        f"Pack: {tag}",
        f"theta={best['best_th']:.2f} deg",
        f"Match score={best['best_sc']:.3f}",
        f"inliers={best['inlier']:.3f}",
        f"scale s={scale_value:.5f} (Z_ref/Z_med)" if scale_value is not None else "scale s=N/A",
    ]
    for i, text in enumerate(lines):
        cv.putText(dbg, text, (12, 28 + i * 26), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv.LINE_AA)
    return dbg, lines


def detection_review_ui(
    color_capture: np.ndarray,
    mask: np.ndarray,
    best: Dict[str, Any],
    bracket: str,
    tag: str,
    scale_value: Optional[float],
) -> Tuple[str, List[str]]:
    """Show the 2D match and wait for a decision.

    Returns ``(action, info_lines)`` where ``action`` is ``"continue"``
    (accept and refine in 3D), ``"refresh"`` (recapture), or ``"quit"``.
    """
    dbg, lines = _draw_detection_overlay(color_capture, mask, best, bracket, tag, scale_value)
    cv.putText(
        dbg,
        "Enter: continue to ICP | R: refresh frame | Esc: quit",
        (22, max(34, dbg.shape[0] - 18)),
        cv.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        2,
        cv.LINE_AA,
    )

    win = "Detection - template overlay"
    cv.namedWindow(win, cv.WINDOW_NORMAL)
    cv.imshow(win, dbg)
    action = "quit"
    while True:
        key = cv.waitKey(0) & 0xFFFFFFFF
        if key in (ord("r"), ord("R")):
            action = "refresh"
            break
        if key in (13, 10, ord("s"), ord("S")):  # Enter continues; S kept as alias
            action = "continue"
            break
        if key in (27, ord("q"), ord("Q")):  # Esc quits; Q kept as alias
            action = "quit"
            break
    cv.destroyWindow(win)
    cv.waitKey(1)
    return action, lines


def pose_overlay_ui(
    bracket: str,
    scene_pcd,
    camera_bgr: np.ndarray,
    o3d_intr,
    T_init: np.ndarray,
    T_final: np.ndarray,
    stl_path: Path,
    grasp_config_path: Optional[Path] = None,
    icp_stage_history: Optional[List[Dict[str, Any]]] = None,
    orientation_tag: Optional[str] = None,
) -> None:
    """Interactive Open3D + camera-overlay window for the refined pose.

    Left window (Open3D): scene cloud, seed (red) and final (green) model,
    per-stage meshes, world/pose axes, and grasp markers. Right window
    (OpenCV): the captured frame with a toggleable projected-mask overlay.
    Keys: ``0-5`` overlay modes, ``D``/``S`` toggle meshes, ``V`` cycles
    grasps, ``Enter``/``Esc`` close.
    """
    from copy import deepcopy

    import open3d as o3d
    from open3d.visualization import gui, rendering

    from vision_stack.core import detection as det
    from vision_stack.core import grasps as gr

    geoms: List[Any] = [scene_pcd]
    model_mesh = det.load_model_mesh_centered(stl_path)

    model_guess = deepcopy(model_mesh)
    model_guess.transform(T_init)
    model_guess.paint_uniform_color([0.95, 0.15, 0.15])
    model_guess.compute_vertex_normals()

    model_final = deepcopy(model_mesh)
    model_final.transform(T_final)
    model_final.paint_uniform_color([0.1, 0.85, 0.1])
    model_final.compute_vertex_normals()

    stage_style: Dict[str, Dict[str, Any]] = {
        "coarse": {"mesh_rgb": [0.98, 0.82, 0.22], "mask_bgr": (30, 210, 250), "key": ord("2")},
        "medium": {"mesh_rgb": [0.18, 0.82, 0.92], "mask_bgr": (235, 180, 40), "key": ord("3")},
        "fine": {"mesh_rgb": [0.86, 0.25, 0.98], "mask_bgr": (250, 70, 220), "key": ord("4")},
    }
    stage_meshes: Dict[str, Any] = {}
    stage_masks: Dict[str, np.ndarray] = {}
    for stage in (icp_stage_history or []):
        stage_name = str(stage.get("name", "")).strip().lower()
        if stage_name not in stage_style or stage_name in stage_meshes:
            continue
        T_stage = stage.get("T_after")
        if T_stage is None:
            continue
        try:
            T_stage_np = np.array(T_stage, dtype=np.float64)
        except Exception:
            continue
        if T_stage_np.shape != (4, 4):
            continue
        mesh_stage = deepcopy(model_mesh)
        mesh_stage.transform(T_stage_np)
        mesh_stage.paint_uniform_color(stage_style[stage_name]["mesh_rgb"])
        mesh_stage.compute_vertex_normals()
        stage_meshes[stage_name] = mesh_stage
        stage_masks[stage_name] = det.build_projected_model_mask(
            model_mesh=model_mesh, T_model_to_cam=T_stage_np, o3d_intr=o3d_intr,
            image_shape_hw=(camera_bgr.shape[0], camera_bgr.shape[1]),
        )

    axis_world = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.06)
    axis_final = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05)
    axis_final.transform(T_final)
    geoms.extend([axis_world, axis_final])

    grasp_candidates: List[Tuple[str, dict]] = []
    current_grasp_idx = 0
    current_grasp_label = ""
    grasp_geoms: List[Any] = []
    model_center = None
    if grasp_config_path is not None and Path(grasp_config_path).is_file():
        try:
            grasp_config = gr.load_grasp_config(grasp_config_path)
            grasp_candidates = gr.get_grasp_candidates(bracket, grasp_config)
            if grasp_candidates:
                # Default to the grasp for the detected orientation, not index 0.
                labels = [lbl for lbl, _ in grasp_candidates]
                if orientation_tag in labels:
                    current_grasp_idx = labels.index(orientation_tag)
                current_grasp_label, current_grasp_data = grasp_candidates[current_grasp_idx]
                model_center = gr.get_centered_model_origin(stl_path)
                grasp_geoms = gr.create_grasp_geometries(
                    T_model_to_cam=T_final, grasp_data=current_grasp_data, model_center=model_center
                )
                geoms.extend(grasp_geoms)
        except Exception as ex:
            print(f"[INFO] Grasp visualization disabled: {ex}")

    final_mask = det.build_projected_model_mask(
        model_mesh=model_mesh, T_model_to_cam=T_final, o3d_intr=o3d_intr,
        image_shape_hw=(camera_bgr.shape[0], camera_bgr.shape[1]),
    )
    init_mask = det.build_projected_model_mask(
        model_mesh=model_mesh, T_model_to_cam=T_init, o3d_intr=o3d_intr,
        image_shape_hw=(camera_bgr.shape[0], camera_bgr.shape[1]),
    )

    camera_modes: List[Tuple[str, Optional[np.ndarray], Tuple[int, int, int]]] = [
        ("none", None, (0, 0, 0)),
        ("init", init_mask, (0, 0, 255)),
    ]
    for stage_name in ("coarse", "medium", "fine"):
        if stage_name in stage_masks:
            camera_modes.append((stage_name, stage_masks[stage_name], stage_style[stage_name]["mask_bgr"]))
    camera_modes.append(("final", final_mask, (0, 255, 0)))

    camera_key_to_idx: Dict[int, int] = {ord("0"): 0, ord("1"): 1}
    for idx, (name, _mask, _color) in enumerate(camera_modes):
        if name == "coarse":
            camera_key_to_idx[ord("2")] = idx
        elif name == "medium":
            camera_key_to_idx[ord("3")] = idx
        elif name == "fine":
            camera_key_to_idx[ord("4")] = idx
        elif name == "final":
            camera_key_to_idx[ord("5")] = idx
    cam_mode_idx = camera_key_to_idx.get(ord("5"), len(camera_modes) - 1)
    cam_win = "Final camera overlay (0:none 1:init 2:coarse 3:medium 4:fine 5:final)"

    app = gui.Application.instance
    app.initialize()
    window = app.create_window("Bracket pose overlay (scene, stage toggles, final)", 1024, 768)
    widget = gui.SceneWidget()
    widget.scene = rendering.Open3DScene(window.renderer)
    scene = widget.scene
    scene.set_background([0.1, 0.1, 0.12, 1.0])
    window.add_child(widget)

    def on_layout(_context):
        widget.frame = window.content_rect

    window.set_on_layout(on_layout)

    def add_geometry(name, geometry):
        material = rendering.MaterialRecord()
        if isinstance(geometry, o3d.geometry.LineSet):
            material.shader = "unlitLine"
            material.line_width = 3.0
        elif isinstance(geometry, o3d.geometry.PointCloud):
            material.shader = "defaultUnlit"
            material.point_size = 3.0
        else:
            material.shader = "defaultLit"
        scene.add_geometry(name, geometry, material)

    for index, geometry in enumerate(geoms):
        add_geometry(f"base_{index}", geometry)
    add_geometry("initial", model_guess)
    add_geometry("final", model_final)
    for stage_name, geometry in stage_meshes.items():
        add_geometry(f"stage_{stage_name}", geometry)
        scene.show_geometry(f"stage_{stage_name}", False)
    bounds_points = np.vstack([
        point for geometry in (scene_pcd, model_guess, model_final)
        for point in (geometry.get_min_bound(), geometry.get_max_bound())
    ])
    bounds = o3d.geometry.AxisAlignedBoundingBox(
        bounds_points.min(axis=0), bounds_points.max(axis=0)
    )
    widget.setup_camera(60.0, bounds, bounds.get_center())

    state = {
        "show_red": True, "show_green": True,
        "stage_visible": {name: False for name in stage_meshes},
        "grasp_idx": current_grasp_idx, "grasp_label": current_grasp_label,
        "grasp_geoms": grasp_geoms,
        "grasp_names": [f"base_{index}" for index in range(len(geoms) - len(grasp_geoms), len(geoms))],
        "closed": False,
    }

    def toggle_red():
        state["show_red"] = not state["show_red"]
        scene.show_geometry("initial", state["show_red"])

    def toggle_green():
        state["show_green"] = not state["show_green"]
        scene.show_geometry("final", state["show_green"])

    def toggle_stage(stage_name: str):
        if stage_name not in stage_meshes:
            return
        state["stage_visible"][stage_name] = not state["stage_visible"][stage_name]
        scene.show_geometry(f"stage_{stage_name}", state["stage_visible"][stage_name])

    def cycle_grasp():
        if not grasp_candidates or model_center is None:
            return
        for name in state["grasp_names"]:
            scene.remove_geometry(name)
        state["grasp_idx"] = (state["grasp_idx"] + 1) % len(grasp_candidates)
        state["grasp_label"], grasp_data = grasp_candidates[state["grasp_idx"]]
        state["grasp_geoms"] = gr.create_grasp_geometries(
            T_model_to_cam=T_final, grasp_data=grasp_data, model_center=model_center
        )
        state["grasp_names"] = []
        for index, geometry in enumerate(state["grasp_geoms"]):
            name = f"grasp_{index}"
            add_geometry(name, geometry)
            state["grasp_names"].append(name)

    def handle_key(key):
        nonlocal cam_mode_idx
        if key in (ord("d"), ord("D")):
            toggle_red()
        elif key in (ord("s"), ord("S")):
            toggle_green()
        elif key in (ord("v"), ord("V")):
            cycle_grasp()
        elif key in (13, 10, 27, ord("q"), ord("Q")):
            state["closed"] = True
        elif key not in camera_key_to_idx:
            return False
        for stage_name, style in stage_style.items():
            if key == style["key"]:
                toggle_stage(stage_name)
        if key in camera_key_to_idx:
            cam_mode_idx = camera_key_to_idx[key]
        window.post_redraw()
        return True

    def on_key(event):
        return event.type == gui.KeyEvent.Type.DOWN and handle_key(int(event.key))

    def on_close():
        state["closed"] = True
        return True

    window.set_on_key(on_key)
    window.set_on_close(on_close)

    def build_cam_view(mode_idx: int) -> np.ndarray:
        out = camera_bgr.copy()
        mode_name, mode_mask, mode_color = camera_modes[mode_idx]
        if mode_mask is not None:
            out = det.apply_colored_overlay_from_mask(out, mode_mask, mode_color, alpha=0.45)
        cv.putText(
            out, "0:none 1:init 2:coarse 3:medium 4:fine 5:final | D:red S:final V:grasp  Enter/Esc:close",
            (18, 30), cv.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv.LINE_AA,
        )
        cv.putText(
            out, f"overlay: {mode_name} | grasp: {state['grasp_label'] or 'none'}",
            (18, 60), cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv.LINE_AA,
        )
        return out

    try:
        while not state["closed"]:
            if not app.run_one_tick():
                break
            cv.imshow(cam_win, build_cam_view(cam_mode_idx))
            key = cv.waitKey(20) & 0xFFFFFFFF
            handle_key(key)
            try:
                if cv.getWindowProperty(cam_win, cv.WND_PROP_VISIBLE) < 1:
                    break
            except Exception:
                pass
    finally:
        try:
            if not state["closed"]:
                state["closed"] = True
            window.close()
            app.run_one_tick()
        except Exception:
            pass
        try:
            cv.destroyWindow(cam_win)
        except Exception:
            pass
        cv.waitKey(1)
