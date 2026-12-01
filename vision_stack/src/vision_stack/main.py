"""Interactive command-line entrypoint for the vision stack."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from vision_stack.core.pipeline import run_smoke_pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CLEAR_SCREEN = "\033[2J\033[H"
RESET = "\033[0m"
DIM = "\033[2m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"

MENU_ITEMS = [
    ("1", "Detect bracket", "detect"),
    ("2", "Generate templates", "templates"),
    ("3", "Edit grasp pose", "edit_grasp"),
    ("4", "Diagnostics (self-test)", "diagnostics"),
    ("Q", "Quit", "quit"),
]

ACTION_BY_KEY = {key.lower(): tag for key, _, tag in MENU_ITEMS}


def enable_ansi_colours() -> None:
    """Enable ANSI escape processing on legacy Windows consoles."""
    if sys.platform != "win32":
        return

    import ctypes

    kernel32 = ctypes.windll.kernel32
    handle = kernel32.GetStdHandle(-11)
    mode = ctypes.c_uint32()
    if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
        kernel32.SetConsoleMode(handle, mode.value | 0x0004)


def render_menu() -> None:
    print(f"{CLEAR_SCREEN}Safran Vision Stack")
    print(f"{DIM}Project root: {PROJECT_ROOT}{RESET}")
    print()
    for key, label, _ in MENU_ITEMS:
        print(f"  [{key}] {label}")
    print()


def action_core_smoke() -> None:
    result = run_smoke_pipeline()
    print(json.dumps(result, indent=2))


def action_realsense_smoke() -> None:
    try:
        with _camera_session(640, 480) as camera:
            color, depth = camera.read_aligned()
            print(json.dumps({
                "status": "ok", "backend": "realsense2_camera",
                "color_shape": list(color.shape), "depth_shape": list(depth.shape),
                "intrinsics": list(camera.intrinsics),
            }, indent=2))
    except Exception as exc:
        print(f"{RED}ROS camera check failed: {exc}{RESET}")


def _find_threshold_files():
    """Locate per-bracket ``color_thresholds.json`` files.

    Returns ``(templates_root, [paths])`` or ``(None, [])`` if none found.
    The single source of truth is ``vision_stack/assets/templates/``.
    """
    root = PROJECT_ROOT / "assets" / "templates"
    found = sorted(root.glob("*/color_thresholds.json"))
    if found:
        return root, found
    return None, []


def _pick_bracket(threshold_files):
    """Prompt the user to choose a bracket. Returns ``(path, class)`` or ``None``."""
    print("Available brackets:")
    for i, path in enumerate(threshold_files, 1):
        print(f"  [{i}] {path.parent.name}")
    try:
        raw = input("Pick one (Enter = 1): ").strip()
    except (EOFError, KeyboardInterrupt):
        return None
    idx = int(raw) - 1 if raw else 0
    if not (0 <= idx < len(threshold_files)):
        print(f"{RED}Invalid selection.{RESET}")
        return None
    path = threshold_files[idx]
    return path, path.parent.name


def action_segmenter_smoke() -> None:
    """Grab one RealSense frame, run HsvSegmenter, and report mask stats."""
    from vision_stack.core import HsvSegmenter, load_hsv_thresholds

    templates_root, threshold_files = _find_threshold_files()
    if not threshold_files:
        print(
            f"{RED}No color_thresholds.json found under templates/. "
            f"Copy your per-bracket folders in first.{RESET}"
        )
        return

    print(f"Using thresholds under: {templates_root}")
    picked = _pick_bracket(threshold_files)
    if picked is None:
        return
    thresholds_path, bracket_class = picked

    thresholds = load_hsv_thresholds(thresholds_path)
    segmenter = HsvSegmenter(thresholds=thresholds)

    image_bgr = _capture_realsense_color(json.loads(thresholds_path.read_text()))
    if image_bgr is None:
        return

    mask = segmenter.segment(image_bgr, bracket_class=bracket_class)

    payload = {
        "status": "ok",
        "bracket_class": bracket_class,
        "thresholds": {
            "low": list(thresholds.low),
            "high": list(thresholds.high),
        },
        "mask": {
            "source": mask.source,
            "shape_hw": list(mask.shape_hw),
            "area_px": mask.area_px,
            "is_empty": mask.is_empty,
            "meta": mask.meta,
        },
    }
    print(json.dumps(payload, indent=2))

    _write_segmenter_debug(image_bgr, mask, tag=f"hsv_{bracket_class}")


def action_segmenter_smoke_yoloe() -> None:
    """Grab one RealSense frame, run YoloeSegmenter, and report."""
    from vision_stack.core import YoloeConfig, YoloeSegmenter, load_yoloe_prompt

    _apply_ca_bundle_if_present()

    templates_root, threshold_files = _find_threshold_files()
    default_prompt = "plastic part"
    bracket_class = "unlabeled"
    if threshold_files:
        print(f"Using bracket configs under: {templates_root}")
        picked = _pick_bracket(threshold_files)
        if picked is None:
            return
        thresholds_path, bracket_class = picked
        default_prompt = load_yoloe_prompt(thresholds_path, default=default_prompt)
    else:
        print(
            f"{YELLOW}No bracket configs found; using a generic prompt.{RESET}"
        )

    try:
        prompt = input(f"Prompt (Enter = {default_prompt!r}): ").strip()
    except (EOFError, KeyboardInterrupt):
        return
    if not prompt:
        prompt = default_prompt

    print(
        f"{DIM}Loading YOLOE model (first call downloads weights "
        f"from GitHub releases)...{RESET}"
    )
    config = YoloeConfig(weights_dir=str(PROJECT_ROOT.parent / "models"))
    segmenter = YoloeSegmenter(prompt=prompt, config=config)

    metadata = json.loads(thresholds_path.read_text()) if threshold_files else None
    image_bgr = _capture_realsense_color(metadata)
    if image_bgr is None:
        return

    try:
        mask = segmenter.segment(image_bgr, bracket_class=bracket_class)
    except RuntimeError as exc:
        print(f"{RED}{exc}{RESET}")
        return

    payload = {
        "status": "ok",
        "bracket_class": bracket_class,
        "prompt": segmenter.prompt,
        "device": segmenter.device,
        "mask": {
            "source": mask.source,
            "shape_hw": list(mask.shape_hw),
            "area_px": mask.area_px,
            "is_empty": mask.is_empty,
            "meta": mask.meta,
        },
    }
    print(json.dumps(payload, indent=2))

    _write_segmenter_debug(
        image_bgr,
        mask,
        tag=f"yoloe_{bracket_class}",
        box_xyxy=mask.meta.get("box_xyxy"),
    )


def _apply_ca_bundle_if_present() -> None:
    """Point TLS libraries at a combined CA bundle if one exists.

    Corporate proxies with TLS interception break Hugging Face downloads
    with SSL verification errors. If ``certs/combined-ca-bundle.crt`` is
    present (certifi + corporate roots), export it via the standard env
    vars so ``requests`` / ``urllib`` / ``curl`` trust the chain.
    """
    import os

    bundle = PROJECT_ROOT / "certs" / "combined-ca-bundle.crt"
    if not bundle.is_file():
        return
    bundle_str = str(bundle)
    for var in ("REQUESTS_CA_BUNDLE", "SSL_CERT_FILE", "CURL_CA_BUNDLE"):
        os.environ.setdefault(var, bundle_str)
    print(f"{DIM}Using CA bundle: {bundle_str}{RESET}")


def _capture_realsense_color(metadata=None):
    """Grab a BGR color frame through the ROS camera driver."""
    metadata = metadata or {}
    try:
        with _camera_session(
            640, 480,
            lock_exposure=bool(metadata.get("lock_exposure", _RS_LOCK_EXPOSURE)),
            exposure_value=float(metadata.get("exposure_value", _RS_EXPOSURE_VALUE)),
            lock_wb=bool(metadata.get("lock_wb", _RS_LOCK_WB)),
            wb_value=float(metadata.get("wb_value", _RS_WB_VALUE)),
        ) as camera:
            return camera.read_color()
    except Exception as exc:
        print(f"{RED}ROS camera capture failed: {exc}{RESET}")
        return None


def _write_segmenter_debug(image_bgr, mask, tag: str, box_xyxy=None) -> None:
    """Write overlay + raw mask to vision_stack/debug/ for eyeballing."""
    debug_dir = PROJECT_ROOT / "debug"
    debug_dir.mkdir(parents=True, exist_ok=True)
    try:
        import cv2 as cv

        overlay = image_bgr.copy()
        overlay[mask.data == 0] = (overlay[mask.data == 0] * 0.35).astype("uint8")
        if box_xyxy is not None and len(box_xyxy) == 4:
            x0, y0, x1, y1 = (int(round(v)) for v in box_xyxy)
            cv.rectangle(overlay, (x0, y0), (x1, y1), (0, 255, 0), 2)
        cv.imwrite(str(debug_dir / f"segmenter_smoke_{tag}.png"), overlay)
        cv.imwrite(str(debug_dir / f"segmenter_smoke_{tag}_mask.png"), mask.data)
        print(f"{GREEN}Wrote debug overlay + mask to {debug_dir}{RESET}")
    except Exception as exc:
        print(f"{YELLOW}Could not write debug images: {exc}{RESET}")


# ---------------------------------------------------------------------------
# Template generation
# ---------------------------------------------------------------------------

# RealSense capture defaults for template generation (locked for repeatability).
_RS_LOCK_EXPOSURE = True
_RS_EXPOSURE_VALUE = 150.0
_RS_LOCK_WB = True
_RS_WB_VALUE = 3800.0


def _camera_session(width, height, **settings):
    try:
        from safran_vision_ros2.live_camera import ROSCameraSession
    except ImportError as exc:
        raise RuntimeError(
            "Live capture requires ROS 2 and the built safran_vision_ros2 package. "
            "Source the ROS environment and workspace install/setup.bash first."
        ) from exc
    return ROSCameraSession(width, height, **settings)


def _bracket_stl_roots():
    """Candidate directories that may contain the bracket STL files."""
    return [
        PROJECT_ROOT / "assets" / "Brackets",
        PROJECT_ROOT.parent / "ros2_vision_integration" / "vision_code" / "Brackets",
        PROJECT_ROOT / "Brackets",
        PROJECT_ROOT.parent / "Brackets",
    ]


def _templates_output_root():
    """Where per-bracket template folders are written."""
    root, _ = _find_threshold_files()
    if root is not None:
        return root
    return PROJECT_ROOT / "assets" / "templates"


def _estimate_z_ref(depth_m, mask, fallback: float) -> float:
    """Median depth (m) inside ``mask``; ``fallback`` if unavailable/empty."""
    import numpy as np

    if depth_m is None or mask is None:
        return fallback
    zs = depth_m[mask > 0]
    zs = zs[(zs > 0.05) & (zs < 5.0)]
    if zs.size == 0:
        return fallback
    return float(np.median(zs))


def action_templates() -> None:
    """Generate a CAD-silhouette template pack for a bracket.

    Camera-connected flow: tune HSV live, estimate Z from depth, preview the
    orientation, then render + save the pack. Explicit offline capture uses
    default intrinsics, saved/default HSV, and a prompted Z.
    """
    from vision_stack.core import HsvSegmenter, HsvThresholds
    from vision_stack.core import templates as tmpl
    from vision_stack.core.templates import CameraIntrinsics, CameraSettings, Orientation
    from vision_stack.interactive import (
        free_orientation_ui,
        hsv_calibration_ui,
        orientation_preview_ui,
    )

    img_w, img_h = tmpl.DEFAULT_IMG_W, tmpl.DEFAULT_IMG_H

    # 1) Choose a bracket that has a resolvable CAD file.
    stl_roots = _bracket_stl_roots()
    available = [
        (name, tmpl.find_bracket_stl(name, stl_roots))
        for name in tmpl.BRACKET_STL_FILENAMES
    ]
    available = [(n, p) for n, p in available if p is not None]
    if not available:
        print(f"{RED}No bracket STL files found under any of:{RESET}")
        for r in stl_roots:
            print(f"  {r}")
        return

    print("Brackets with CAD available:")
    for i, (name, _) in enumerate(available, 1):
        print(f"  [{i}] {name}")
    try:
        raw = input("Pick one (Enter = 1): ").strip()
    except (EOFError, KeyboardInterrupt):
        return
    idx = int(raw) - 1 if raw else 0
    if not (0 <= idx < len(available)):
        print(f"{RED}Invalid selection.{RESET}")
        return
    bracket, stl_path = available[idx]

    out_dir = _templates_output_root() / bracket
    json_path = out_dir / "color_thresholds.json"

    # Seed HSV bounds + exposure/white-balance lock from an existing config, if present.
    init_low, init_high = (90, 30, 40), (130, 255, 255)
    exposure_value, wb_value = _RS_EXPOSURE_VALUE, _RS_WB_VALUE
    if json_path.is_file():
        try:
            existing = json.loads(json_path.read_text())
            init_low = tuple(int(v) for v in existing["hsv_low"])
            init_high = tuple(int(v) for v in existing["hsv_high"])
            exposure_value = float(existing.get("exposure_value", exposure_value))
            wb_value = float(existing.get("wb_value", wb_value))
        except (OSError, ValueError, KeyError):
            pass

    # 2) Load the mesh.
    print(f"{DIM}Loading CAD: {stl_path}{RESET}")
    try:
        vertices, faces = tmpl.load_mesh_centered(stl_path)
    except Exception as exc:
        print(f"{RED}Failed to load mesh: {exc}{RESET}")
        return
    print(f"{DIM}Mesh: {len(vertices)} vertices, {len(faces)} triangles{RESET}")

    # 3) Camera-connected vs headless capture.
    try:
        capture_mode = input("Capture source: [1] ROS camera [2] Offline (Enter = 1): ").strip()
    except (EOFError, KeyboardInterrupt):
        return
    if capture_mode not in ("", "1", "2"):
        print(f"{RED}Invalid capture source.{RESET}")
        return

    if capture_mode != "2":
        try:
            raw = input(f"Exposure to lock, higher=brighter (Enter = {exposure_value:.0f}): ").strip()
            if raw:
                exposure_value = float(raw)
        except (EOFError, KeyboardInterrupt, ValueError):
            pass
        try:
            raw = input(f"White balance in Kelvin to lock (Enter = {wb_value:.0f}): ").strip()
            if raw:
                wb_value = float(raw)
        except (EOFError, KeyboardInterrupt, ValueError):
            pass

        try:
            with _camera_session(
                img_w, img_h, exposure_value=exposure_value, wb_value=wb_value
            ) as cam:
                exposure_value = cam.profile.exposure
                wb_value = cam.profile.white_balance
                fx, fy, cx, cy = cam.intrinsics
                intrinsics = CameraIntrinsics(img_w, img_h, fx, fy, cx, cy)
                print(f"{DIM}Intrinsics fx={fx:.1f} fy={fy:.1f} cx={cx:.1f} cy={cy:.1f}{RESET}")
                print(f"{DIM}Exposure locked at {exposure_value:.0f}, white balance locked at {wb_value:.0f}K{RESET}")
                print("Opening HSV calibration window (S=accept, Q=cancel)...")
                picked = hsv_calibration_ui(
                    cam.read_color, init_low, init_high, bracket_name=bracket
                )
                if picked is None:
                    print(f"{YELLOW}HSV calibration cancelled.{RESET}")
                    return
                hsv_low, hsv_high = picked
                color_bgr, depth_m = cam.read_aligned()
        except Exception as exc:
            print(f"{RED}RealSense capture failed: {exc}{RESET}")
            return

        mask = HsvSegmenter(
            thresholds=HsvThresholds(low=hsv_low, high=hsv_high)
        ).segment(color_bgr, bracket_class=bracket).data
        z_ref = _estimate_z_ref(depth_m, mask, tmpl.DEFAULT_Z_REF)
        print(f"{DIM}Estimated Z_ref = {z_ref:.3f} m{RESET}")
        settings = CameraSettings(
            lock_exposure=_RS_LOCK_EXPOSURE,
            exposure_value=exposure_value,
            lock_wb=_RS_LOCK_WB,
            wb_value=wb_value,
        )
    else:
        print(f"{YELLOW}Offline: using default intrinsics + saved HSV.{RESET}")
        intrinsics = CameraIntrinsics.default(img_w, img_h)
        hsv_low, hsv_high = init_low, init_high
        try:
            raw = input(f"Enter Z_ref in metres (Enter = {tmpl.DEFAULT_Z_REF:.2f}): ").strip()
            z_ref = float(raw) if raw else tmpl.DEFAULT_Z_REF
        except (EOFError, KeyboardInterrupt, ValueError):
            z_ref = tmpl.DEFAULT_Z_REF
        settings = CameraSettings()

    # 4) Confirm orientation visually (axis-aligned or free).
    print("Orientation mode:")
    print("  [1] Axis-aligned (one of the six +/-X/Y/Z views)")
    print("  [2] Free (yaw/pitch/roll, not axis-aligned)")
    try:
        mode_raw = input("Pick (Enter = 1): ").strip()
    except (EOFError, KeyboardInterrupt):
        return

    if mode_raw == "2":
        print("Opening free-orientation preview (Yaw/Pitch/Roll/Spin, S=accept, Q=cancel)...")
        r_base = free_orientation_ui(vertices, faces, intrinsics, z_ref)
        if r_base is None:
            print(f"{YELLOW}Orientation selection cancelled.{RESET}")
            return
        orientation = Orientation.free(r_base)
    else:
        print("Opening orientation preview (Axis/Spin sliders, S=accept, Q=cancel)...")
        picked = orientation_preview_ui(vertices, faces, intrinsics, z_ref)
        if picked is None:
            print(f"{YELLOW}Orientation selection cancelled.{RESET}")
            return
        axis, sign = picked
        orientation = Orientation.from_axis(axis, sign)

    # 5) Optionally author the grasp pose for this orientation before the slow render.
    try:
        raw = input(
            f"\nDefine/adjust grasp pose for {bracket} [{orientation.tag}] now? [Y/n]: "
        ).strip().lower()
    except (EOFError, KeyboardInterrupt):
        return
    if raw in ("", "y", "yes"):
        _launch_grasp_editor(stl_path, bracket, orientation.tag)

    # 6) Render + save.
    print(f"{DIM}Rendering silhouettes for orientation {orientation.tag} ...{RESET}")

    def _progress(done: int, total: int) -> None:
        if done == total or done % 30 == 0:
            print(f"  {done}/{total} templates")

    pack, examples, montage = tmpl.generate_template_pack(
        bracket,
        vertices,
        faces,
        orientation,
        intrinsics,
        z_ref,
        hsv_low,
        hsv_high,
        settings=settings,
        progress=_progress,
    )
    written = tmpl.save_template_pack(pack, out_dir, examples, montage)

    print(f"{GREEN}Saved template pack:{RESET}")
    print(json.dumps(
        {
            "bracket": pack.bracket,
            "axis": pack.axis_tag,
            "templates": pack.num_templates,
            "z_ref_m": round(pack.z_ref, 4),
            "hsv_low": list(pack.hsv_low),
            "hsv_high": list(pack.hsv_high),
            "pack": str(written["pack"]),
            "json": str(written["json"]),
            "debug_dir": str(written["debug_dir"]),
        },
        indent=2,
    ))


def _grasp_config_write_path() -> Path:
    """Resolve the ``grasp_config.yaml`` to edit, defaulting to the assets tree."""
    from vision_stack.core import grasps as gr

    existing = gr.find_grasp_config(_grasp_config_roots())
    if existing is not None:
        return existing
    return PROJECT_ROOT / "assets" / "grasps" / "grasp_config.yaml"


def _launch_grasp_editor(stl_path, bracket: str, tag: str) -> None:
    """Open the interactive 3D grasp editor for one bracket + orientation tag."""
    from vision_stack.core import grasps as gr
    from vision_stack.grasp_editor import edit_grasp_pose

    cfg_path = _grasp_config_write_path()
    existing_entry = None
    if cfg_path.is_file():
        try:
            config = gr.load_grasp_config(cfg_path)
            existing_entry = config.get("grasps", {}).get(bracket, {}).get(tag)
        except Exception:
            existing_entry = None

    print(f"{DIM}Opening grasp editor (Shift+Click to pick; Save/Cancel to close)...{RESET}")
    try:
        result = edit_grasp_pose(
            Path(stl_path), bracket, tag, cfg_path, existing=existing_entry
        )
    except Exception as exc:
        print(f"{RED}Grasp editor failed: {exc}{RESET}")
        return

    if result is None:
        print(f"{YELLOW}Grasp editing cancelled; no changes saved.{RESET}")
        return
    print(f"{GREEN}Saved grasp for {bracket} [{tag}] -> {result['path']}{RESET}")
    print(json.dumps(result["grasp"], indent=2))


def action_edit_grasp() -> None:
    """Standalone entry: pick a bracket + orientation tag and edit its grasp pose."""
    from vision_stack.core import grasps as gr
    from vision_stack.core import templates as tmpl

    stl_roots = _bracket_stl_roots()
    available = [
        (name, tmpl.find_bracket_stl(name, stl_roots))
        for name in tmpl.BRACKET_STL_FILENAMES
    ]
    available = [(n, p) for n, p in available if p is not None]
    if not available:
        print(f"{RED}No bracket STL files found.{RESET}")
        return

    print("Brackets with CAD available:")
    for i, (name, _) in enumerate(available, 1):
        print(f"  [{i}] {name}")
    try:
        raw = input("Pick one (Enter = 1): ").strip()
    except (EOFError, KeyboardInterrupt):
        return
    idx = int(raw) - 1 if raw else 0
    if not (0 <= idx < len(available)):
        print(f"{RED}Invalid selection.{RESET}")
        return
    bracket, stl_path = available[idx]

    cfg_path = _grasp_config_write_path()
    existing_tags: list = []
    if cfg_path.is_file():
        try:
            config = gr.load_grasp_config(cfg_path)
            existing_tags = sorted((config.get("grasps", {}).get(bracket) or {}).keys())
        except Exception:
            existing_tags = []

    if existing_tags:
        print(f"Existing orientations for {bracket}: {', '.join(existing_tags)}")
    print("Enter an orientation tag (e.g. +X, -X, +Y, -Y, +Z, -Z), matching a template pack.")
    try:
        tag = input("Orientation tag (Enter = +Z): ").strip() or "+Z"
    except (EOFError, KeyboardInterrupt):
        return

    _launch_grasp_editor(stl_path, bracket, tag)


def _grasp_config_roots():
    """Candidate directories that may contain ``grasp_config.yaml``."""
    return [
        PROJECT_ROOT / "assets" / "grasps",
        PROJECT_ROOT.parent / "ros2_vision_integration" / "vision_code" / "grasps",
        PROJECT_ROOT.parent / "ros2_vision_integration" / "vision_code",
        PROJECT_ROOT / "grasps",
        PROJECT_ROOT,
    ]


def _no_detection_prompt(color_bgr) -> str:
    """Show a 'no viable detection' frame; return ``"refresh"`` or ``"quit"``."""
    import cv2 as cv

    blank = color_bgr.copy()
    cv.putText(blank, "No viable detection on current frame", (24, 38),
               cv.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv.LINE_AA)
    cv.putText(blank, "Enter: refresh frame  |  Esc: quit", (24, 72),
               cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv.LINE_AA)
    win = "Detection - template overlay"
    cv.namedWindow(win, cv.WINDOW_NORMAL)
    cv.imshow(win, blank)
    action = "quit"
    while True:
        k = cv.waitKey(0) & 0xFFFFFFFF
        if k in (13, 10, ord("r"), ord("R")):  # Enter refreshes; R kept as alias
            action = "refresh"
            break
        if k in (27, ord("q"), ord("Q")):  # Esc quits; Q kept as alias
            action = "quit"
            break
    cv.destroyWindow(win)
    cv.waitKey(1)
    return action


def action_detect() -> None:
    """Detect a bracket's class + 6-DoF pose from a live RealSense capture.

    Two stages: a 2D silhouette match against the per-bracket template packs
    (with an interactive review), then template-seeded multiscale ICP to a
    refined pose shown in an Open3D overlay with grasp markers.
    """
    import numpy as np

    from vision_stack.core import detection as det
    from vision_stack.core import grasps as gr
    from vision_stack.core import templates as tmpl
    from vision_stack.interactive import detection_review_ui, pose_overlay_ui

    templates_root, threshold_files = _find_threshold_files()
    if not threshold_files:
        print(f"{RED}No color_thresholds.json found under templates/. Generate templates first.{RESET}")
        return

    brackets = sorted({p.parent.name for p in threshold_files})
    print(f"{DIM}Loading template packs for: {', '.join(brackets)}{RESET}")
    pack_entries = det.load_pack_entries(brackets, templates_root, log=lambda m: print(f"{DIM}{m}{RESET}"))
    if not pack_entries:
        print(f"{RED}No usable template packs found. Generate templates first.{RESET}")
        return

    max_w = max(e["dims"][0] for e in pack_entries)
    max_h = max(e["dims"][1] for e in pack_entries)

    # Reapply the same exposure/white-balance lock the packs were generated
    # under, so detection sees the same "ISO" as template generation did.
    lock_exposure = bool(pack_entries[0]["thresholds"].get("lock_exposure", _RS_LOCK_EXPOSURE))
    exposure_value = float(pack_entries[0]["thresholds"].get("exposure_value", _RS_EXPOSURE_VALUE))
    lock_wb = bool(pack_entries[0]["thresholds"].get("lock_wb", _RS_LOCK_WB))
    wb_value = float(pack_entries[0]["thresholds"].get("wb_value", _RS_WB_VALUE))
    mismatched = {
        (e["bracket"], e["thresholds"].get("exposure_value"), e["thresholds"].get("wb_value"))
        for e in pack_entries
    }
    if len({(exp, wb) for _, exp, wb in mismatched}) > 1:
        print(
            f"{YELLOW}Bracket packs were generated with different exposure/white-balance "
            f"locks; using {pack_entries[0]['bracket']}'s (exposure={exposure_value:.0f}, "
            f"wb={wb_value:.0f}K). Regenerate templates under one lighting setup for "
            f"consistent detection.{RESET}"
        )
    else:
        print(f"{DIM}Reapplying locked exposure={exposure_value:.0f}, white balance={wb_value:.0f}K "
              f"from template generation.{RESET}")

    best = None
    lines = []
    best_attempt = None

    try:
        with _camera_session(
            max_w,
            max_h,
            lock_exposure=lock_exposure,
            exposure_value=exposure_value,
            lock_wb=lock_wb,
            wb_value=wb_value,
        ) as cam:
            fx, fy, cx, cy = cam.intrinsics
            o3d_intr = det.make_o3d_intrinsic(max_w, max_h, fx, fy, cx, cy)
            print(f"{DIM}Intrinsics fx={fx:.1f} fy={fy:.1f} cx={cx:.1f} cy={cy:.1f}{RESET}")

            # --- 2D detection loop (accept / refresh / quit) ---
            while True:
                color, depth_m = cam.read_aligned()
                if color is None:
                    print(f"{RED}No colour frame received.{RESET}")
                    return
                results = det.evaluate_packs_on_capture(pack_entries, color, log=lambda m: print(f"{DIM}{m}{RESET}"))
                best = det.choose_best_candidate(results)
                if best is None:
                    if _no_detection_prompt(color) == "refresh":
                        continue
                    print(f"{YELLOW}Detection cancelled.{RESET}")
                    return

                mask = det.segment_hsv(color, best["hsv_low"], best["hsv_high"])
                z_med = det.median_depth_in_mask_m(depth_m, mask)
                scale = (best["Z_ref"] / z_med) if (z_med and z_med > 0) else None
                best["_z_med_2d"] = z_med
                print(
                    f"{GREEN}[2D] Best match: {best['bracket']}:{best['tag']}  "
                    f"score={best['best_sc']:.3f}  inliers={best['inlier']:.3f}  "
                    f"theta={best['best_th']:.2f}{RESET}"
                )
                action, lines = detection_review_ui(
                    color, mask, best, best["bracket"], best["tag"], scale
                )
                if action == "refresh":
                    continue
                if action == "quit":
                    print(f"{YELLOW}Detection cancelled.{RESET}")
                    return
                break  # accepted -> 3D refinement

            # --- 3D pose refinement ---
            stl_path = tmpl.find_bracket_stl(best["bracket"], _bracket_stl_roots())
            if stl_path is None:
                print(f"{RED}No CAD (STL) found for '{best['bracket']}'. Cannot run 3D refinement.{RESET}")
                return
            print(f"{DIM}Loading model + building ICP cache from {stl_path.name}...{RESET}")
            assets = det.get_model_assets(stl_path)

            best_attempt, _history, _idx = det.run_pose_refinement(
                best,
                lambda: cam.read_aligned_averaged(det.PCD_AVG_FRAMES),
                o3d_intr,
                stl_path,
                assets,
                log=print,
            )
    except Exception as exc:
        print(f"{RED}Detection failed: {exc}{RESET}")
        return

    if best_attempt is None:
        print(f"{RED}[3D] Detection failed: no valid scene capture produced.{RESET}")
        return

    T_init = np.array(best_attempt["T_init"], dtype=float)
    T_final = np.array(best_attempt["T_final"], dtype=float)
    if not bool(best_attempt["icp_ok"]):
        print(f"{YELLOW}[3D] ICP confidence low; showing seed pose for final display.{RESET}")
        T_final = T_init
    scene_pcd = best_attempt["scene_pcd"]
    final_overlay_bgr = best_attempt["color_bgr"]
    stage_history = best_attempt.get("icp_stage_history", [])

    status = "SUCCESS" if bool(best_attempt.get("icp_ok", False)) else "FAILED (confidence gates)"
    print(f"\n{GREEN if best_attempt.get('icp_ok') else YELLOW}[3D][FINAL] === DETECTION {status} ==={RESET}")
    for t in lines:
        print(f"  {t}")
    print(f"  {det.coverage_banner(best_attempt.get('overlap_coverage'), det.CONSISTENCY_MIN_COVERAGE, bool(best_attempt.get('overlap_ok')))}")
    print(f"  ICP fitness={float(best_attempt.get('fitness', 0.0)):.3f}, "
          f"accepted_stages={int(best_attempt.get('accepted_stages', 0))}, "
          f"scale={best_attempt.get('scale')}")
    print(f"  T_final translation (m): {np.round(T_final[:3, 3], 4).tolist()}")

    grasp_cfg = gr.find_grasp_config(_grasp_config_roots())
    if grasp_cfg is None:
        print(f"{DIM}No grasp_config.yaml found; grasp markers disabled.{RESET}")

    print(f"{DIM}Opening pose overlay (Q/Esc to close)...{RESET}")
    pose_overlay_ui(
        best["bracket"],
        scene_pcd,
        final_overlay_bgr,
        o3d_intr,
        T_init,
        T_final,
        stl_path,
        grasp_config_path=grasp_cfg,
        icp_stage_history=stage_history,
        orientation_tag=best["tag"],
    )


def action_todo(label: str) -> None:
    print(f"{YELLOW}{label} is not implemented yet.{RESET}")


def action_diagnostics() -> None:
    """Run the core / RealSense / segmenter self-tests in one sequence."""
    print(f"{DIM}=== Core check ==={RESET}")
    action_core_smoke()
    print(f"\n{DIM}=== RealSense check ==={RESET}")
    action_realsense_smoke()
    print(f"\n{DIM}=== Segmenter check (HSV) ==={RESET}")
    action_segmenter_smoke()
    try:
        raw = input(
            "\nRun YOLOE segmenter check too (downloads weights on first run)? [y/N]: "
        ).strip().lower()
    except (EOFError, KeyboardInterrupt):
        return
    if raw in ("y", "yes"):
        print(f"\n{DIM}=== Segmenter check (YOLOE) ==={RESET}")
        action_segmenter_smoke_yoloe()


ACTIONS = {
    "core_smoke": action_core_smoke,
    "realsense_smoke": action_realsense_smoke,
    "segmenter_smoke": action_segmenter_smoke,
    "segmenter_smoke_yoloe": action_segmenter_smoke_yoloe,
    "detect": action_detect,
    "templates": action_templates,
    "edit_grasp": action_edit_grasp,
    "diagnostics": action_diagnostics,
}


def main() -> int:
    import os

    # Open3D's GLFW segfaults on the VS Code/WSL Wayland socket; XWayland/X11 works.
    if os.environ.get("DISPLAY"):
        os.environ.pop("WAYLAND_DISPLAY", None)
    enable_ansi_colours()

    while True:
        render_menu()
        try:
            choice = input("Select an option: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0

        tag = ACTION_BY_KEY.get(choice)
        if tag == "quit":
            return 0
        if tag is None:
            print(f"{RED}Unknown option: {choice!r}{RESET}")
            input("Press Enter to continue...")
            continue

        print()
        ACTIONS[tag]()
        print()
        input("Press Enter to continue...")


if __name__ == "__main__":
    raise SystemExit(main())
