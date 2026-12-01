import argparse
import contextlib
import csv
import io
import json
import re
import shutil
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PLAN_PATH = Path(__file__).resolve().parent / "test_plan.json"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import detect_orientation as det
from utils import (
    discover_brackets,
    get_aligned_frames,
    get_realsense_streams,
    load_thresholds,
    pack_tag_from_path,
    paths_for_bracket,
    segment_hsv,
)


@dataclass
class PlanSettings:
    output_dir: str = "reliability_results"
    session_name: str = ""
    label: str = ""
    total_trials: int = 1
    notes: str = ""
    skip_precheck: bool = False
    validate_only: bool = False
    full_recaptures_on_failure: int = 1


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Headless reliability runner for bracket orientation detection (2D + 3D)."
    )
    p.add_argument(
        "--plan",
        default=str(DEFAULT_PLAN_PATH),
        help="Path to plan JSON (default: test/test_plan.json).",
    )
    p.add_argument(
        "--output",
        default="",
        help="Output root directory (overrides JSON session.output_dir when set).",
    )
    p.add_argument("--session-name", default="", help="Optional session name suffix.")
    p.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate plan and pack availability, then exit without camera execution.",
    )
    p.add_argument(
        "--skip-precheck",
        action="store_true",
        help="Skip the live HSV pre-check window.",
    )
    return p.parse_args()


def load_plan(plan_path: Path) -> PlanSettings:
    if not plan_path.exists():
        raise FileNotFoundError(f"Plan file not found: {plan_path}")

    settings = PlanSettings()
    suffix = plan_path.suffix.lower()

    if suffix == ".json":
        data = json.loads(plan_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            # Session-level settings only.
            session_cfg = data.get("session", {})
            if isinstance(session_cfg, dict):
                out_dir = session_cfg.get("output_dir")
                if isinstance(out_dir, str) and out_dir.strip():
                    settings.output_dir = out_dir.strip()

                session_name = session_cfg.get("session_name")
                if isinstance(session_name, str):
                    settings.session_name = session_name.strip()

                label = session_cfg.get("label")
                if isinstance(label, str):
                    settings.label = label.strip()

                notes = session_cfg.get("notes")
                if isinstance(notes, str):
                    settings.notes = notes.strip()

                total_trials = session_cfg.get("total_trials")
                if total_trials is not None:
                    try:
                        settings.total_trials = int(total_trials)
                    except Exception as e:
                        raise ValueError(f"Invalid session.total_trials '{total_trials}'.") from e

                skip_precheck = session_cfg.get("skip_precheck")
                if isinstance(skip_precheck, bool):
                    settings.skip_precheck = skip_precheck

                validate_only = session_cfg.get("validate_only")
                if isinstance(validate_only, bool):
                    settings.validate_only = validate_only

                full_recaptures = session_cfg.get("full_recaptures_on_failure")
                if full_recaptures is not None:
                    try:
                        settings.full_recaptures_on_failure = int(full_recaptures)
                    except Exception as e:
                        raise ValueError(
                            f"Invalid session.full_recaptures_on_failure '{full_recaptures}'."
                        ) from e

            # Backward compatibility: if old tests[] exists and total_trials is not set,
            # use the first enabled row to populate session-level fields.
            if "total_trials" not in session_cfg:
                tests_legacy = data.get("tests", [])
                if isinstance(tests_legacy, list):
                    for idx, item in enumerate(tests_legacy, start=1):
                        if not isinstance(item, dict):
                            continue
                        enabled = item.get("enabled", True)
                        if isinstance(enabled, bool) and not enabled:
                            continue
                        t_raw = item.get("trials", None)
                        if t_raw is not None:
                            try:
                                settings.total_trials = int(t_raw)
                            except Exception:
                                pass
                        if not settings.label:
                            settings.label = str(item.get("label", f"test_{idx}")).strip()
                        if not settings.notes:
                            settings.notes = str(item.get("notes", "")).strip()
                        print("[WARN] Legacy tests[] format detected; using first enabled row for session settings.")
                        break
        elif isinstance(data, list):
            raise ValueError("List-style plans are no longer supported. Use {\"session\": {...}} format.")
        else:
            raise ValueError("JSON plan must be an object with key 'session'.")
    else:
        raise ValueError("Plan file must be .json")

    if settings.total_trials <= 0:
        raise ValueError("session.total_trials must be > 0.")
    if settings.full_recaptures_on_failure < 0:
        raise ValueError("session.full_recaptures_on_failure must be >= 0.")
    if not settings.label:
        settings.label = settings.session_name if settings.session_name else "session_test"

    return settings


def load_pack_entries_auto_discovered() -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    pack_entries: List[Dict[str, Any]] = []
    bracket_thresholds: Dict[str, Dict[str, Any]] = {}
    brackets = discover_brackets(det.TEMPLATES_ROOT)
    if not brackets:
        raise RuntimeError(
            "No valid templates found. Ensure templates/<bracket>/ contains color_thresholds.json "
            "and at least one template_pack_<bracket>_*.npz file."
        )

    for b in brackets:
        _, pack_list, json_path = paths_for_bracket(b, det.TEMPLATES_ROOT)
        if not pack_list:
            raise RuntimeError(f"No template packs found for bracket '{b}'.")

        thresholds = load_thresholds(json_path)
        bracket_thresholds[b] = thresholds

        for pack_path in pack_list:
            tag = pack_tag_from_path(pack_path, b)
            bank, dims = det.load_template_pack(pack_path)
            pack_entries.append(
                {
                    "bracket": b,
                    "tag": tag,
                    "pack_path": pack_path,
                    "thresholds": thresholds,
                    "bank": bank,
                    "dims": dims,
                }
            )

    if not pack_entries:
        raise RuntimeError("No pack entries loaded.")

    return pack_entries, bracket_thresholds


def prompt_continue(msg: str) -> bool:
    val = input(msg).strip().lower()
    return val not in {"q", "quit", "x", "exit"}


def run_hsv_precheck(
    pipe,
    align,
    bracket: str,
    hsv_low: Tuple[int, int, int],
    hsv_high: Tuple[int, int, int],
) -> bool:
    win = f"HSV pre-check [{bracket}] (C: continue, Q/Esc: abort)"
    cv.namedWindow(win, cv.WINDOW_NORMAL)

    try:
        while True:
            color_fr, _ = get_aligned_frames(pipe, align)
            color = np.asanyarray(color_fr.get_data())
            mask = segment_hsv(color, hsv_low, hsv_high)

            overlay = color.copy()
            overlay[mask > 0] = (40, 255, 40)
            view = cv.addWeighted(overlay, 0.40, color, 0.60, 0.0)

            cv.putText(
                view,
                f"{bracket} mask pre-check | C: continue | Q/Esc: abort",
                (18, 32),
                cv.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv.LINE_AA,
            )

            cv.imshow(win, view)
            k = cv.waitKey(20) & 0xFFFFFFFF
            if k in (ord("c"), ord("C"), 13, 10):
                return True
            if k in (ord("q"), ord("Q"), 27):
                return False
    finally:
        try:
            cv.destroyWindow(win)
        except Exception:
            pass


def make_stitched_image(raw_bgr: np.ndarray, overlay_bgr: np.ndarray, meta: Optional[Dict[str, Any]] = None) -> np.ndarray:
    h = min(raw_bgr.shape[0], overlay_bgr.shape[0])
    w = min(raw_bgr.shape[1], overlay_bgr.shape[1])

    left = raw_bgr[:h, :w].copy()
    right = overlay_bgr[:h, :w].copy()

    cv.putText(left, "Raw", (14, 32), cv.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv.LINE_AA)
    cv.putText(right, "Detected overlay", (14, 32), cv.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv.LINE_AA)

    if meta:
        lines: List[str] = []
        det_b = str(meta.get("detected_bracket", "")).strip()
        det_o = str(meta.get("detected_orientation", "")).strip()
        if det_b or det_o:
            lines.append(f"bracket: {det_b or 'n/a'}")
            lines.append(f"orientation: {det_o or 'n/a'}")

        T_final = meta.get("T_final", None)
        if isinstance(T_final, np.ndarray) and T_final.shape == (4, 4):
            tx, ty, tz = float(T_final[0, 3]), float(T_final[1, 3]), float(T_final[2, 3])
            lines.append(f"xyz(m): {tx:+.3f}, {ty:+.3f}, {tz:+.3f}")
            roll, pitch, yaw = rotation_matrix_to_rpy_deg(T_final[:3, :3])
            lines.append(f"rpy(deg): {roll:+.1f}, {pitch:+.1f}, {yaw:+.1f}")

        fit = meta.get("icp_fitness", None)
        cov = meta.get("overlap_coverage", None)
        if fit is not None or cov is not None:
            fit_s = "n/a" if fit is None else f"{float(fit):.3f}"
            cov_s = "n/a" if cov is None else f"{float(cov):.3f}"
            lines.append(f"fitness: {fit_s}  cov: {cov_s}")

        if lines:
            font = cv.FONT_HERSHEY_SIMPLEX
            scale = 0.45
            thickness = 1
            pad_left = 14
            pad_bottom = 14
            line_h = 16

            y0 = right.shape[0] - pad_bottom - (len(lines) - 1) * line_h
            for i, line in enumerate(lines):
                y = y0 + i * line_h
                # Draw a dark shadow first for readability on bright backgrounds.
                cv.putText(right, line, (pad_left + 1, y + 1), font, scale, (0, 0, 0), thickness + 1, cv.LINE_AA)
                cv.putText(right, line, (pad_left, y), font, scale, (240, 240, 240), thickness, cv.LINE_AA)

    gap = np.full((h, 8, 3), 24, dtype=np.uint8)
    return np.hstack([left, gap, right])


def rotation_matrix_to_rpy_deg(R: np.ndarray) -> Tuple[float, float, float]:
    # ZYX yaw-pitch-roll convention, returning roll(X), pitch(Y), yaw(Z).
    sy = float(np.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0]))
    singular = sy < 1e-6
    if not singular:
        roll = float(np.arctan2(R[2, 1], R[2, 2]))
        pitch = float(np.arctan2(-R[2, 0], sy))
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    else:
        roll = float(np.arctan2(-R[1, 2], R[1, 1]))
        pitch = float(np.arctan2(-R[2, 0], sy))
        yaw = 0.0
    return float(np.degrees(roll)), float(np.degrees(pitch)), float(np.degrees(yaw))


def rotation_matrix_to_quat_xyzw(R: np.ndarray) -> Tuple[float, float, float, float]:
    # Robust matrix->quaternion conversion; quaternion is (x, y, z, w).
    tr = float(np.trace(R))
    if tr > 0.0:
        S = float(np.sqrt(tr + 1.0) * 2.0)
        qw = 0.25 * S
        qx = float((R[2, 1] - R[1, 2]) / S)
        qy = float((R[0, 2] - R[2, 0]) / S)
        qz = float((R[1, 0] - R[0, 1]) / S)
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        S = float(np.sqrt(max(0.0, 1.0 + R[0, 0] - R[1, 1] - R[2, 2])) * 2.0)
        qw = float((R[2, 1] - R[1, 2]) / S)
        qx = 0.25 * S
        qy = float((R[0, 1] + R[1, 0]) / S)
        qz = float((R[0, 2] + R[2, 0]) / S)
    elif R[1, 1] > R[2, 2]:
        S = float(np.sqrt(max(0.0, 1.0 + R[1, 1] - R[0, 0] - R[2, 2])) * 2.0)
        qw = float((R[0, 2] - R[2, 0]) / S)
        qx = float((R[0, 1] + R[1, 0]) / S)
        qy = 0.25 * S
        qz = float((R[1, 2] + R[2, 1]) / S)
    else:
        S = float(np.sqrt(max(0.0, 1.0 + R[2, 2] - R[0, 0] - R[1, 1])) * 2.0)
        qw = float((R[1, 0] - R[0, 1]) / S)
        qx = float((R[0, 2] + R[2, 0]) / S)
        qy = float((R[1, 2] + R[2, 1]) / S)
        qz = 0.25 * S
    return qx, qy, qz, qw


def run_single_trial(
    pipe,
    align,
    depth_scale: float,
    pack_entries: List[Dict[str, Any]],
    model_asset_cache: Dict[str, Dict[str, Any]],
    full_recaptures_on_failure: int,
) -> Dict[str, Any]:
    def run_detector_capture() -> Tuple[Dict[str, Any], List[str]]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            res = det.run_single_headless_trial(
                pipe=pipe,
                align=align,
                depth_scale=depth_scale,
                pack_entries=pack_entries,
                model_asset_cache=model_asset_cache,
                force_all_icp_stages=True,
            )

        filtered: List[str] = []
        for line in buf.getvalue().splitlines():
            s = line.strip()
            if not s:
                continue
            if re.search(r"^\[ICP [^\]]+\].*\((accepted|rejected)\)$", s):
                filtered.append(s)
                continue
            if re.search(r"^\[ICP [^\]]+\] (skipped|failed|early-stop)", s):
                filtered.append(s)
                continue
        return res, filtered

    def is_confident(res: Dict[str, Any]) -> bool:
        return (str(res.get("status", "")) == "ok") and bool(res.get("icp_ok", False))

    def rank_tuple(res: Dict[str, Any]) -> Tuple[int, float, float]:
        gate = 1 if is_confident(res) else 0
        cov = float(res.get("overlap_coverage", 0.0) or 0.0)
        fit = float(res.get("icp_fitness", 0.0) or 0.0)
        return (gate, cov, fit)

    best_res, best_icp_lines = run_detector_capture()
    full_capture_logs: List[Dict[str, Any]] = [
        {"capture_idx": 1, "icp_lines": best_icp_lines}
    ]

    full_attempts = 1
    if not is_confident(best_res):
        for recapture_idx in range(1, full_recaptures_on_failure + 1):
            print(
                f"[RECAPTURE] Low confidence on full capture {full_attempts}; "
                f"running full re-capture {recapture_idx}/{full_recaptures_on_failure} (2D+3D)."
            )
            cand, cand_icp_lines = run_detector_capture()
            full_attempts += 1
            full_capture_logs.append(
                {"capture_idx": full_attempts, "icp_lines": cand_icp_lines}
            )
            if rank_tuple(cand) > rank_tuple(best_res):
                best_res = cand
            if is_confident(cand):
                break

    best_res["full_capture_attempts"] = full_attempts
    best_res["full_capture_logs"] = full_capture_logs
    return best_res


def write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    def excel_safe(val: Any) -> Any:
        if not isinstance(val, str):
            return val
        if len(val) == 0:
            return val
        # Prevent spreadsheet formula interpretation for values like +Z, -X, =SUM(...), @...
        if val[0] in ("=", "+", "-", "@"):
            return "'" + val
        return val

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: excel_safe(r.get(k, "")) for k in fieldnames})


def build_summary(trial_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in trial_rows:
        grouped[(row["detected_bracket"], row["detected_orientation"])].append(row)

    out: List[Dict[str, Any]] = []
    for (bracket, tag), rows in sorted(grouped.items(), key=lambda x: (x[0][0], x[0][1])):
        total = len(rows)
        detected = sum(1 for r in rows if str(r["status"]) == "ok")
        confident = sum(1 for r in rows if str(r["algo_confident"]).lower() == "true")
        manual_pass = sum(1 for r in rows if str(r.get("manual_label", "")).strip().lower() == "pass")
        manual_fail = sum(1 for r in rows if str(r.get("manual_label", "")).strip().lower() == "fail")

        out.append(
            {
                "detected_bracket": bracket,
                "detected_orientation": tag,
                "trials_total": total,
                "detections_ok": detected,
                "algo_confident_count": confident,
                "algo_confident_rate_pct": f"{(100.0 * confident / max(1, total)):.2f}",
                "manual_pass_count": manual_pass,
                "manual_fail_count": manual_fail,
            }
        )

    return out


def main() -> None:
    args = parse_args()

    plan_path = Path(args.plan).resolve()
    settings = load_plan(plan_path)

    output_root_raw = args.output if args.output else settings.output_dir
    output_root_path = Path(output_root_raw)
    if output_root_path.is_absolute():
        output_root = output_root_path
    else:
        # Keep relative output paths anchored to the plan location (test/ by default).
        output_root = (plan_path.parent / output_root_path).resolve()

    session_name = args.session_name.strip() if args.session_name.strip() else settings.session_name.strip()
    session_label = settings.label.strip() if settings.label.strip() else (session_name if session_name else "session_test")
    skip_precheck = bool(args.skip_precheck or settings.skip_precheck)
    validate_only = bool(args.validate_only or settings.validate_only)
    total_trials = int(settings.total_trials)
    full_recaptures_on_failure = int(settings.full_recaptures_on_failure)

    pack_entries, bracket_thresholds = load_pack_entries_auto_discovered()
    discovered_brackets = sorted(set(str(e["bracket"]) for e in pack_entries))
    discovered_pairs = sorted(set((str(e["bracket"]), str(e["tag"])) for e in pack_entries))

    print(f"[INFO] Session label: {session_label}")
    print(f"[INFO] Total trials: {total_trials}")
    print(f"[INFO] Full re-captures on low confidence: {full_recaptures_on_failure}")
    print(f"[INFO] Auto-discovered brackets: {', '.join(discovered_brackets)}")
    print(f"[INFO] Auto-discovered templates: {', '.join(f'{b}:{t}' for b, t in discovered_pairs)}")
    print(f"[INFO] Loaded packs: {len(pack_entries)}")

    if validate_only:
        print("[OK] Plan and template packs validated.")
        return

    maxW = max(e["dims"][0] for e in pack_entries)
    maxH = max(e["dims"][1] for e in pack_entries)

    lock_exp = pack_entries[0]["thresholds"]["lock_exposure"]
    exp_val = pack_entries[0]["thresholds"]["exposure_value"]
    lock_wb = pack_entries[0]["thresholds"]["lock_wb"]
    wb_val = pack_entries[0]["thresholds"]["wb_value"]

    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = f"_{session_name}" if session_name else ""
    session_id = f"session_{now}{suffix}"
    session_dir = output_root / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    images_dir = session_dir / "images"
    jsons_dir = session_dir / "jsons"
    images_dir.mkdir(parents=True, exist_ok=True)
    jsons_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "session_id": session_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "plan_file": "jsons/test_plan.json",
        "output_dir": str(session_dir),
        "session": {
            "label": session_label,
            "session_name": session_name,
            "total_trials": total_trials,
            "notes": settings.notes,
            "skip_precheck": skip_precheck,
            "validate_only": validate_only,
                "full_recaptures_on_failure": full_recaptures_on_failure,
        },
        "discovered_templates": [f"{b}:{t}" for b, t in discovered_pairs],
        "layout": {
            "summary_csv": "summary.csv",
            "trials_csv": "trials.csv",
            "images_dir": "images/",
            "jsons_dir": "jsons/",
        },
    }
    # Keep an exact copy of the input plan with each session for traceability.
    copied_plan_path = jsons_dir / "test_plan.json"
    shutil.copyfile(plan_path, copied_plan_path)
    (session_dir / "session_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"[INFO] Session output: {session_dir}")

    pipe, align, depth_scale = get_realsense_streams(
        maxW,
        maxH,
        fps=30,
        lock_exposure=lock_exp,
        exposure_value=exp_val,
        lock_wb=lock_wb,
        wb_value=wb_val,
    )

    trial_rows: List[Dict[str, Any]] = []
    model_asset_cache: Dict[str, Dict[str, Any]] = {}

    try:
        prechecked_brackets: set[str] = set()

        if not skip_precheck:
            for bracket in discovered_brackets:
                if bracket in prechecked_brackets:
                    continue
                th = bracket_thresholds[bracket]
                ok = run_hsv_precheck(
                    pipe=pipe,
                    align=align,
                    bracket=bracket,
                    hsv_low=tuple(th["hsv_low"]),
                    hsv_high=tuple(th["hsv_high"]),
                )
                if not ok:
                    print("[INFO] Session aborted during pre-check.")
                    raise KeyboardInterrupt
                prechecked_brackets.add(bracket)

        print("\n" + "=" * 70)
        print(f"[SESSION] {session_label} | trials={total_trials}")
        if settings.notes:
            print(f"[SESSION NOTE] {settings.notes}")
        print("=" * 70)

        for trial_idx in range(1, total_trials + 1):
            go = prompt_continue(
                f"[PROMPT] Move bracket to next pose for {session_label} | "
                f"trial {trial_idx}/{total_trials}. Press Enter to run or 'q' to stop: "
            )
            if not go:
                print("[INFO] Session stopped by user.")
                raise KeyboardInterrupt

            ts = datetime.now().isoformat(timespec="seconds")

            trial_res = run_single_trial(
                pipe=pipe,
                align=align,
                depth_scale=depth_scale,
                pack_entries=pack_entries,
                model_asset_cache=model_asset_cache,
                full_recaptures_on_failure=full_recaptures_on_failure,
            )

            for cap_log in trial_res.get("full_capture_logs", []):
                cap_idx = int(cap_log.get("capture_idx", 0))
                icp_lines = cap_log.get("icp_lines", []) or []
                if icp_lines:
                    print(f"[ICP][CAPTURE {cap_idx}]")
                    for ln in icp_lines:
                        print(f"  {ln}")

            raw = trial_res["color_raw"]
            overlay = trial_res["overlay"]
            stitched = make_stitched_image(
                raw,
                overlay,
                meta={
                    "detected_bracket": trial_res.get("detected_bracket", ""),
                    "detected_orientation": trial_res.get("detected_tag", ""),
                    "T_final": trial_res.get("T_final", None),
                    "icp_fitness": trial_res.get("icp_fitness", None),
                    "overlap_coverage": trial_res.get("overlap_coverage", None),
                },
            )
            stitched_path = images_dir / f"trial_{trial_idx:04d}_stitched.png"
            cv.imwrite(str(stitched_path), stitched)

            algo_confident = bool(
                str(trial_res.get("status", "")) == "ok"
                and bool(trial_res.get("icp_ok", False))
            )

            T_final = trial_res.get("T_final", None)
            tx = ty = tz = None
            roll = pitch = yaw = None
            qx = qy = qz = qw = None
            T_flat = ""
            if isinstance(T_final, np.ndarray) and T_final.shape == (4, 4):
                tx = float(T_final[0, 3])
                ty = float(T_final[1, 3])
                tz = float(T_final[2, 3])
                roll, pitch, yaw = rotation_matrix_to_rpy_deg(T_final[:3, :3])
                qx, qy, qz, qw = rotation_matrix_to_quat_xyzw(T_final[:3, :3])
                T_flat = " ".join([f"{float(v):.8f}" for v in T_final.reshape(-1)])

            trial_record = {
                "timestamp": ts,
                "session_id": session_id,
                "trial_index": trial_idx,
                "detected_bracket": trial_res["detected_bracket"],
                "detected_orientation": trial_res["detected_tag"],
                "status": trial_res["status"],
                "cam_to_bracket_tx_m": "" if tx is None else f"{tx:.6f}",
                "cam_to_bracket_ty_m": "" if ty is None else f"{ty:.6f}",
                "cam_to_bracket_tz_m": "" if tz is None else f"{tz:.6f}",
                "cam_to_bracket_roll_deg": "" if roll is None else f"{roll:.3f}",
                "cam_to_bracket_pitch_deg": "" if pitch is None else f"{pitch:.3f}",
                "cam_to_bracket_yaw_deg": "" if yaw is None else f"{yaw:.3f}",
                "cam_to_bracket_qx": "" if qx is None else f"{qx:.6f}",
                "cam_to_bracket_qy": "" if qy is None else f"{qy:.6f}",
                "cam_to_bracket_qz": "" if qz is None else f"{qz:.6f}",
                "cam_to_bracket_qw": "" if qw is None else f"{qw:.6f}",
                "cam_to_bracket_T_rowmajor": T_flat,
                "best_score": f"{float(trial_res['best_sc']):.6f}",
                "inlier": f"{float(trial_res['inlier']):.6f}",
                "theta_deg": f"{float(trial_res['best_th']):.3f}",
                "icp_fitness": f"{float(trial_res['icp_fitness']):.6f}",
                "icp_accepted_stages": int(trial_res["icp_accepted_stages"]),
                "icp_ok": bool(trial_res["icp_ok"]),
                "scale": (
                    ""
                    if trial_res["scale"] is None
                    else f"{float(trial_res['scale']):.6f}"
                ),
                "scale_ok": bool(trial_res["scale_ok"]),
                "overlap_ok": bool(trial_res.get("overlap_ok", False)),
                "overlap_coverage": f"{float(trial_res.get('overlap_coverage', 0.0)):.6f}",
                "overlap_iou": f"{float(trial_res.get('overlap_iou', 0.0)):.6f}",
                "attempt_idx": (
                    ""
                    if trial_res.get("attempt_idx") is None
                    else int(trial_res.get("attempt_idx"))
                ),
                "rank_key": str(trial_res.get("rank_key", "")),
                "reason": str(trial_res.get("reason", "")),
                "full_capture_attempts": int(trial_res.get("full_capture_attempts", 1)),
                "algo_confident": bool(algo_confident),
                "evidence_image": str(stitched_path.relative_to(session_dir)).replace("\\", "/"),
            }
            trial_rows.append(trial_record)

            trial_sidecar = jsons_dir / f"trial_{trial_idx:04d}.json"
            trial_sidecar.write_text(json.dumps(trial_record, indent=2), encoding="utf-8")

            print(
                f"[TRIAL] {session_label} #{trial_idx}/{total_trials} | "
                f"det={trial_record['detected_bracket']}:{trial_record['detected_orientation']} | "
                f"status={trial_record['status']} | algo_confident={trial_record['algo_confident']}"
            )

            if not algo_confident:
                fail_reason = str(trial_res.get("reason", "")).strip()
                fail_reason = fail_reason if fail_reason else "unspecified confidence-gate failure"
                print("[WARN] ----------------------------------------------------------------")
                print(
                    f"[WARN] PREVIOUS TRIAL FAILED: {session_label} #{trial_idx}/{total_trials}"
                )
                if str(trial_res.get("status", "")) != "ok":
                    print(
                        "[WARN] No reliable bracket detection from previous trial "
                        f"(status={trial_res.get('status', 'unknown')})."
                    )
                else:
                    print(
                        "[WARN] Detection was below confidence gates "
                        f"(icp_ok={bool(trial_res.get('icp_ok', False))}, "
                        f"coverage={float(trial_res.get('overlap_coverage', 0.0)):.3f}, "
                        f"fitness={float(trial_res.get('icp_fitness', 0.0)):.3f})."
                    )
                print(f"[WARN] Cause: {fail_reason}")
                print("[WARN] ----------------------------------------------------------------")

    except KeyboardInterrupt:
        print("\n[INFO] Trial loop interrupted by user.")
    finally:
        pipe.stop()
        try:
            cv.destroyAllWindows()
        except Exception:
            pass

    if not trial_rows:
        print("[WARN] No trials recorded.")
        return

    trial_fields = [
        "session_id",
        "trial_index",
        "detected_bracket",
        "detected_orientation",
        "status",
        "algo_confident",
        "evidence_image",
    ]
    summary_fields = [
        "detected_bracket",
        "detected_orientation",
        "trials_total",
        "detections_ok",
        "algo_confident_count",
        "algo_confident_rate_pct",
        "manual_pass_count",
        "manual_fail_count",
    ]

    trials_csv = session_dir / "trials.csv"
    summary_csv = session_dir / "summary.csv"

    write_csv(trials_csv, trial_rows, trial_fields)
    write_csv(summary_csv, build_summary(trial_rows), summary_fields)

    print("\n[DONE] Reliability session complete.")
    print(f"[DONE] Trials CSV: {trials_csv}")
    print(f"[DONE] Summary CSV: {summary_csv}")


if __name__ == "__main__":
    main()
