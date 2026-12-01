import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2 as cv
import numpy as np

TEST_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS_ROOT = TEST_DIR
REVIEW_FILE_NAME = "trials_review.csv"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Review reliability trials and write manual labels to a separate review CSV."
        )
    )
    p.add_argument(
        "--results-root",
        default=str(DEFAULT_RESULTS_ROOT),
        help="Root folder containing session_* directories.",
    )
    p.add_argument(
        "--session",
        default="",
        help=(
            "Optional session directory name or absolute path. "
            "If omitted, a selector prompt is shown."
        ),
    )
    p.add_argument(
        "--start-index",
        type=int,
        default=1,
        help="1-based trial index to start from.",
    )
    return p.parse_args()


def find_sessions(results_root: Path) -> List[Path]:
    if not results_root.exists():
        return []

    # Search recursively to support layouts like test/<group>/session_YYYY...
    sessions: List[Path] = []
    for p in results_root.rglob("session_*"):
        if not p.is_dir():
            continue
        # Keep only actual session folders that contain trials.csv.
        if (p / "trials.csv").exists():
            sessions.append(p)

    sessions.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return sessions


def choose_session(sessions: List[Path]) -> Path:
    if not sessions:
        raise RuntimeError("No session_* folders found.")

    print("\nAvailable sessions:")
    for i, s in enumerate(sessions, start=1):
        print(f"  {i:>2}. {s.name}")

    while True:
        raw = input("Select session number (or 'q' to quit): ").strip().lower()
        if raw in {"q", "quit", "x", "exit"}:
            raise KeyboardInterrupt
        try:
            idx = int(raw)
        except ValueError:
            print("Please enter a valid number.")
            continue
        if 1 <= idx <= len(sessions):
            return sessions[idx - 1]
        print("Selection out of range.")


def resolve_session(args: argparse.Namespace) -> Path:
    results_root = Path(args.results_root).resolve()

    if args.session.strip():
        raw = Path(args.session.strip())
        if raw.is_absolute():
            session_dir = raw
        else:
            session_dir = results_root / raw
        if not session_dir.exists() or not session_dir.is_dir():
            raise FileNotFoundError(f"Session folder not found: {session_dir}")
        return session_dir

    sessions = find_sessions(results_root)
    if not sessions and results_root != TEST_DIR:
        # Friendly fallback when caller points to a narrow folder.
        sessions = find_sessions(TEST_DIR)
    return choose_session(sessions)


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing CSV: {path}")
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader)


def to_int(s: Any, default: int = 0) -> int:
    try:
        return int(s)
    except Exception:
        return default


def load_trial_json(session_dir: Path, trial_index: int) -> Dict[str, Any]:
    p = session_dir / "jsons" / f"trial_{trial_index:04d}.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def load_review_labels(review_path: Path) -> Dict[int, Dict[str, str]]:
    if not review_path.exists():
        return {}
    rows = read_csv_rows(review_path)
    out: Dict[int, Dict[str, str]] = {}
    for r in rows:
        idx = to_int(r.get("trial_index", "0"), default=0)
        if idx <= 0:
            continue
        out[idx] = {
            "manual_label": str(r.get("manual_label", "")).strip().lower(),
            "reviewed_at": str(r.get("reviewed_at", "")).strip(),
            "review_notes": str(r.get("review_notes", "")).strip(),
        }
    return out


def write_review_file(
    review_path: Path,
    session_id: str,
    session_name: str,
    trial_rows: List[Dict[str, str]],
    labels: Dict[int, Dict[str, str]],
) -> None:
    fieldnames = [
        "session_id",
        "session_name",
        "trial_index",
        "detected_bracket",
        "detected_orientation",
        "status",
        "algo_confident",
        "evidence_image",
        "manual_label",
        "reviewed_at",
        "review_notes",
    ]
    review_path.parent.mkdir(parents=True, exist_ok=True)

    with review_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for tr in trial_rows:
            idx = to_int(tr.get("trial_index", "0"), default=0)
            lb = labels.get(idx, {})
            w.writerow(
                {
                    "session_id": session_id,
                    "session_name": session_name,
                    "trial_index": idx,
                    "detected_bracket": tr.get("detected_bracket", ""),
                    "detected_orientation": tr.get("detected_orientation", ""),
                    "status": tr.get("status", ""),
                    "algo_confident": tr.get("algo_confident", ""),
                    "evidence_image": tr.get("evidence_image", ""),
                    "manual_label": lb.get("manual_label", ""),
                    "reviewed_at": lb.get("reviewed_at", ""),
                    "review_notes": lb.get("review_notes", ""),
                }
            )


def is_truthy(val: Any) -> bool:
    return str(val).strip().lower() in {"true", "1", "yes", "y"}


def all_trials_labeled(trial_rows: List[Dict[str, str]], labels: Dict[int, Dict[str, str]]) -> bool:
    for tr in trial_rows:
        idx = to_int(tr.get("trial_index", "0"), default=0)
        if idx <= 0:
            return False
        lb = str(labels.get(idx, {}).get("manual_label", "")).strip().lower()
        if lb not in {"pass", "fail", "marginal"}:
            return False
    return True


def build_summary_rows(
    trial_rows: List[Dict[str, str]],
    labels: Dict[int, Dict[str, str]],
) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[str, str], List[Dict[str, str]]] = defaultdict(list)
    for tr in trial_rows:
        b = str(tr.get("detected_bracket", ""))
        o = str(tr.get("detected_orientation", ""))
        grouped[(b, o)].append(tr)

    out: List[Dict[str, Any]] = []
    for (b, o), rows in sorted(grouped.items(), key=lambda x: (x[0][0], x[0][1])):
        total = len(rows)
        detections_ok = sum(1 for r in rows if str(r.get("status", "")).strip().lower() == "ok")
        algo_confident = sum(1 for r in rows if is_truthy(r.get("algo_confident", "")))
        manual_pass = 0
        manual_fail = 0
        manual_marginal = 0

        for r in rows:
            idx = to_int(r.get("trial_index", "0"), default=0)
            lb = str(labels.get(idx, {}).get("manual_label", "")).strip().lower()
            if lb == "pass":
                manual_pass += 1
            elif lb == "fail":
                manual_fail += 1
            elif lb == "marginal":
                manual_marginal += 1

        out.append(
            {
                "detected_bracket": b,
                "detected_orientation": o,
                "trials_total": total,
                "detections_ok": detections_ok,
                "algo_confident_count": algo_confident,
                "algo_confident_rate_pct": f"{(100.0 * algo_confident / max(1, total)):.2f}",
                "manual_pass_count": manual_pass,
                "manual_fail_count": manual_fail,
                "manual_marginal_count": manual_marginal,
            }
        )
    return out


def write_summary_csv(summary_path: Path, rows: List[Dict[str, Any]]) -> None:
    fieldnames = [
        "detected_bracket",
        "detected_orientation",
        "trials_total",
        "detections_ok",
        "algo_confident_count",
        "algo_confident_rate_pct",
        "manual_pass_count",
        "manual_fail_count",
        "manual_marginal_count",
    ]
    with summary_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fieldnames})


def save_review_and_maybe_update_summary(
    session_dir: Path,
    review_path: Path,
    summary_path: Path,
    session_id: str,
    session_name: str,
    trial_rows: List[Dict[str, str]],
    labels: Dict[int, Dict[str, str]],
) -> None:
    write_review_file(review_path, session_id, session_name, trial_rows, labels)
    if all_trials_labeled(trial_rows, labels):
        summary_rows = build_summary_rows(trial_rows, labels)
        write_summary_csv(summary_path, summary_rows)
        print(f"[REVIEW] All trials labeled. Updated summary: {summary_path}")
    else:
        print("[REVIEW] Summary not updated yet: some trials are still unlabeled.")


def fit_image(img: np.ndarray, max_w: int, max_h: int) -> np.ndarray:
    h, w = img.shape[:2]
    if h <= 0 or w <= 0:
        return np.zeros((max_h, max_w, 3), dtype=np.uint8)

    scale = min(max_w / float(w), max_h / float(h))
    scale = max(scale, 1e-6)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv.resize(img, (new_w, new_h), interpolation=cv.INTER_AREA)

    canvas = np.full((max_h, max_w, 3), 18, dtype=np.uint8)
    y0 = (max_h - new_h) // 2
    x0 = (max_w - new_w) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def collect_info_lines(
    trial_row: Dict[str, str],
    trial_json: Dict[str, Any],
    current_label: str,
    idx: int,
    total: int,
) -> List[str]:
    det_b = str(trial_row.get("detected_bracket", ""))
    det_o = str(trial_row.get("detected_orientation", ""))
    status = str(trial_row.get("status", ""))
    algo_conf = str(trial_row.get("algo_confident", ""))

    lines = [
        f"Trial {idx}/{total}",
        f"Detected: {det_b}:{det_o}",
        f"Status: {status} | algo_confident={algo_conf}",
        f"Manual label: {current_label if current_label else '<unset>'}",
        "",
    ]

    tx = trial_json.get("cam_to_bracket_tx_m", "")
    ty = trial_json.get("cam_to_bracket_ty_m", "")
    tz = trial_json.get("cam_to_bracket_tz_m", "")
    roll = trial_json.get("cam_to_bracket_roll_deg", "")
    pitch = trial_json.get("cam_to_bracket_pitch_deg", "")
    yaw = trial_json.get("cam_to_bracket_yaw_deg", "")
    if any(str(v).strip() for v in [tx, ty, tz, roll, pitch, yaw]):
        lines.extend(
            [
                "Pose:",
                f"  t(m): {tx}, {ty}, {tz}",
                f"  rpy(deg): {roll}, {pitch}, {yaw}",
                "",
            ]
        )

    lines.extend(
        [
            "Quality:",
            f"  best_score={trial_json.get('best_score', '')}",
            f"  inlier={trial_json.get('inlier', '')}",
            f"  theta_deg={trial_json.get('theta_deg', '')}",
            f"  icp_fitness={trial_json.get('icp_fitness', '')}",
            f"  icp_ok={trial_json.get('icp_ok', '')}",
            f"  accepted_stages={trial_json.get('icp_accepted_stages', '')}",
            f"  overlap_ok={trial_json.get('overlap_ok', '')}",
            f"  overlap_coverage={trial_json.get('overlap_coverage', '')}",
            f"  overlap_iou={trial_json.get('overlap_iou', '')}",
            f"  full_capture_attempts={trial_json.get('full_capture_attempts', '')}",
            "",
            "Reason:",
            f"  {trial_json.get('reason', '')}",
            "",
            "Controls:",
            "  P = pass, F = fail, M = marginal, U = unset",
            "  N/Right = next, B/Left = previous",
            "  J = jump to trial number",
            "  Q or Esc = save and quit",
        ]
    )

    return lines


def render_review_frame(
    image_bgr: np.ndarray,
    info_lines: List[str],
    out_size: Tuple[int, int] = (1600, 920),
) -> np.ndarray:
    out_w, out_h = out_size
    panel_w = 560
    image_w = out_w - panel_w

    image_area = fit_image(image_bgr, image_w, out_h)
    panel = np.full((out_h, panel_w, 3), 28, dtype=np.uint8)

    y = 34
    for line in info_lines:
        if line == "":
            y += 12
            continue

        color = (235, 235, 235)
        if line.startswith("Trial"):
            color = (120, 220, 255)
        elif line.startswith("Manual label"):
            if "marginal" in line:
                color = (80, 200, 255)
            elif "fail" in line:
                color = (80, 80, 255)
            else:
                color = (130, 255, 130)
        elif line.startswith("Reason:"):
            color = (255, 200, 120)
        elif line.startswith("Controls:"):
            color = (200, 200, 255)

        cv.putText(
            panel,
            line,
            (18, y),
            cv.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            1,
            cv.LINE_AA,
        )
        y += 24
        if y > out_h - 20:
            break

    divider = np.full((out_h, 2, 3), 80, dtype=np.uint8)
    return np.hstack([image_area, divider, panel])


def set_label(labels: Dict[int, Dict[str, str]], trial_idx: int, value: str) -> None:
    now = datetime.now().isoformat(timespec="seconds")
    item = labels.get(trial_idx, {"manual_label": "", "reviewed_at": "", "review_notes": ""})
    item["manual_label"] = value
    item["reviewed_at"] = now
    labels[trial_idx] = item


def print_progress(total: int, labels: Dict[int, Dict[str, str]]) -> None:
    pass_n = 0
    fail_n = 0
    marginal_n = 0
    unset_n = 0
    for i in range(1, total + 1):
        lb = labels.get(i, {}).get("manual_label", "")
        if lb == "pass":
            pass_n += 1
        elif lb == "fail":
            fail_n += 1
        elif lb == "marginal":
            marginal_n += 1
        else:
            unset_n += 1
    reviewed = pass_n + fail_n + marginal_n
    pct = 100.0 * reviewed / max(1, total)
    print(
        f"[REVIEW] progress: reviewed={reviewed}/{total} ({pct:.1f}%), "
        f"pass={pass_n}, fail={fail_n}, marginal={marginal_n}, unset={unset_n}"
    )


def main() -> None:
    args = parse_args()
    session_dir = resolve_session(args)
    trials_csv = session_dir / "trials.csv"

    trial_rows = read_csv_rows(trials_csv)
    if not trial_rows:
        raise RuntimeError("No trials found in trials.csv")

    # Keep stable ordering by trial index.
    trial_rows.sort(key=lambda r: to_int(r.get("trial_index", "0"), default=0))

    session_id = str(trial_rows[0].get("session_id", "")).strip() or session_dir.name
    review_path = session_dir / REVIEW_FILE_NAME
    summary_path = session_dir / "summary.csv"
    labels = load_review_labels(review_path)

    print(f"[INFO] Session: {session_dir.name}")
    print(f"[INFO] Trials: {len(trial_rows)}")
    print(f"[INFO] Review file: {review_path}")

    idx = max(1, min(int(args.start_index), len(trial_rows)))
    win = f"Trial Review - {session_dir.name}"
    cv.namedWindow(win, cv.WINDOW_NORMAL)

    try:
        while True:
            row = trial_rows[idx - 1]
            trial_index = to_int(row.get("trial_index", "0"), default=idx)
            evidence_rel = str(row.get("evidence_image", "")).replace("/", "\\")
            image_path = session_dir / evidence_rel
            image = cv.imread(str(image_path))
            if image is None:
                image = np.full((720, 1280, 3), 15, dtype=np.uint8)
                cv.putText(
                    image,
                    f"Image not found: {evidence_rel}",
                    (30, 60),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 0, 255),
                    2,
                    cv.LINE_AA,
                )

            trial_json = load_trial_json(session_dir, trial_index)
            current_label = labels.get(trial_index, {}).get("manual_label", "")
            info_lines = collect_info_lines(row, trial_json, current_label, idx, len(trial_rows))
            frame = render_review_frame(image, info_lines)
            cv.imshow(win, frame)

            key = cv.waitKey(0) & 0xFFFFFFFF
            if key in (ord("p"), ord("P")):
                set_label(labels, trial_index, "pass")
                save_review_and_maybe_update_summary(
                    session_dir=session_dir,
                    review_path=review_path,
                    summary_path=summary_path,
                    session_id=session_id,
                    session_name=session_dir.name,
                    trial_rows=trial_rows,
                    labels=labels,
                )
                print(f"[REVIEW] trial {trial_index}: PASS")
                print_progress(len(trial_rows), labels)
                idx = min(len(trial_rows), idx + 1)
                continue
            if key in (ord("f"), ord("F")):
                set_label(labels, trial_index, "fail")
                save_review_and_maybe_update_summary(
                    session_dir=session_dir,
                    review_path=review_path,
                    summary_path=summary_path,
                    session_id=session_id,
                    session_name=session_dir.name,
                    trial_rows=trial_rows,
                    labels=labels,
                )
                print(f"[REVIEW] trial {trial_index}: FAIL")
                print_progress(len(trial_rows), labels)
                idx = min(len(trial_rows), idx + 1)
                continue
            if key in (ord("m"), ord("M")):
                set_label(labels, trial_index, "marginal")
                save_review_and_maybe_update_summary(
                    session_dir=session_dir,
                    review_path=review_path,
                    summary_path=summary_path,
                    session_id=session_id,
                    session_name=session_dir.name,
                    trial_rows=trial_rows,
                    labels=labels,
                )
                print(f"[REVIEW] trial {trial_index}: MARGINAL")
                print_progress(len(trial_rows), labels)
                idx = min(len(trial_rows), idx + 1)
                continue
            if key in (ord("u"), ord("U")):
                set_label(labels, trial_index, "")
                save_review_and_maybe_update_summary(
                    session_dir=session_dir,
                    review_path=review_path,
                    summary_path=summary_path,
                    session_id=session_id,
                    session_name=session_dir.name,
                    trial_rows=trial_rows,
                    labels=labels,
                )
                print(f"[REVIEW] trial {trial_index}: UNSET")
                print_progress(len(trial_rows), labels)
                continue
            if key in (ord("n"), ord("N"), 2555904, 65363):  # N or Right arrow (Windows/Linux)
                idx = min(len(trial_rows), idx + 1)
                continue
            if key in (ord("b"), ord("B"), 2424832, 65361):  # B or Left arrow (Windows/Linux)
                idx = max(1, idx - 1)
                continue
            if key in (ord("j"), ord("J")):
                raw = input(f"Jump to trial number (1..{len(trial_rows)}): ").strip()
                try:
                    nxt = int(raw)
                except ValueError:
                    print("[WARN] Invalid trial number.")
                    continue
                idx = max(1, min(len(trial_rows), nxt))
                continue
            if key in (ord("q"), ord("Q"), 27):
                save_review_and_maybe_update_summary(
                    session_dir=session_dir,
                    review_path=review_path,
                    summary_path=summary_path,
                    session_id=session_id,
                    session_name=session_dir.name,
                    trial_rows=trial_rows,
                    labels=labels,
                )
                print("[INFO] Review saved and closed.")
                break

    finally:
        try:
            cv.destroyAllWindows()
        except Exception:
            pass


if __name__ == "__main__":
    main()
