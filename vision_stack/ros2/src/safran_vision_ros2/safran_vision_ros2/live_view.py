"""A single PNG, overwritten in place, showing what the vision server is doing right now.

Layout mirrors the save_debug grid: live camera / captured frame, HSV mask,
HSV overlay, final CAD reprojection, plus a status bar. Open the file in a
VS Code tab; the image preview reloads whenever it changes on disk.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import List, Optional, Tuple

import cv2 as cv
import numpy as np

PANEL_W, PANEL_H = 640, 360
STATUS_H = 48
STAGES = ("Captured frame", "HSV mask", "HSV overlay", "Final CAD reprojection")

_GREY = (90, 90, 90)
_YELLOW = (0, 220, 255)
_GREEN = (0, 200, 0)
_RED = (0, 0, 220)
_LIVE_STATUS = ("LIVE  -  waiting for detection request", _GREY)


class LiveView:
    def __init__(self, path: Path, live_period_s: float = 0.25, fail_hold_s: float = 3.0) -> None:
        self._path = Path(path)
        self._tmp = self._path.with_name(f".{self._path.stem}.tmp{self._path.suffix}")
        self._live_period_s = live_period_s
        self._fail_hold_s = fail_hold_s
        self._lock = threading.Lock()
        self._panels: List[Optional[np.ndarray]] = [None] * len(STAGES)
        self._live = True
        self._resume_live_at = 0.0
        self._last_live_write = 0.0
        self._status = _LIVE_STATUS

    def on_camera_frame(self, color_bgr: np.ndarray) -> None:
        now = time.monotonic()
        with self._lock:
            if not self._live or now < self._resume_live_at:
                return
            if now - self._last_live_write < self._live_period_s:
                return
            self._last_live_write = now
            if self._resume_live_at:
                self._resume_live_at = 0.0
                self._panels = [None] * len(STAGES)
                self._status = _LIVE_STATUS
            self._panels[0] = color_bgr
            self._write_locked(first_title="Live camera")

    def begin_detection(self, bracket: str) -> None:
        with self._lock:
            self._live = False
            self._panels = [None] * len(STAGES)
            self._status = (f"DETECTING  {bracket or 'any bracket'} ...", _YELLOW)
            self._write_locked()

    def on_stage(self, name: str, image_bgr: np.ndarray) -> None:
        if name not in STAGES:
            return
        if image_bgr.ndim == 2:
            image_bgr = cv.cvtColor(image_bgr, cv.COLOR_GRAY2BGR)
        with self._lock:
            self._panels[STAGES.index(name)] = image_bgr
            self._write_locked()

    def finish(self, success: bool, text: str) -> None:
        with self._lock:
            if success:
                # Stay frozen on the reprojection while the robot picks.
                self._status = (f"DETECTED  {text}  -  robot picking", _GREEN)
            else:
                self._status = (f"FAILED  {text}  -  retrying", _RED)
                self._live = True
                self._resume_live_at = time.monotonic() + self._fail_hold_s
            self._write_locked()

    def _write_locked(self, first_title: str = STAGES[0]) -> None:
        titles = (first_title,) + STAGES[1:]
        tiles = [_tile(img, title) for img, title in zip(self._panels, titles)]
        grid = cv.vconcat([cv.hconcat(tiles[:2]), cv.hconcat(tiles[2:])])
        canvas = cv.vconcat([grid, _status_bar(grid.shape[1], *self._status)])
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            cv.imwrite(str(self._tmp), canvas)
            os.replace(self._tmp, self._path)
        except Exception:
            pass  # the live view must never break detection


def _tile(image_bgr: Optional[np.ndarray], title: str) -> np.ndarray:
    if image_bgr is None:
        tile = np.full((PANEL_H, PANEL_W, 3), 30, np.uint8)
        cv.putText(tile, "waiting...", (PANEL_W // 2 - 70, PANEL_H // 2),
                   cv.FONT_HERSHEY_SIMPLEX, 0.9, _GREY, 2, cv.LINE_AA)
    else:
        tile = _letterbox(image_bgr, (PANEL_W, PANEL_H))
    cv.rectangle(tile, (0, 0), (PANEL_W, 34), (0, 0, 0), -1)
    cv.putText(tile, title, (12, 24), cv.FONT_HERSHEY_SIMPLEX, 0.65,
               (255, 255, 255), 2, cv.LINE_AA)
    cv.rectangle(tile, (0, 0), (PANEL_W - 1, PANEL_H - 1), (60, 60, 60), 1)
    return tile


def _letterbox(image_bgr: np.ndarray, size_wh: Tuple[int, int]) -> np.ndarray:
    w, h = size_wh
    scale = min(w / image_bgr.shape[1], h / image_bgr.shape[0])
    nw, nh = int(image_bgr.shape[1] * scale), int(image_bgr.shape[0] * scale)
    out = np.zeros((h, w, 3), np.uint8)
    x0, y0 = (w - nw) // 2, (h - nh) // 2
    out[y0:y0 + nh, x0:x0 + nw] = cv.resize(image_bgr, (nw, nh), interpolation=cv.INTER_AREA)
    return out


def _status_bar(width: int, text: str, color: Tuple[int, int, int]) -> np.ndarray:
    bar = np.full((STATUS_H, width, 3), color, np.uint8)
    cv.putText(bar, text, (16, 32), cv.FONT_HERSHEY_SIMPLEX, 0.85,
               (255, 255, 255), 2, cv.LINE_AA)
    return bar
