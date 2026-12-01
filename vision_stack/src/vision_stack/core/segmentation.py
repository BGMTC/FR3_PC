"""Segmentation backends for isolating a bracket in an RGB frame.

Backends implement the :class:`Segmenter` protocol and return a
:class:`BinaryMask`. Downstream template matching and pose estimation
consume masks and are agnostic to which backend produced them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Protocol, Tuple

import cv2 as cv
import numpy as np


@dataclass(frozen=True)
class HsvThresholds:
    """HSV lower/upper bounds as used by ``cv.inRange``.

    Values are ``(H, S, V)`` triplets. OpenCV uses ``H`` in ``[0, 179]``
    and ``S``, ``V`` in ``[0, 255]``.
    """

    low: Tuple[int, int, int]
    high: Tuple[int, int, int]

    def as_arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        return (
            np.array(self.low, dtype=np.uint8),
            np.array(self.high, dtype=np.uint8),
        )


@dataclass(frozen=True)
class BinaryMask:
    """A binary segmentation mask with provenance.

    ``data`` is a ``uint8`` array where non-zero pixels belong to the
    target. ``source`` names the backend that produced the mask;
    ``bracket_class`` is the (optional) class label the segmenter thought
    it was masking.
    """

    data: np.ndarray
    source: str
    bracket_class: Optional[str] = None
    meta: dict = field(default_factory=dict)

    @property
    def area_px(self) -> int:
        return int(np.count_nonzero(self.data))

    @property
    def is_empty(self) -> bool:
        return self.area_px == 0

    @property
    def shape_hw(self) -> Tuple[int, int]:
        return self.data.shape[:2]


class Segmenter(Protocol):
    """A pluggable bracket segmenter.

    Implementations must be safe to call repeatedly and must not mutate
    the input image. ``bracket_class`` is a hint (e.g. ``"2bracket_curved"``);
    backends that do not need it are free to ignore it.
    """

    def segment(
        self,
        image_bgr: np.ndarray,
        bracket_class: Optional[str] = None,
    ) -> BinaryMask: ...


# ---------------------------------------------------------------------------
# HSV backend (baseline / regression reference)
# ---------------------------------------------------------------------------


def load_hsv_thresholds(json_path: Path) -> HsvThresholds:
    """Load HSV bounds from a legacy ``color_thresholds.json`` file.

    Compatible with files under ``templates/<bracket>/color_thresholds.json``.
    Expects ``hsv_low`` and ``hsv_high`` as 3-element ``(H, S, V)`` lists.
    """
    data = json.loads(Path(json_path).read_text())
    low = tuple(int(x) for x in data["hsv_low"])
    high = tuple(int(x) for x in data["hsv_high"])
    if len(low) != 3 or len(high) != 3:
        raise ValueError(
            f"Expected 3-element hsv_low/hsv_high in {json_path}, "
            f"got low={low} high={high}"
        )
    return HsvThresholds(low=low, high=high)


def load_yoloe_prompt(json_path: Path, default: str = "plastic part") -> str:
    """Load an optional YOLOE text prompt from a bracket config file.

    Reads the ``yoloe_prompt`` key from a ``color_thresholds.json`` file if
    present, so each bracket can carry a colour/material-aware prompt (e.g.
    ``"blue plastic part"``). Falls back to ``default`` when the key or the
    file is absent.
    """
    try:
        data = json.loads(Path(json_path).read_text())
    except (OSError, ValueError):
        return default
    prompt = data.get("yoloe_prompt")
    if isinstance(prompt, str) and prompt.strip():
        return prompt.strip()
    return default



@dataclass
class HsvSegmenter:
    """Colour-thresholded segmenter — port of the legacy ``segment_hsv``.

    Retained as a regression baseline. Not recommended for production
    because it depends on tuned HSV bounds, locked camera exposure, and
    a background that does not share the bracket's colour.
    """

    thresholds: HsvThresholds
    open_size: int = 3
    close_size: int = 5
    min_area_px: int = 1500

    def segment(
        self,
        image_bgr: np.ndarray,
        bracket_class: Optional[str] = None,
    ) -> BinaryMask:
        if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError(
                f"Expected BGR image (H, W, 3), got shape {image_bgr.shape}"
            )

        low, high = self.thresholds.as_arrays()
        hsv = cv.cvtColor(image_bgr, cv.COLOR_BGR2HSV)
        mask = cv.inRange(hsv, low, high)

        if self.open_size > 0:
            kernel = cv.getStructuringElement(
                cv.MORPH_ELLIPSE, (self.open_size, self.open_size)
            )
            mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel, iterations=1)
        if self.close_size > 0:
            kernel = cv.getStructuringElement(
                cv.MORPH_ELLIPSE, (self.close_size, self.close_size)
            )
            mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv.findContours(
            mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return BinaryMask(
                data=np.zeros_like(mask),
                source="hsv",
                bracket_class=bracket_class,
                meta={"reason": "no_contours"},
            )

        largest = max(contours, key=cv.contourArea)
        area = int(cv.contourArea(largest))
        if area < self.min_area_px:
            return BinaryMask(
                data=np.zeros_like(mask),
                source="hsv",
                bracket_class=bracket_class,
                meta={"reason": "below_min_area", "area_px": area},
            )

        out = np.zeros_like(mask)
        cv.drawContours(out, [largest], -1, 255, cv.FILLED)
        return BinaryMask(
            data=out,
            source="hsv",
            bracket_class=bracket_class,
            meta={"contour_area_px": area},
        )


# ---------------------------------------------------------------------------
# YOLOE backend (learned, text-prompted, single model)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class YoloeConfig:
    """Configuration for :class:`YoloeSegmenter`.

    ``model`` is an Ultralytics YOLOE segmentation checkpoint; weights are
    downloaded from GitHub releases on first use (``yoloe-11s-seg.pt`` is
    the small variant, ~28 MB). ``device`` may be ``"cuda"``, ``"cpu"``,
    ``0`` (first GPU), or ``None`` (auto-detect). ``conf`` is the minimum
    detection confidence. ``weights_dir``, if set, is the directory the
    model checkpoint and the MobileCLIP text encoder are loaded from (and
    downloaded into on first use), so weights are reused instead of being
    re-fetched into whatever the current working directory happens to be.
    ``close_size`` is the kernel size of a morphological close applied
    before connected-component analysis, so nearby fragments of the same
    object join into one blob (0 disables it).
    """

    model: str = "yoloe-11s-seg.pt"
    device: Optional[str] = None
    conf: float = 0.15
    weights_dir: Optional[str] = None
    aggregate: str = "largest_component"
    close_size: int = 7


class YoloeSegmenter:
    """Learned segmenter: YOLOE open-vocabulary text-prompted segmentation.

    A single model does text -> instance mask in one forward pass (no
    separate detector + refiner chain). Zero-shot: no training data, just
    a text prompt. Detected instances matching the prompt are combined
    according to ``config.aggregate``:

    - ``"largest_component"`` (default) unions all instances, then keeps the
      single largest connected blob — i.e. the biggest continuous object,
      ignoring other matching objects elsewhere in the scene.
    - ``"union"`` merges every detected instance (all matching objects).
    - ``"largest"`` keeps the biggest single YOLOE instance.
    - ``"best"`` keeps the highest-confidence instance.

    The result is returned as one binary mask. The model is lazy-loaded on
    the first ``segment`` call and cached in the instance.

    Requires ``ultralytics`` (and ``torch``) to be installed (see
    ``requirements-ml.txt``). If missing, ``segment`` raises a
    ``RuntimeError`` with install instructions instead of failing at
    import time.
    """

    def __init__(
        self,
        prompt: str = "bracket",
        config: Optional[YoloeConfig] = None,
    ) -> None:
        self._prompt = prompt.strip()
        self._config = config or YoloeConfig()
        self._device: Optional[str] = None
        self._model = None

    @property
    def prompt(self) -> str:
        return self._prompt

    @property
    def device(self) -> Optional[str]:
        return self._device

    def _lazy_init(self) -> None:
        if self._model is not None:
            return
        try:
            import torch  # type: ignore[import-not-found]
            from ultralytics import YOLO  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "YoloeSegmenter requires 'ultralytics' and 'torch'. Install with:\n"
                "  pip install torch --index-url https://download.pytorch.org/whl/cu124\n"
                "  pip install -r requirements-ml.txt\n"
                "See docs/docker.md for the full setup."
            ) from exc

        if self._config.device is None:
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self._device = self._config.device

        # YOLOE resolves both the checkpoint and the MobileCLIP text encoder
        # relative to the current working directory. If a weights dir is
        # configured, load (and download) from there so weights persist and
        # are reused regardless of where the CLI is launched.
        import contextlib
        import os

        @contextlib.contextmanager
        def _in_weights_dir():
            if not self._config.weights_dir:
                yield
                return
            weights_dir = Path(self._config.weights_dir)
            weights_dir.mkdir(parents=True, exist_ok=True)
            prev = os.getcwd()
            os.chdir(weights_dir)
            try:
                yield
            finally:
                os.chdir(prev)

        with _in_weights_dir():
            model = YOLO(self._config.model)
            # Set the open-vocabulary text prompt. Newer ultralytics releases
            # require the text-prompt embeddings via ``get_text_pe``; older ones
            # accept the class names alone.
            names = [self._prompt]
            try:
                model.set_classes(names, model.get_text_pe(names))
            except (AttributeError, TypeError):
                model.set_classes(names)
        self._model = model

    def segment(
        self,
        image_bgr: np.ndarray,
        bracket_class: Optional[str] = None,
    ) -> BinaryMask:
        if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError(
                f"Expected BGR image (H, W, 3), got shape {image_bgr.shape}"
            )

        self._lazy_init()
        assert self._model is not None

        h, w = image_bgr.shape[:2]
        empty_mask = np.zeros((h, w), dtype=np.uint8)

        # Ultralytics accepts BGR numpy arrays directly. ``retina_masks``
        # yields full-resolution masks aligned to the input image.
        results = self._model.predict(
            image_bgr,
            conf=self._config.conf,
            device=self._device,
            retina_masks=True,
            verbose=False,
        )
        result = results[0]

        if result.masks is None or len(result.masks) == 0:
            return BinaryMask(
                data=empty_mask,
                source="yoloe",
                bracket_class=bracket_class,
                meta={
                    "reason": "no_masks",
                    "prompt": self._prompt,
                    "device": self._device,
                },
            )

        confs = result.boxes.conf.cpu().numpy()
        masks = result.masks.data.cpu().numpy().astype(bool)  # (N, H, W)

        # Combine instances. YOLOE sometimes splits a single object into
        # several pieces; unioning recovers the whole object, whereas
        # picking one instance can return just a fragment.
        if self._config.aggregate == "best":
            idx = int(np.argmax(confs))
            combined = masks[idx]
        elif self._config.aggregate == "largest":
            areas = masks.reshape(len(masks), -1).sum(axis=1)
            idx = int(np.argmax(areas))
            combined = masks[idx]
        else:  # "union" or "largest_component"
            combined = np.any(masks, axis=0)

        if combined.shape != (h, w):
            combined = cv.resize(
                combined.astype(np.uint8),
                (w, h),
                interpolation=cv.INTER_NEAREST,
            ).astype(bool)

        # Keep only the single largest connected blob (the biggest
        # continuous object), discarding other matching objects elsewhere
        # in the scene. A morphological close first joins nearby fragments
        # of the same object so they count as one component.
        if self._config.aggregate == "largest_component":
            work = (combined.astype(np.uint8)) * 255
            if self._config.close_size > 0:
                kernel = cv.getStructuringElement(
                    cv.MORPH_ELLIPSE,
                    (self._config.close_size, self._config.close_size),
                )
                work = cv.morphologyEx(work, cv.MORPH_CLOSE, kernel, iterations=1)
            num, labels, stats, _ = cv.connectedComponentsWithStats(work, connectivity=8)
            if num > 1:
                # Label 0 is the background; pick the largest of the rest.
                largest_label = 1 + int(
                    np.argmax(stats[1:, cv.CC_STAT_AREA])
                )
                # Intersect the chosen component with the original mask so
                # the close operation doesn't inflate the reported region.
                combined = (labels == largest_label) & combined

        mask_u8 = (combined.astype(np.uint8)) * 255

        # Bounding box of the combined mask (for overlay/debug).
        ys, xs = np.where(combined)
        if xs.size:
            box = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
        else:
            box = None

        return BinaryMask(
            data=mask_u8,
            source="yoloe",
            bracket_class=bracket_class,
            meta={
                "prompt": self._prompt,
                "aggregate": self._config.aggregate,
                "box_xyxy": box,
                "max_score": float(np.max(confs)),
                "num_instances": int(len(masks)),
                "device": self._device,
            },
        )
