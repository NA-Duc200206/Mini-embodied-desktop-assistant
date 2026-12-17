"""Pure-NumPy RGB color-blob object detector for classic vision baselines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

_CHROMATIC_LABELS: tuple[str, ...] = (
    "mug_red",
    "block_blue",
    "bottle_green",
    "sticky_note_yellow",
    "cube_orange",
)
_ACHROMATIC_LABELS: tuple[str, ...] = (
    "pen_black",
    "can_silver",
    "eraser_white",
)


@dataclass(frozen=True)
class Detection:
    """Normalized image-plane detection (`cx_norm`, `cy_norm` in `[-1.0, 1.0]`)."""

    label: str
    cx_norm: float
    cy_norm: float
    area_ratio: float
    bbox_norm: tuple[float, float, float, float]
    confidence: float


class ObjectDetector(Protocol):
    """Protocol implemented by vision-only object detectors."""

    def detect(
        self,
        image_rgb: np.ndarray,
        target_label: str | None = None,
    ) -> Detection | None:
        """Detect `target_label` (or the strongest known object) in an RGB frame."""
        ...


def _largest_component_bounds(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """Find the coarse bounding box `(y0, y1, x0, x1)` of the largest connected component."""
    h, w = mask.shape
    stride = 4 if h >= 32 and w >= 32 else 1
    coarse = mask[::stride, ::stride]
    if not np.any(coarse):
        return None

    ch, cw = coarse.shape
    visited = np.zeros_like(coarse, dtype=bool)
    best_count = 0
    best_box: tuple[int, int, int, int] | None = None

    ys, xs = np.where(coarse)
    for sy_raw, sx_raw in zip(ys.tolist(), xs.tolist(), strict=True):
        if visited[sy_raw, sx_raw]:
            continue
        stack = [(sy_raw, sx_raw)]
        visited[sy_raw, sx_raw] = True
        count = 0
        y_min = y_max = sy_raw
        x_min = x_max = sx_raw

        while stack:
            cy, cx = stack.pop()
            count += 1
            if cy < y_min:
                y_min = cy
            if cy > y_max:
                y_max = cy
            if cx < x_min:
                x_min = cx
            if cx > x_max:
                x_max = cx

            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < ch and 0 <= nx < cw and coarse[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    stack.append((ny, nx))

        if count > best_count:
            best_count = count
            best_box = (
                max(0, y_min * stride - stride),
                min(h, (y_max + 1) * stride + stride),
                max(0, x_min * stride - stride),
                min(w, (x_max + 1) * stride + stride),
            )
    return best_box


class ColorBlobDetector:
    """Pure-NumPy color-segmentation detector covering all seen and unseen catalog objects."""

    def __init__(self, min_area_ratio: float = 0.0015) -> None:
        if min_area_ratio <= 0.0 or min_area_ratio >= 1.0:
            raise ValueError(f"min_area_ratio must lie in (0, 1), got {min_area_ratio}")
        self._min_area_ratio = float(min_area_ratio)

    def _compute_label_mask(
        self,
        label: str,
        r: np.ndarray,
        g: np.ndarray,
        b: np.ndarray,
        max_c: np.ndarray,
        sat: np.ndarray,
        mean_c: np.ndarray,
        below_horizon: np.ndarray,
    ) -> np.ndarray | None:
        if label == "mug_red":
            return (
                (r > 42.0)
                & (r - g > 22.0)
                & (r - b > 22.0)
                & (r > 1.45 * g)
                & (r > 1.45 * b)
                & (g - b < 20.0)
            )
        if label == "block_blue":
            return (b > 65.0) & (b - r > 30.0) & (b - g > 18.0) & (b > 1.35 * g)
        if label == "bottle_green":
            return (
                (g > 35.0)
                & (g - r > 15.0)
                & (g - b > 12.0)
                & (g > 1.30 * r)
                & (g > 1.25 * b)
            )
        if label == "sticky_note_yellow":
            return (
                (r > 100.0)
                & (g > 90.0)
                & (r - b > 60.0)
                & (g - b > 50.0)
                & (np.abs(r - g) < 42.0)
                & (g > 1.8 * b)
            )
        if label == "cube_orange":
            return (
                (r > 80.0)
                & (g > 38.0)
                & (r - g > 28.0)
                & (g - b > 22.0)
                & (r > 1.40 * g)
                & (g > 1.50 * b)
            )
        if label == "pen_black":
            return below_horizon & (max_c >= 8.0) & (max_c <= 64.0) & (sat <= 18.0)
        if label == "can_silver":
            return (mean_c >= 52.0) & (mean_c <= 112.0) & (max_c <= 122.0) & (sat <= 18.0)
        if label == "eraser_white":
            h = mean_c.shape[0]
            lower = below_horizon[h // 2 :, :]
            if np.any(lower):
                lower_mean = mean_c[h // 2 :, :][lower]
                lower_sat = sat[h // 2 :, :][lower]
                desk_med = float(np.median(lower_mean))
                desk_sat_med = float(np.median(lower_sat))
                if desk_sat_med <= 16.0 and desk_med >= 195.0:
                    return (
                        below_horizon
                        & (sat <= 14.0)
                        & (mean_c >= 110.0)
                        & (np.abs(mean_c - desk_med) > 12.0)
                    )
            return below_horizon & (sat <= 14.0) & (mean_c >= 170.0)
        return None

    def _extract_detection(self, label: str, mask: np.ndarray) -> Detection | None:
        h, w = mask.shape
        if int(np.count_nonzero(mask)) < max(1, int(self._min_area_ratio * h * w)):
            return None

        bounds = _largest_component_bounds(mask)
        if bounds is None:
            return None

        y0, y1, x0, x1 = bounds
        roi_mask = mask[y0:y1, x0:x1]
        ry, rx = np.where(roi_mask)
        count = len(ry)
        area_ratio = float(count / float(h * w))
        if count == 0 or area_ratio < self._min_area_ratio:
            return None

        xs = rx + x0
        ys = ry + y0
        mean_x = float(np.mean(xs))
        mean_y = float(np.mean(ys))
        half_w = max(0.5, 0.5 * (w - 1))
        half_h = max(0.5, 0.5 * (h - 1))
        cx_norm = float(np.clip(mean_x / half_w - 1.0, -1.0, 1.0))
        cy_norm = float(np.clip(mean_y / half_h - 1.0, -1.0, 1.0))

        x_min, x_max = int(np.min(xs)), int(np.max(xs))
        y_min, y_max = int(np.min(ys)), int(np.max(ys))
        bbox_norm = (
            float(x_min / w),
            float(y_min / h),
            float((x_max + 1) / w),
            float((y_max + 1) / h),
        )
        confidence = float(np.clip(area_ratio / 0.05, 0.1, 1.0))
        return Detection(
            label=label,
            cx_norm=cx_norm,
            cy_norm=cy_norm,
            area_ratio=area_ratio,
            bbox_norm=bbox_norm,
            confidence=confidence,
        )

    def detect(
        self,
        image_rgb: np.ndarray,
        target_label: str | None = None,
    ) -> Detection | None:
        """Segment RGB image and return the largest connected blob for `target_label`."""
        arr = np.asarray(image_rgb)
        if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] < 2 or arr.shape[1] < 2:
            return None

        rgb = arr.astype(np.float32, copy=False)
        r = rgb[:, :, 0]
        g = rgb[:, :, 1]
        b = rgb[:, :, 2]
        max_c = np.maximum(np.maximum(r, g), b)
        min_c = np.minimum(np.minimum(r, g), b)
        sat = max_c - min_c
        mean_c = (r + g + b) / 3.0
        # Exclude top black sky pixels above the first non-dark scene row.
        below_horizon = np.cumsum(max_c > 25.0, axis=0) > 0

        if target_label is not None:
            mask = self._compute_label_mask(
                target_label, r, g, b, max_c, sat, mean_c, below_horizon
            )
            if mask is None:
                return None
            return self._extract_detection(target_label, mask)

        best: Detection | None = None
        for label in (*_CHROMATIC_LABELS, *_ACHROMATIC_LABELS):
            mask = self._compute_label_mask(label, r, g, b, max_c, sat, mean_c, below_horizon)
            if mask is None:
                continue
            det = self._extract_detection(label, mask)
            if det is not None and (best is None or det.area_ratio > best.area_ratio):
                best = det
        return best
