"""Color based object localization for the deterministic MuJoCo desk scenes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Target hues follow the simulated object catalog. Hue-based thresholds are
# less sensitive to the intensity and color temperature of the scene lighting.
_OBJECT_HUE_DEG: dict[str, float] = {
    "block_blue": 222.0,
    "mug_red": 0.0,
    "sticky_note_yellow": 52.0,
    "bottle_green": 131.0,
    "cube_orange": 24.0,
}
_KNOWN_OBJECTS = frozenset((*_OBJECT_HUE_DEG, "pen_black", "can_silver", "eraser_white"))


@dataclass(frozen=True)
class Detection:
    """Image-space location and extent of one detected tabletop object."""

    target_label: str
    center_xy: tuple[float, float]
    bbox_xyxy: tuple[int, int, int, int]
    area_px: int


class ColorBlobDetector:
    """Locate a compact color region matching a known simulated object ID."""

    def __init__(self, hue_tolerance_deg: float = 24.0, min_area_px: int = 3) -> None:
        if hue_tolerance_deg <= 0 or hue_tolerance_deg > 180:
            raise ValueError("hue_tolerance_deg must be in (0, 180]")
        if min_area_px < 1:
            raise ValueError("min_area_px must be >= 1")
        self._hue_tolerance_deg = float(hue_tolerance_deg)
        self._min_area = int(min_area_px)

    def detect(self, image: np.ndarray, target_label: str) -> Detection | None:
        """Return a robust image-space target estimate, or `None` if absent."""
        if target_label not in _KNOWN_OBJECTS:
            return None
        frame = np.asarray(image)
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError("image must be an HxWx3 uint8 RGB array")

        rgb = frame.astype(np.float32) / 255.0
        maxc = rgb.max(axis=2)
        minc = rgb.min(axis=2)
        delta = maxc - minc
        saturation = np.divide(delta, maxc, out=np.zeros_like(delta), where=maxc > 1e-6)
        hue = np.zeros_like(maxc)
        chromatic = delta > 1e-6
        red_max = chromatic & (rgb[:, :, 0] >= maxc)
        green_max = chromatic & ~red_max & (rgb[:, :, 1] >= maxc)
        blue_max = chromatic & ~red_max & ~green_max
        hue[red_max] = (
            (rgb[:, :, 1][red_max] - rgb[:, :, 2][red_max]) / delta[red_max]
        ) % 6.0
        hue[green_max] = (
            (rgb[:, :, 2][green_max] - rgb[:, :, 0][green_max]) / delta[green_max] + 2.0
        )
        hue[blue_max] = (
            (rgb[:, :, 0][blue_max] - rgb[:, :, 1][blue_max]) / delta[blue_max] + 4.0
        )
        hue *= 60.0
        value = maxc
        if target_label in _OBJECT_HUE_DEG:
            target_hue = _OBJECT_HUE_DEG[target_label]
            hue_diff = np.abs((hue - target_hue + 180.0) % 360.0 - 180.0)
            mask = (
                (hue_diff <= self._hue_tolerance_deg)
                & (saturation >= 0.27)
                & (value >= 0.16)
            )
        elif target_label == "pen_black":
            # Exclude the renderer's near-black off-desk background.
            mask = (value >= 0.07) & (value <= 0.34) & (saturation <= 0.38)
        elif target_label == "can_silver":
            mask = (saturation <= 0.24) & (value >= 0.32) & (value <= 0.92)
        else:  # eraser_white
            mask = (saturation <= 0.22) & (value >= 0.78)
        padded = np.pad(mask.astype(np.uint8), 1)
        neighbors = sum(
            padded[dy : dy + frame.shape[0], dx : dx + frame.shape[1]]
            for dy in range(3)
            for dx in range(3)
            if (dy, dx) != (1, 1)
        )
        mask &= neighbors >= 2

        # The thin black pen can overlap the desk silhouette in the image.
        # Keep its strongest horizontal band and discard the table edge.
        if target_label == "pen_black" and np.any(mask):
            row_counts = mask.sum(axis=1)
            peak_row = int(np.argmax(row_counts))
            peak = int(row_counts[peak_row])
            rows = np.flatnonzero(row_counts >= max(3, int(peak * 0.18)))
            near_peak = rows[np.abs(rows - peak_row) <= 12]
            if peak >= 4 and near_peak.size:
                mask[: int(near_peak.min()), :] = False
                mask[int(near_peak.max()) + 1 :, :] = False
        ys, xs = np.nonzero(mask)
        if len(xs) < self._min_area:
            return None
        x_lo, x_hi = np.quantile(xs, [0.05, 0.95])
        y_lo, y_hi = np.quantile(ys, [0.05, 0.95])
        # Isolated color-like pixels and broad background regions are not an
        # object detection. Quantiles tolerate a few highlights/outliers.
        if (x_hi - x_lo) > 0.55 * frame.shape[1] or (y_hi - y_lo) > 0.55 * frame.shape[0]:
            return None
        in_blob = (xs >= x_lo) & (xs <= x_hi) & (ys >= y_lo) & (ys <= y_hi)
        xs, ys = xs[in_blob], ys[in_blob]
        if len(xs) < self._min_area:
            return None
        # Scene contains one target. A robust median center rejects isolated
        # matching pixels from highlights without adding an image library.
        cx = float(np.median(xs))
        cy = float(np.median(ys))
        return Detection(
            target_label=target_label,
            center_xy=(cx, cy),
            bbox_xyxy=(
                int(np.floor(x_lo)),
                int(np.floor(y_lo)),
                int(np.ceil(x_hi)) + 1,
                int(np.ceil(y_hi)) + 1,
            ),
            area_px=int(len(xs)),
        )


__all__ = ["ColorBlobDetector", "Detection"]
