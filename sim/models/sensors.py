"""Pure-NumPy ToF and head camera sensor noise/augmentation models."""

from __future__ import annotations

import numpy as np

from interface.spec import RobotSpec
from sim.models.randomization import EpisodeRandomization


def _separable_box_blur(img_f: np.ndarray, kernel: int) -> np.ndarray:
    """Apply an odd-sized 2D box blur to a float32 `(H, W, 3)` image using edge padding."""
    if kernel <= 1:
        return img_f
    pad = kernel // 2

    padded_x = np.pad(img_f, ((0, 0), (pad, pad), (0, 0)), mode="edge")
    csum_x = np.cumsum(padded_x, axis=1, dtype=np.float32)
    zeros_x = np.zeros((img_f.shape[0], 1, img_f.shape[2]), dtype=np.float32)
    csum_x = np.concatenate((zeros_x, csum_x), axis=1)
    blur_x = (csum_x[:, kernel:, :] - csum_x[:, :-kernel, :]) / float(kernel)

    padded_y = np.pad(blur_x, ((pad, pad), (0, 0), (0, 0)), mode="edge")
    csum_y = np.cumsum(padded_y, axis=0, dtype=np.float32)
    zeros_y = np.zeros((1, img_f.shape[1], img_f.shape[2]), dtype=np.float32)
    csum_y = np.concatenate((zeros_y, csum_y), axis=0)
    return (csum_y[kernel:, :, :] - csum_y[:-kernel, :, :]) / float(kernel)


class SensorNoiseModel:
    """Applies randomized ToF noise/dropout and camera jitter/blur/noise without mutating inputs."""

    def __init__(
        self,
        spec: RobotSpec,
        params: EpisodeRandomization,
        enabled: bool = True,
    ) -> None:
        self.spec = spec
        self.params = params
        self.enabled = enabled

    def apply_tof(self, distances_m: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        arr = np.asarray(distances_m, dtype=np.float32).copy()
        if not self.enabled:
            return arr
        if self.params.tof_noise_std_m == 0.0 and self.params.tof_dropout_prob == 0.0:
            return arr

        lo, hi = self.spec.sensors.edge_tof.range_m
        if self.params.tof_noise_std_m > 0.0:
            noise = rng.normal(0.0, self.params.tof_noise_std_m, size=arr.shape).astype(np.float32)
            arr = arr + noise

        arr = np.clip(arr, lo, hi).astype(np.float32, copy=False)
        if self.params.tof_dropout_prob > 0.0:
            drop_mask = rng.random(arr.shape) < self.params.tof_dropout_prob
            arr = np.where(drop_mask, np.float32(hi), arr).astype(np.float32, copy=False)
        return arr

    def apply_camera(self, image_rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8:
            raise ValueError(
                f"Expected (H, W, 3) uint8 image, got {image_rgb.shape} {image_rgb.dtype}"
            )
        if not self.enabled:
            return image_rgb.copy()

        p = self.params
        is_identity = (
            p.camera_blur_kernel <= 1
            and p.camera_noise_std == 0.0
            and p.camera_exposure_shift == 0.0
            and p.camera_brightness == 1.0
            and p.camera_contrast == 1.0
            and p.camera_saturation == 1.0
        )
        if is_identity:
            return image_rgb.copy()

        img_f = image_rgb.astype(np.float32) / 255.0

        if p.camera_blur_kernel >= 3:
            img_f = _separable_box_blur(img_f, p.camera_blur_kernel)

        if p.camera_exposure_shift != 0.0:
            img_f = img_f * np.float32(2.0**p.camera_exposure_shift)

        if p.camera_brightness != 1.0:
            img_f = img_f * np.float32(p.camera_brightness)

        if p.camera_contrast != 1.0:
            mean_val = img_f.mean(axis=(0, 1), keepdims=True)
            img_f = (img_f - mean_val) * np.float32(p.camera_contrast) + mean_val

        if p.camera_saturation != 1.0:
            luma = (
                0.299 * img_f[..., 0:1]
                + 0.587 * img_f[..., 1:2]
                + 0.114 * img_f[..., 2:3]
            )
            img_f = luma + (img_f - luma) * np.float32(p.camera_saturation)

        if p.camera_noise_std > 0.0:
            noise = rng.normal(0.0, p.camera_noise_std, size=img_f.shape).astype(np.float32)
            img_f = img_f + noise

        img_u8 = np.clip(np.rint(img_f * 255.0), 0.0, 255.0).astype(np.uint8)
        return img_u8
