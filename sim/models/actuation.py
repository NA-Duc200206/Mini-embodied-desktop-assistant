"""Motor gain, servo backlash deadband, and slew-rate actuation model."""

from __future__ import annotations

import numpy as np

from interface.spec import RobotSpec
from sim.models.randomization import EpisodeRandomization


class ActuationModel:
    """Models wheel motor gain and neck servo backlash + speed limits."""

    def __init__(
        self,
        spec: RobotSpec,
        params: EpisodeRandomization,
        enabled: bool = True,
    ) -> None:
        self.spec = spec
        self.params = params
        self.enabled = enabled

        pan = spec.joint_by_name("neck_pan")
        tilt = spec.joint_by_name("neck_tilt")
        self._neck_min = np.array([pan.range_deg[0], tilt.range_deg[0]], dtype=np.float32)
        self._neck_max = np.array([pan.range_deg[1], tilt.range_deg[1]], dtype=np.float32)
        self._neck_max_speed = np.array(
            [pan.max_speed_deg_s, tilt.max_speed_deg_s],
            dtype=np.float32,
        )
        self._max_wheel = float(spec.base.max_wheel_speed_rad_s)
        self._neck_state = np.zeros(2, dtype=np.float32)

    def reset(self, neck_deg: np.ndarray | None = None) -> None:
        if neck_deg is None:
            self._neck_state = np.zeros(2, dtype=np.float32)
            return
        arr = np.asarray(neck_deg, dtype=np.float32)
        if arr.shape != (2,):
            raise ValueError(f"Expected neck_deg shape (2,), got {arr.shape}")
        self._neck_state = np.clip(arr, self._neck_min, self._neck_max).astype(np.float32)

    def step(
        self,
        target_wheels: np.ndarray,
        target_neck: np.ndarray,
        dt_s: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        if dt_s <= 0.0 or not np.isfinite(dt_s):
            raise ValueError(f"dt_s must be positive and finite, got {dt_s}")

        wheels = np.asarray(target_wheels, dtype=np.float32)
        neck = np.asarray(target_neck, dtype=np.float32)
        if wheels.shape != (2,):
            raise ValueError(f"Expected target_wheels shape (2,), got {wheels.shape}")
        if neck.shape != (2,):
            raise ValueError(f"Expected target_neck shape (2,), got {neck.shape}")

        clamped_neck = np.clip(neck, self._neck_min, self._neck_max).astype(np.float32)
        if not self.enabled:
            clamped_wheels = np.clip(wheels, -self._max_wheel, self._max_wheel).astype(np.float32)
            self._neck_state = clamped_neck.copy()
            return clamped_wheels, clamped_neck

        scaled_wheels = wheels * np.float32(self.params.wheel_motor_gain)
        out_wheels = np.clip(scaled_wheels, -self._max_wheel, self._max_wheel).astype(np.float32)

        delta = clamped_neck - self._neck_state
        deadband = np.float32(0.5 * self.params.servo_backlash_deg)
        if deadband > 0.0:
            delta = np.where(np.abs(delta) <= deadband, 0.0, delta)

        max_step = self._neck_max_speed * np.float32(self.params.servo_speed_scale * dt_s)
        clipped_delta = np.clip(delta, -max_step, max_step)
        next_neck = np.clip(self._neck_state + clipped_delta, self._neck_min, self._neck_max)
        self._neck_state = next_neck.astype(np.float32)
        return out_wheels, self._neck_state.copy()
