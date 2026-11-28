"""Phase 0 deterministic stub SimRobotBackend adhering to RobotInterface.

Replaced by full MuJoCo physics simulation in Phase 1 while preserving the exact interface.
"""

from __future__ import annotations

import numpy as np

from interface.robot_interface import RobotInterface
from interface.spec import RobotSpec
from interface.types import ActionChunk, ActionSpace, Observation


class SimRobotBackend(RobotInterface):
    """Deterministic stub simulator enabling parallel Studio, brain, and test development."""

    def __init__(self, spec: RobotSpec) -> None:
        self._spec = spec
        self._action_space = ActionSpace(spec)
        self._rng = np.random.default_rng(0)
        self._estop_active = False
        self._timestamp_s = 0.0
        self._neck_angles_deg = np.zeros(2, dtype=np.float32)
        self._arm_angles_deg = np.zeros(2, dtype=np.float32)
        self._wheel_velocities_rad_s = np.zeros(2, dtype=np.float32)
        self._edge_distances_m = np.full(4, 0.02, dtype=np.float32)
        self._image = self._render_stub_image()

    def _render_stub_image(self) -> np.ndarray:
        h, w = self._spec.sensors.head_camera.resolution
        return self._rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)

    def set_stub_edge_distances(self, distances_m: np.ndarray) -> None:
        """Test helper to inject synthetic 4-corner ToF readings (FL, FR, RL, RR)."""
        arr = np.asarray(distances_m, dtype=np.float32)
        if arr.shape != (4,):
            raise ValueError(f"Expected 4 edge distances, got {arr.shape}")
        self._edge_distances_m = arr.copy()

    def get_observation(self) -> Observation:
        obs = Observation(
            image=self._image.copy(),
            neck_angles_deg=self._neck_angles_deg.copy(),
            arm_angles_deg=self._arm_angles_deg.copy(),
            wheel_velocities_rad_s=self._wheel_velocities_rad_s.copy(),
            edge_distances_m=self._edge_distances_m.copy(),
            timestamp_s=self._timestamp_s,
            imu=None,
        )
        obs.validate(self._spec)
        return obs

    def send_action_chunk(self, chunk: ActionChunk) -> None:
        chunk.validate(self._spec)
        if self._estop_active:
            self._wheel_velocities_rad_s[:] = 0.0
            return

        physical = self._action_space.denormalize(chunk.actions)
        target_wheels = physical[-1, :2].copy()
        target_neck = physical[-1, 2:4].copy()

        # Reflex precedence (Rule 4): block forward motion if front ToF detects drop-off,
        # and block reverse motion if rear ToF detects drop-off.
        thresh = self._spec.sensors.edge_tof.edge_threshold_m
        front_edge = bool(np.any(self._edge_distances_m[:2] > thresh))
        rear_edge = bool(np.any(self._edge_distances_m[2:] > thresh))
        if front_edge:
            target_wheels = np.minimum(target_wheels, 0.0)
        if rear_edge:
            target_wheels = np.maximum(target_wheels, 0.0)

        self._wheel_velocities_rad_s = target_wheels.astype(np.float32)
        self._neck_angles_deg = target_neck.astype(np.float32)
        self._timestamp_s += len(chunk.actions) / chunk.hz
        self._image = self._render_stub_image()

    def emergency_stop(self) -> None:
        self._estop_active = True
        self._wheel_velocities_rad_s[:] = 0.0

    def reset(self, seed: int | None = None) -> Observation:
        self._rng = np.random.default_rng(seed)
        self._estop_active = False
        self._timestamp_s = 0.0
        self._neck_angles_deg = np.zeros(2, dtype=np.float32)
        self._arm_angles_deg = np.zeros(2, dtype=np.float32)
        self._wheel_velocities_rad_s = np.zeros(2, dtype=np.float32)
        self._edge_distances_m = np.full(4, 0.02, dtype=np.float32)
        self._image = self._render_stub_image()
        return self.get_observation()

    def spec(self) -> RobotSpec:
        return self._spec

    def close(self) -> None:
        self._estop_active = True
        self._wheel_velocities_rad_s[:] = 0.0
