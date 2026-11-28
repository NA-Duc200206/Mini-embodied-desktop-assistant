"""Core observation, action, action-space, and LeRobot dataset schema definitions."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from interface.spec import RobotSpec


@dataclass(frozen=True)
class Observation:
    """Single hardware-agnostic robot observation (no privileged sim state)."""

    image: np.ndarray
    neck_angles_deg: np.ndarray
    arm_angles_deg: np.ndarray
    wheel_velocities_rad_s: np.ndarray
    edge_distances_m: np.ndarray
    timestamp_s: float
    imu: np.ndarray | None = None

    def validate(self, spec: RobotSpec) -> None:
        h, w = spec.sensors.head_camera.resolution
        if self.image.shape != (h, w, 3) or self.image.dtype != np.uint8:
            raise ValueError(
                f"Expected image shape ({h}, {w}, 3) uint8, got "
                f"{self.image.shape} {self.image.dtype}"
            )
        if self.neck_angles_deg.shape != (2,):
            raise ValueError(
                f"Expected neck_angles_deg shape (2,), got {self.neck_angles_deg.shape}"
            )
        if self.arm_angles_deg.shape != (2,):
            raise ValueError(
                f"Expected arm_angles_deg shape (2,), got {self.arm_angles_deg.shape}"
            )
        if self.wheel_velocities_rad_s.shape != (2,):
            shape = self.wheel_velocities_rad_s.shape
            raise ValueError(f"Expected wheel_velocities_rad_s shape (2,), got {shape}")
        if self.edge_distances_m.shape != (4,):
            raise ValueError(
                f"Expected edge_distances_m shape (4,), got {self.edge_distances_m.shape}"
            )
        if not np.all(np.isfinite(self.to_proprio_vector())):
            raise ValueError("Observation proprioception contains non-finite values")
        if not np.all(np.isfinite(self.arm_angles_deg)):
            raise ValueError("Observation arm_angles_deg contains non-finite values")
        if (
            not isinstance(self.timestamp_s, (int, float))
            or isinstance(self.timestamp_s, bool)
            or not math.isfinite(self.timestamp_s)
            or self.timestamp_s < 0.0
        ):
            raise ValueError(f"Observation timestamp_s must be finite >= 0, got {self.timestamp_s}")
        if self.imu is not None and (self.imu.shape != (6,) or not np.all(np.isfinite(self.imu))):
            raise ValueError(f"Expected finite imu shape (6,), got {self.imu.shape}")

    def to_proprio_vector(self) -> np.ndarray:
        """Return 8-dim policy proprioception: [neck_pan, neck_tilt, wheel_l, wheel_r, tof_0..3]."""
        return np.concatenate(
            [
                self.neck_angles_deg.astype(np.float32),
                self.wheel_velocities_rad_s.astype(np.float32),
                self.edge_distances_m.astype(np.float32),
            ]
        )


@dataclass(frozen=True)
class ActionChunk:
    """Normalized v1 policy action chunk of shape (T, 4) in [-1.0, 1.0]."""

    actions: np.ndarray
    hz: float
    chunk_id: int = 0

    def validate(self, spec: RobotSpec) -> None:
        arr = np.asarray(self.actions)
        expected_dim = len(spec.policy_action_names())
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != expected_dim:
            raise ValueError(
                f"Expected ActionChunk shape (T>=1, {expected_dim}), got {arr.shape}"
            )
        if not np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.bool_):
            raise ValueError(f"ActionChunk actions must have numeric dtype, got {arr.dtype}")
        if (
            not isinstance(self.hz, (int, float))
            or isinstance(self.hz, bool)
            or not math.isfinite(self.hz)
            or self.hz <= 0.0
        ):
            raise ValueError(f"ActionChunk hz must be positive finite number, got {self.hz!r}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("ActionChunk contains NaN or Inf values")
        if np.any(arr < -1.0) or np.any(arr > 1.0):
            raise ValueError(
                f"ActionChunk values must lie in [-1.0, 1.0], got [{arr.min()}, {arr.max()}]"
            )


class ActionSpace:
    """Bidirectional mapping between normalized [-1, 1] policy actions and physical limits."""

    def __init__(self, spec: RobotSpec) -> None:
        self._spec = spec
        max_w = spec.base.max_wheel_speed_rad_s
        pan_lo, pan_hi = spec.joint_by_name("neck_pan").range_deg
        tilt_lo, tilt_hi = spec.joint_by_name("neck_tilt").range_deg
        self._low = np.array([-max_w, -max_w, pan_lo, tilt_lo], dtype=np.float32)
        self._high = np.array([max_w, max_w, pan_hi, tilt_hi], dtype=np.float32)

    @property
    def low(self) -> np.ndarray:
        return self._low.copy()

    @property
    def high(self) -> np.ndarray:
        return self._high.copy()

    def denormalize(self, norm_actions: np.ndarray) -> np.ndarray:
        arr = np.asarray(norm_actions, dtype=np.float32)
        return self._low + 0.5 * (arr + 1.0) * (self._high - self._low)

    def normalize(self, physical_actions: np.ndarray) -> np.ndarray:
        arr = np.asarray(physical_actions, dtype=np.float32)
        return 2.0 * (arr - self._low) / (self._high - self._low) - 1.0


def build_lerobot_features(spec: RobotSpec) -> dict[str, dict[str, object]]:
    """Shared LeRobot dataset feature contract for both simulation and real robot."""
    h, w = spec.sensors.head_camera.resolution
    return {
        "observation.images.head": {
            "dtype": "video",
            "shape": (h, w, 3),
            "names": ["height", "width", "channel"],
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (8,),
            "names": [
                "neck_pan_deg",
                "neck_tilt_deg",
                "wheel_left_rad_s",
                "wheel_right_rad_s",
                "edge_tof_fl_m",
                "edge_tof_fr_m",
                "edge_tof_rl_m",
                "edge_tof_rr_m",
            ],
        },
        "action": {
            "dtype": "float32",
            "shape": (4,),
            "names": list(spec.policy_action_names()),
        },
    }
