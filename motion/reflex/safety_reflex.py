"""Deterministic Python SafetyReflex layer with edge, fault, slew, E-stop, and timeout guards."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntFlag

import numpy as np

from interface.protocol import CommWatchdog
from interface.spec import RobotSpec


class ReflexFlags(IntFlag):
    NONE = 0
    FRONT_EDGE = 1
    REAR_EDGE = 2
    COMM_TIMEOUT = 4
    ESTOP = 8
    SENSOR_FAULT = 16
    JOINT_CLAMPED = 32


@dataclass(frozen=True)
class ReflexResult:
    wheel_rad_s: np.ndarray
    neck_deg: np.ndarray
    triggered: bool
    flags: ReflexFlags


class SafetyReflex:
    """Hard-priority safety filter overriding policy/VLM commands before actuator execution."""

    def __init__(self, spec: RobotSpec) -> None:
        self.spec = spec
        self._timeout_ms = spec.control.comm_timeout_ms
        self._watchdog = CommWatchdog(self._timeout_ms)
        self._estop_latched = False

        self._tof_min_m = float(spec.sensors.edge_tof.range_m[0])
        self._edge_threshold_m = float(spec.sensors.edge_tof.edge_threshold_m)
        self._max_wheel_rad_s = float(spec.base.max_wheel_speed_rad_s)

        pan = spec.joint_by_name("neck_pan")
        tilt = spec.joint_by_name("neck_tilt")
        self._neck_min_deg = np.array([pan.range_deg[0], tilt.range_deg[0]], dtype=np.float32)
        self._neck_max_deg = np.array([pan.range_deg[1], tilt.range_deg[1]], dtype=np.float32)
        self._neck_max_speed_deg_s = np.array(
            [pan.max_speed_deg_s, tilt.max_speed_deg_s],
            dtype=np.float32,
        )

    def reset(self, now_ms: int = 0) -> None:
        self._estop_latched = False
        self._watchdog = CommWatchdog(self._timeout_ms)
        self._watchdog.feed(now_ms)

    def trigger_estop(self) -> None:
        self._estop_latched = True

    def feed_command(self, now_ms: int) -> None:
        self._watchdog.feed(now_ms)

    def _clamp_neck(
        self,
        target_neck_deg: np.ndarray,
        current_neck_deg: np.ndarray,
        dt_s: float,
    ) -> tuple[np.ndarray, bool]:
        curr = np.clip(current_neck_deg, self._neck_min_deg, self._neck_max_deg)
        range_clamped = np.clip(target_neck_deg, self._neck_min_deg, self._neck_max_deg)
        max_step = self._neck_max_speed_deg_s * np.float32(dt_s)
        delta = np.clip(range_clamped - curr, -max_step, max_step)
        out = np.clip(curr + delta, self._neck_min_deg, self._neck_max_deg).astype(np.float32)
        was_clamped = bool(not np.allclose(out, target_neck_deg, atol=1e-5, rtol=0.0))
        return out, was_clamped

    def filter(
        self,
        target_wheels_rad_s: np.ndarray,
        target_neck_deg: np.ndarray,
        current_neck_deg: np.ndarray,
        edge_distances_m: np.ndarray,
        dt_s: float,
        now_ms: int,
    ) -> ReflexResult:
        if not math.isfinite(dt_s) or dt_s <= 0.0:
            raise ValueError(f"dt_s must be positive and finite, got {dt_s}")

        wheels_in = np.asarray(target_wheels_rad_s, dtype=np.float32)
        neck_target = np.asarray(target_neck_deg, dtype=np.float32)
        neck_curr = np.asarray(current_neck_deg, dtype=np.float32)
        tof = np.asarray(edge_distances_m, dtype=np.float32)

        if wheels_in.shape != (2,):
            raise ValueError(f"Expected target_wheels_rad_s shape (2,), got {wheels_in.shape}")
        if neck_target.shape != (2,) or neck_curr.shape != (2,):
            raise ValueError("Expected neck angle arrays of shape (2,)")
        if tof.shape != (4,):
            raise ValueError(f"Expected edge_distances_m shape (4,), got {tof.shape}")
        if not np.all(np.isfinite(wheels_in)) or not np.all(np.isfinite(neck_target)):
            raise ValueError("Wheel and neck targets must be finite")
        if not np.all(np.isfinite(neck_curr)):
            raise ValueError("current_neck_deg must be finite")

        flags = ReflexFlags.NONE
        zero_wheels = np.zeros(2, dtype=np.float32)

        # Priority 1: Latched E-stop overrides everything and holds neck pose.
        if self._estop_latched:
            flags |= ReflexFlags.ESTOP
            held_neck = np.clip(neck_curr, self._neck_min_deg, self._neck_max_deg).astype(
                np.float32
            )
            return ReflexResult(
                wheel_rad_s=zero_wheels,
                neck_deg=held_neck,
                triggered=True,
                flags=flags,
            )

        out_neck, neck_clamped = self._clamp_neck(neck_target, neck_curr, dt_s)
        if neck_clamped:
            flags |= ReflexFlags.JOINT_CLAMPED

        # Priority 2: Communication timeout (> comm_timeout_ms) halts wheels.
        timed_out = self._watchdog.is_timed_out(now_ms)
        if timed_out:
            flags |= ReflexFlags.COMM_TIMEOUT

        # Priority 3: ToF sensor fault (non-finite or below range_m[0]) halts wheels.
        sensor_fault = bool(np.any(~np.isfinite(tof)) or np.any(tof < self._tof_min_m))
        if sensor_fault:
            flags |= ReflexFlags.SENSOR_FAULT

        if timed_out or sensor_fault:
            return ReflexResult(
                wheel_rad_s=zero_wheels,
                neck_deg=out_neck,
                triggered=True,
                flags=flags,
            )

        # Priority 4: Clamp wheel speed limits, then enforce front/rear drop-off guards.
        out_wheels = np.clip(
            wheels_in, -self._max_wheel_rad_s, self._max_wheel_rad_s
        ).astype(np.float32)
        if not np.allclose(out_wheels, wheels_in, atol=1e-5, rtol=0.0):
            flags |= ReflexFlags.JOINT_CLAMPED

        front_edge = bool(tof[0] > self._edge_threshold_m or tof[1] > self._edge_threshold_m)
        rear_edge = bool(tof[2] > self._edge_threshold_m or tof[3] > self._edge_threshold_m)

        if front_edge:
            flags |= ReflexFlags.FRONT_EDGE
        if rear_edge:
            flags |= ReflexFlags.REAR_EDGE

        if front_edge and rear_edge:
            out_wheels = zero_wheels
        elif front_edge and bool(np.any(out_wheels > 0.0)):
            # Blocks forward motion AND single-wheel pivots near the front drop-off.
            out_wheels = zero_wheels
        elif rear_edge and bool(np.any(out_wheels < 0.0)):
            # Blocks reverse motion AND single-wheel pivots near the rear drop-off.
            out_wheels = zero_wheels

        return ReflexResult(
            wheel_rad_s=out_wheels,
            neck_deg=out_neck,
            triggered=flags != ReflexFlags.NONE,
            flags=flags,
        )
