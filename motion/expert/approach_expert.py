"""Privileged-state expert controller for the `approach(object)` skill."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from interface.spec import RobotSpec
from interface.types import ActionSpace

_DEFAULT_TASKS_PATH = Path(__file__).resolve().parents[2] / "configs" / "tasks" / "tasks.yaml"


def _wrap_angle_deg(angle_deg: float) -> float:
    return (angle_deg + 180.0) % 360.0 - 180.0


def _load_approach_thresholds(tasks_config_path: Path | str | None) -> tuple[float, float]:
    path = Path(tasks_config_path) if tasks_config_path is not None else _DEFAULT_TASKS_PATH
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    success_cfg = raw["tasks"]["approach"]["success"]
    return float(success_cfg["max_distance_m"]), float(success_cfg["max_heading_err_deg"])


@dataclass(frozen=True)
class ApproachExpertConfig:
    """Tuning parameters for the privileged `ApproachExpert` controller."""

    kp_lin: float = 2.6
    kp_ang: float = 1.8
    pivot_threshold_deg: float = 35.0
    slow_radius_m: float = 0.16
    target_neck_tilt_deg: float = 18.0
    edge_backoff_steps: int = 4


class ApproachExpert:
    """Privileged-state controller that steers the robot toward a target object safely."""

    def __init__(
        self,
        spec: RobotSpec,
        config: ApproachExpertConfig | None = None,
        tasks_config_path: Path | str | None = None,
    ) -> None:
        self._spec = spec
        self._config = config or ApproachExpertConfig()
        self._action_space = ActionSpace(spec)
        self._max_distance_m, self._max_heading_err_deg = _load_approach_thresholds(
            tasks_config_path
        )

        self._max_wheel_rad_s = float(spec.base.max_wheel_speed_rad_s)
        self._edge_threshold_m = float(spec.sensors.edge_tof.edge_threshold_m)

        pan = spec.joint_by_name("neck_pan")
        tilt = spec.joint_by_name("neck_tilt")
        self._pan_min_deg, self._pan_max_deg = float(pan.range_deg[0]), float(pan.range_deg[1])
        self._tilt_min_deg, self._tilt_max_deg = float(tilt.range_deg[0]), float(tilt.range_deg[1])

        self._backoff_remaining = 0
        self._backoff_wheels = (0.0, 0.0)

    def reset(self) -> None:
        """Reset internal edge-backoff state before starting a new episode."""
        self._backoff_remaining = 0
        self._backoff_wheels = (0.0, 0.0)

    def _encode_action(
        self,
        wl_norm: float,
        wr_norm: float,
        neck_pan_deg: float,
        neck_tilt_deg: float,
    ) -> np.ndarray:
        physical = np.array(
            [
                float(np.clip(wl_norm, -1.0, 1.0)) * self._max_wheel_rad_s,
                float(np.clip(wr_norm, -1.0, 1.0)) * self._max_wheel_rad_s,
                float(np.clip(neck_pan_deg, self._pan_min_deg, self._pan_max_deg)),
                float(np.clip(neck_tilt_deg, self._tilt_min_deg, self._tilt_max_deg)),
            ],
            dtype=np.float32,
        )
        norm = self._action_space.normalize(physical)
        return np.clip(norm, -1.0, 1.0).astype(np.float32)

    def _handle_edge_avoidance(self, state: np.ndarray) -> tuple[float, float] | None:
        if state.shape[0] < 8:
            self._backoff_remaining = 0
            return (0.0, 0.0)

        tof = state[4:8]
        if not np.all(np.isfinite(tof)):
            self._backoff_remaining = 0
            return (0.0, 0.0)

        fl_edge = bool(tof[0] > self._edge_threshold_m)
        fr_edge = bool(tof[1] > self._edge_threshold_m)
        rl_edge = bool(tof[2] > self._edge_threshold_m)
        rr_edge = bool(tof[3] > self._edge_threshold_m)

        front_edge = fl_edge or fr_edge
        rear_edge = rl_edge or rr_edge

        if front_edge and rear_edge:
            self._backoff_remaining = 0
            self._backoff_wheels = (0.0, 0.0)
            return (0.0, 0.0)

        if front_edge:
            if fl_edge and not fr_edge:
                self._backoff_wheels = (-0.30, -0.60)
            elif fr_edge and not fl_edge:
                self._backoff_wheels = (-0.60, -0.30)
            else:
                self._backoff_wheels = (-0.50, -0.50)
            self._backoff_remaining = max(0, self._config.edge_backoff_steps - 1)
            return self._backoff_wheels

        if rear_edge:
            if rl_edge and not rr_edge:
                self._backoff_wheels = (0.60, 0.30)
            elif rr_edge and not rl_edge:
                self._backoff_wheels = (0.30, 0.60)
            else:
                self._backoff_wheels = (0.50, 0.50)
            self._backoff_remaining = max(0, self._config.edge_backoff_steps - 1)
            return self._backoff_wheels

        if self._backoff_remaining > 0:
            self._backoff_remaining -= 1
            return self._backoff_wheels

        return None

    def act(
        self,
        obs: dict[str, np.ndarray],
        privileged: dict[str, Any],
        target_object_id: str | None = None,
    ) -> np.ndarray:
        """Compute normalized `(4,) float32` action in `[-1.0, 1.0]`."""
        tilt_deg = float(
            np.clip(self._config.target_neck_tilt_deg, self._tilt_min_deg, self._tilt_max_deg)
        )

        objects = privileged.get("objects")
        if not isinstance(objects, dict) or not objects:
            return self._encode_action(0.0, 0.0, 0.0, tilt_deg)

        if target_object_id is not None and target_object_id in objects:
            obj_xyz = objects[target_object_id]
        else:
            obj_xyz = next(iter(objects.values()))

        robot_pos = privileged.get("robot_pos_xyz")
        yaw_raw = privileged.get("robot_yaw_deg")
        if robot_pos is None or yaw_raw is None:
            return self._encode_action(0.0, 0.0, 0.0, tilt_deg)

        rx, ry = float(robot_pos[0]), float(robot_pos[1])
        ox, oy = float(obj_xyz[0]), float(obj_xyz[1])
        robot_yaw_deg = float(yaw_raw)
        if not (
            math.isfinite(rx)
            and math.isfinite(ry)
            and math.isfinite(ox)
            and math.isfinite(oy)
            and math.isfinite(robot_yaw_deg)
        ):
            return self._encode_action(0.0, 0.0, 0.0, tilt_deg)

        dx = ox - rx
        dy = oy - ry
        dist_m = math.hypot(dx, dy)
        desired_deg = math.degrees(math.atan2(dy, dx)) if dist_m > 1e-6 else robot_yaw_deg
        heading_err_deg = _wrap_angle_deg(desired_deg - robot_yaw_deg)
        pan_deg = float(np.clip(heading_err_deg, self._pan_min_deg, self._pan_max_deg))

        state = np.asarray(obs.get("state", np.zeros(8, dtype=np.float32)), dtype=np.float32)
        edge_wheels = self._handle_edge_avoidance(state)
        if edge_wheels is not None:
            return self._encode_action(edge_wheels[0], edge_wheels[1], pan_deg, tilt_deg)

        if dist_m <= self._max_distance_m and abs(heading_err_deg) <= self._max_heading_err_deg:
            return self._encode_action(0.0, 0.0, pan_deg, tilt_deg)

        heading_err_rad = math.radians(heading_err_deg)
        if (
            abs(heading_err_deg) > self._config.pivot_threshold_deg
            or dist_m <= self._max_distance_m
        ):
            v_ang = float(np.clip(self._config.kp_ang * heading_err_rad, -0.85, 0.85))
            if abs(heading_err_deg) > 1.0 and abs(v_ang) < 0.20:
                v_ang = math.copysign(0.20, heading_err_deg)
            wl_norm = -v_ang
            wr_norm = v_ang
        else:
            raw_lin = self._config.kp_lin * dist_m
            if dist_m < self._config.slow_radius_m:
                slow_cap = 0.85 * (dist_m / max(self._config.slow_radius_m, 1e-6))
                v_lin = min(raw_lin, max(0.18, slow_cap))
            else:
                v_lin = min(raw_lin, 0.85)
            v_lin *= max(0.25, math.cos(heading_err_rad))
            v_ang = float(np.clip(self._config.kp_ang * heading_err_rad, -0.60, 0.60))
            wl_norm = float(np.clip(v_lin - v_ang, -1.0, 1.0))
            wr_norm = float(np.clip(v_lin + v_ang, -1.0, 1.0))

        return self._encode_action(wl_norm, wr_norm, pan_deg, tilt_deg)
