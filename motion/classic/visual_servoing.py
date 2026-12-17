"""Vision-only visual servoing baseline for the `approach(object)` skill."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from interface.spec import RobotSpec
from motion.classic.detector import ColorBlobDetector, ObjectDetector
from motion.classic.look_at_pid import LookAtPIDConfig, LookAtPIDController


@dataclass(frozen=True)
class VisualServoingConfig:
    """Tuning parameters for `VisualServoingApproach`."""

    target_area_ratio: float = 0.085
    kp_turn: float = 0.9
    forward_speed: float = 0.55
    edge_backoff_steps: int = 4


class VisualServoingApproach:
    """Pure-vision visual servoing baseline consuming only camera RGB and proprioception."""

    def __init__(
        self,
        spec: RobotSpec,
        config: VisualServoingConfig | None = None,
        detector: ObjectDetector | None = None,
        pid_config: LookAtPIDConfig | None = None,
    ) -> None:
        self._spec = spec
        self._config = config or VisualServoingConfig()
        self._detector: ObjectDetector = detector or ColorBlobDetector()
        self._look_at = LookAtPIDController(spec, pid_config)
        self._dt_s = 1.0 / float(spec.control.policy_hz)
        self._half_fov_deg = 0.5 * float(spec.sensors.head_camera.fov_deg)
        self._edge_threshold_m = float(spec.sensors.edge_tof.edge_threshold_m)

        self._backoff_remaining = 0
        self._backoff_wheels = (0.0, 0.0)

    def reset(self) -> None:
        """Reset internal PID head tracker and edge-backoff memory."""
        self._look_at.reset()
        self._backoff_remaining = 0
        self._backoff_wheels = (0.0, 0.0)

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
        target_label: str | None = None,
    ) -> np.ndarray:
        """Compute normalized `(4,) float32` action using only `obs['image']` and `obs['state']`."""
        image = obs["image"]
        state = np.asarray(obs.get("state", np.zeros(8, dtype=np.float32)), dtype=np.float32)

        det = self._detector.detect(image, target_label=target_label)
        neck_action = self._look_at.step(det, dt_s=self._dt_s)

        edge_wheels = self._handle_edge_avoidance(state)
        if edge_wheels is not None:
            wl_norm, wr_norm = edge_wheels
        elif det is None or not (math.isfinite(det.cx_norm) and math.isfinite(det.area_ratio)):
            # Rotate gently in place in the sweep direction to bring target into view.
            turn = 0.22 * self._look_at.sweep_direction
            wl_norm, wr_norm = -turn, turn
        else:
            curr_pan_deg = (
                float(state[0])
                if state.shape[0] >= 2 and math.isfinite(float(state[0]))
                else 0.0
            )
            bearing_err_deg = curr_pan_deg - det.cx_norm * self._half_fov_deg

            if (
                det.area_ratio >= self._config.target_area_ratio
                and abs(bearing_err_deg) <= 15.0
            ):
                wl_norm, wr_norm = 0.0, 0.0
            elif abs(bearing_err_deg) > 30.0:
                v_ang = float(
                    np.clip(
                        self._config.kp_turn * math.radians(bearing_err_deg),
                        -0.65,
                        0.65,
                    )
                )
                if abs(v_ang) < 0.18:
                    v_ang = math.copysign(0.18, bearing_err_deg)
                wl_norm, wr_norm = -v_ang, v_ang
            else:
                area_ratio_frac = det.area_ratio / max(self._config.target_area_ratio, 1e-4)
                speed_scale = max(0.32, 1.0 - 0.7 * area_ratio_frac)
                v_lin = (
                    self._config.forward_speed
                    * speed_scale
                    * max(0.30, math.cos(math.radians(bearing_err_deg)))
                )
                v_ang = float(
                    np.clip(
                        self._config.kp_turn * math.radians(bearing_err_deg),
                        -0.50,
                        0.50,
                    )
                )
                wl_norm = float(np.clip(v_lin - v_ang, -1.0, 1.0))
                wr_norm = float(np.clip(v_lin + v_ang, -1.0, 1.0))

        out = np.array(
            [
                float(np.clip(wl_norm, -1.0, 1.0)),
                float(np.clip(wr_norm, -1.0, 1.0)),
                float(np.clip(neck_action[2], -1.0, 1.0)),
                float(np.clip(neck_action[3], -1.0, 1.0)),
            ],
            dtype=np.float32,
        )
        return out
