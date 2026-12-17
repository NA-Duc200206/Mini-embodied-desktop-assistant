"""Classic PID head-tracking controller and `look_at` episode evaluator."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from interface.spec import RobotSpec
from interface.types import ActionSpace
from motion.classic.detector import Detection, ObjectDetector

_DEFAULT_TASKS_PATH = Path(__file__).resolve().parents[2] / "configs" / "tasks" / "tasks.yaml"


def _load_center_tolerance_ratio(tasks_config_path: Path | str | None) -> float:
    path = Path(tasks_config_path) if tasks_config_path is not None else _DEFAULT_TASKS_PATH
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return float(raw["tasks"]["look_at"]["success"]["center_tolerance_ratio"])


@dataclass(frozen=True)
class LookAtPIDConfig:
    """PID gains and search-sweep speed for `LookAtPIDController`."""

    kp_pan: float = 0.55
    ki_pan: float = 0.02
    kd_pan: float = 0.08
    kp_tilt: float = 0.45
    ki_tilt: float = 0.01
    kd_tilt: float = 0.06
    search_sweep_speed: float = 0.25


class LookAtPIDController:
    """Vision-only PID controller commanding `[0, 0, neck_pan, neck_tilt]`."""

    def __init__(
        self,
        spec: RobotSpec,
        config: LookAtPIDConfig | None = None,
    ) -> None:
        self._spec = spec
        self._config = config or LookAtPIDConfig()
        self._action_space = ActionSpace(spec)
        self._half_fov_deg = 0.5 * float(spec.sensors.head_camera.fov_deg)
        self._default_dt_s = 1.0 / float(spec.control.policy_hz)

        pan_spec = spec.joint_by_name("neck_pan")
        tilt_spec = spec.joint_by_name("neck_tilt")
        self._pan_min_deg, self._pan_max_deg = (
            float(pan_spec.range_deg[0]),
            float(pan_spec.range_deg[1]),
        )
        self._tilt_min_deg, self._tilt_max_deg = (
            float(tilt_spec.range_deg[0]),
            float(tilt_spec.range_deg[1]),
        )
        self._pan_max_speed_deg_s = float(pan_spec.max_speed_deg_s)
        self._tilt_max_speed_deg_s = float(tilt_spec.max_speed_deg_s)

        self._pan_deg = 0.0
        self._tilt_deg = 12.0
        self._int_pan = 0.0
        self._int_tilt = 0.0
        self._prev_err_pan: float | None = None
        self._prev_err_tilt: float | None = None
        self._sweep_dir = 1.0

    @property
    def spec(self) -> RobotSpec:
        """Return the robot specification bound to this controller."""
        return self._spec

    @property
    def sweep_direction(self) -> float:
        """Current pan search sweep sign (`+1.0` left/CCW, `-1.0` right/CW)."""
        return self._sweep_dir

    def reset(self) -> None:
        """Reset PID integrators, derivatives, and neck pose estimates."""
        self._pan_deg = 0.0
        self._tilt_deg = float(np.clip(12.0, self._tilt_min_deg, self._tilt_max_deg))
        self._int_pan = 0.0
        self._int_tilt = 0.0
        self._prev_err_pan = None
        self._prev_err_tilt = None
        self._sweep_dir = 1.0

    def step(self, detection: Detection | None, dt_s: float) -> np.ndarray:
        """Compute normalized `(4,) float32` action `[0, 0, pan_cmd, tilt_cmd]` in `[-1, 1]`."""
        dt = float(dt_s) if math.isfinite(dt_s) and dt_s > 0.0 else self._default_dt_s
        dt = max(1e-3, dt)

        if (
            detection is not None
            and math.isfinite(detection.cx_norm)
            and math.isfinite(detection.cy_norm)
        ):
            # Camera sign: cx_norm < 0 is image-left (+yaw), cy_norm > 0 is image-down (+tilt).
            err_pan = float(np.clip(-detection.cx_norm, -1.0, 1.0))
            err_tilt = float(np.clip(detection.cy_norm, -1.0, 1.0))

            self._int_pan = float(np.clip(self._int_pan + err_pan * dt, -1.0, 1.0))
            self._int_tilt = float(np.clip(self._int_tilt + err_tilt * dt, -1.0, 1.0))

            der_pan = (
                0.0
                if self._prev_err_pan is None
                else float(np.clip((err_pan - self._prev_err_pan) / dt, -5.0, 5.0))
            )
            der_tilt = (
                0.0
                if self._prev_err_tilt is None
                else float(np.clip((err_tilt - self._prev_err_tilt) / dt, -5.0, 5.0))
            )
            self._prev_err_pan = err_pan
            self._prev_err_tilt = err_tilt

            raw_d_pan = (
                self._config.kp_pan * err_pan
                + self._config.ki_pan * self._int_pan
                + self._config.kd_pan * der_pan
            ) * self._half_fov_deg
            raw_d_tilt = (
                self._config.kp_tilt * err_tilt
                + self._config.ki_tilt * self._int_tilt
                + self._config.kd_tilt * der_tilt
            ) * self._half_fov_deg

            max_d_pan = self._pan_max_speed_deg_s * dt
            max_d_tilt = self._tilt_max_speed_deg_s * dt
            self._pan_deg = float(
                np.clip(
                    self._pan_deg + np.clip(raw_d_pan, -max_d_pan, max_d_pan),
                    self._pan_min_deg,
                    self._pan_max_deg,
                )
            )
            self._tilt_deg = float(
                np.clip(
                    self._tilt_deg + np.clip(raw_d_tilt, -max_d_tilt, max_d_tilt),
                    self._tilt_min_deg,
                    self._tilt_max_deg,
                )
            )
        else:
            self._int_pan = 0.0
            self._int_tilt = 0.0
            self._prev_err_pan = None
            self._prev_err_tilt = None

            sweep_lim = 0.85 * min(abs(self._pan_min_deg), abs(self._pan_max_deg))
            d_pan = (
                self._sweep_dir
                * self._config.search_sweep_speed
                * self._pan_max_speed_deg_s
                * dt
            )
            self._pan_deg += d_pan
            if self._pan_deg >= sweep_lim:
                self._pan_deg = sweep_lim
                self._sweep_dir = -1.0
            elif self._pan_deg <= -sweep_lim:
                self._pan_deg = -sweep_lim
                self._sweep_dir = 1.0

            target_scan_tilt = float(np.clip(18.0, self._tilt_min_deg, self._tilt_max_deg))
            max_d_tilt = 0.5 * self._tilt_max_speed_deg_s * dt
            tilt_step = float(np.clip(target_scan_tilt - self._tilt_deg, -max_d_tilt, max_d_tilt))
            self._tilt_deg = float(
                np.clip(self._tilt_deg + tilt_step, self._tilt_min_deg, self._tilt_max_deg)
            )

        physical = np.array([0.0, 0.0, self._pan_deg, self._tilt_deg], dtype=np.float32)
        norm = self._action_space.normalize(physical)
        norm[0] = 0.0
        norm[1] = 0.0
        return np.clip(norm, -1.0, 1.0).astype(np.float32)


def evaluate_look_at_episode(
    env: Any,
    controller: LookAtPIDController,
    detector: ObjectDetector,
    target_label: str,
    max_steps: int = 150,
    tasks_config_path: Path | str | None = None,
) -> dict[str, float]:
    """Run a `look_at` evaluation rollout on an already-reset environment."""
    tol = _load_center_tolerance_ratio(tasks_config_path)
    dt_s = 1.0 / float(controller.spec.control.policy_hz)
    controller.reset()

    image = env.render()
    centered_count = 0
    first_centered_step: int | None = None
    neck_history: list[np.ndarray] = []
    steps_run = 0

    for step_idx in range(max_steps):
        det = detector.detect(image, target_label=target_label)
        if det is not None and abs(det.cx_norm) <= tol and abs(det.cy_norm) <= tol:
            centered_count += 1
            if first_centered_step is None:
                first_centered_step = step_idx

        action = controller.step(det, dt_s=dt_s)
        obs, _, term, trunc, _ = env.step(action)
        steps_run += 1
        neck_history.append(np.asarray(obs["state"][:2], dtype=np.float32).copy())
        image = obs["image"]
        if term or trunc:
            break

    pct_time_centered = 100.0 * float(centered_count) / float(max(1, steps_run))
    latency_steps = first_centered_step if first_centered_step is not None else steps_run
    tracking_latency_ms = float(latency_steps) * dt_s * 1000.0

    if len(neck_history) >= 3:
        angles = np.stack(neck_history, axis=0)
        second_diff = np.diff(angles, n=2, axis=0)
        angular_jitter_deg = float(np.sqrt(np.mean(np.sum(second_diff * second_diff, axis=1))))
    else:
        angular_jitter_deg = 0.0

    return {
        "pct_time_centered": pct_time_centered,
        "tracking_latency_ms": tracking_latency_ms,
        "angular_jitter_deg": angular_jitter_deg,
    }
