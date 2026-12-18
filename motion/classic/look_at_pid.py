"""Classic pan/tilt PID baseline for keeping a detected object centered."""

from __future__ import annotations

from typing import Any

import numpy as np

from interface.spec import RobotSpec
from interface.types import ActionSpace
from motion.classic.detector import ColorBlobDetector


class LookAtPIDController:
    """Image-space proportional-integral-derivative controller for the neck."""

    def __init__(
        self,
        spec: RobotSpec,
        detector: ColorBlobDetector | None = None,
        *,
        kp: float = 0.42,
        ki: float = 0.0,
        kd: float = 0.06,
    ) -> None:
        self._spec = spec
        self._action_space = ActionSpace(spec)
        self._detector = detector or ColorBlobDetector()
        self._kp, self._ki, self._kd = float(kp), float(ki), float(kd)
        self.reset()

    def reset(self) -> None:
        self._integral = np.zeros(2, dtype=np.float64)
        self._previous_error: np.ndarray | None = None
        self._last_center: tuple[float, float] | None = None
        self._seen_steps = 0
        self._lost_steps = 0

    @property
    def last_center(self) -> tuple[float, float] | None:
        return self._last_center

    def act(self, obs: dict[str, np.ndarray], target_label: str) -> np.ndarray:
        image = obs["image"]
        detection = self._detector.detect(image, target_label)
        h, w = image.shape[:2]
        if detection is None:
            self._seen_steps = 0
            self._lost_steps += 1
            pan_limits = self._spec.joint_by_name("neck_pan").range_deg
            span = min(abs(float(pan_limits[0])), abs(float(pan_limits[1])), 85.0)
            scan_index = (self._lost_steps // 8) % 22
            if scan_index > 11:
                scan_index = 22 - scan_index
            pan_target = -span + 2.0 * span * scan_index / 11.0
            tilt_limits = self._spec.joint_by_name("neck_tilt").range_deg
            tilt_target = float(np.clip(18.0, *tilt_limits))
            # If the target lies behind the camera, a slow base turn extends
            # the neck's limited pan range to a full-circle search.
            search_turn = 0.10
            physical = np.array(
                [
                    -search_turn * self._spec.base.max_wheel_speed_rad_s,
                    search_turn * self._spec.base.max_wheel_speed_rad_s,
                    pan_target,
                    tilt_target,
                ],
                dtype=np.float32,
            )
            return np.clip(self._action_space.normalize(physical), -1.0, 1.0)

        self._seen_steps += 1
        self._lost_steps = 0
        self._last_center = detection.center_xy
        error = np.array(
            [(detection.center_xy[0] - (w - 1) / 2) / max(w / 2, 1),
             (detection.center_xy[1] - (h - 1) / 2) / max(h / 2, 1)],
            dtype=np.float64,
        )
        self._integral = np.clip(self._integral + error, -4.0, 4.0)
        derivative = (
            np.zeros(2, dtype=np.float64)
            if self._previous_error is None
            else error - self._previous_error
        )
        self._previous_error = error

        state = np.asarray(obs.get("state", np.zeros(8)), dtype=np.float32)
        pan = float(state[0]) if state.size >= 2 else 0.0
        tilt = float(state[1]) if state.size >= 2 else 0.0
        pan_limit = self._spec.joint_by_name("neck_pan").range_deg
        tilt_limit = self._spec.joint_by_name("neck_tilt").range_deg
        # Camera image x points opposite the positive pan joint in this MJCF.
        pan_target = (
            pan
            - self._kp * 45.0 * error[0]
            - self._ki * self._integral[0]
            - self._kd * 45.0 * derivative[0]
        )
        tilt_target = (
            tilt
            + self._kp * 35.0 * error[1]
            + self._ki * self._integral[1]
            + self._kd * 35.0 * derivative[1]
        )
        pan_target = float(np.clip(pan_target, *pan_limit))
        tilt_target = float(np.clip(tilt_target, *tilt_limit))
        physical = np.array([0.0, 0.0, pan_target, tilt_target], dtype=np.float32)
        return np.clip(self._action_space.normalize(physical), -1.0, 1.0)


def evaluate_look_at_episode(
    env: Any,
    controller: LookAtPIDController,
    detector: ColorBlobDetector,
    *,
    target_label: str,
    max_steps: int,
) -> dict[str, float]:
    """Run a fixed-duration tracking episode and calculate frozen look-at metrics."""
    controller.reset()
    observation = env._backend.get_observation()
    obs = {"image": observation.image, "state": observation.to_proprio_vector()}
    h, w = obs["image"].shape[:2]
    centered: list[bool] = []
    pan_history: list[float] = []
    first_seen: int | None = None
    for step in range(max_steps):
        action = controller.act(obs, target_label)
        detection = detector.detect(obs["image"], target_label)
        if detection is None:
            centered.append(False)
        else:
            if first_seen is None:
                first_seen = step
            dx = abs(detection.center_xy[0] - (w - 1) / 2) / w
            dy = abs(detection.center_xy[1] - (h - 1) / 2) / h
            centered.append(dx <= 0.10 and dy <= 0.10)
        state = np.asarray(obs["state"], dtype=np.float32)
        pan_history.append(float(state[0]))
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break

    duration_steps = max(len(centered), 1)
    if len(pan_history) >= 2:
        jitter = float(np.sqrt(np.mean(np.diff(pan_history) ** 2)))
    else:
        jitter = 0.0
    latency_ms = float(first_seen or 0) * 1000.0 / float(env._spec.control.policy_hz)
    return {
        "pct_time_centered": 100.0 * sum(centered) / duration_steps,
        "tracking_latency_ms": latency_ms,
        "angular_jitter_deg": jitter,
    }


__all__ = ["LookAtPIDController", "evaluate_look_at_episode"]
