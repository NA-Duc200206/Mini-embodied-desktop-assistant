"""Color based visual-servoing baseline for `approach(object)`."""

from __future__ import annotations

import numpy as np

from interface.spec import RobotSpec
from interface.types import ActionSpace
from motion.classic.detector import ColorBlobDetector


class VisualServoingApproach:
    """Align the target in the image, then drive until its image scale is near."""

    def __init__(
        self,
        spec: RobotSpec,
        detector: ColorBlobDetector | None = None,
        *,
        align_gain: float = 1.0,
        drive_speed: float = 0.28,
        stop_bbox_fraction: float = 0.70,
    ) -> None:
        self._spec = spec
        self._detector = detector or ColorBlobDetector()
        self._align_gain = float(align_gain)
        self._drive_speed = float(drive_speed)
        self._stop_bbox_fraction = float(stop_bbox_fraction)
        self._lost_count = 0
        self._action_space = ActionSpace(spec)
        self._edge_threshold_m = float(spec.sensors.edge_tof.edge_threshold_m)

    def reset(self) -> None:
        self._lost_count = 0

    def act(self, obs: dict[str, np.ndarray], target_label: str) -> np.ndarray:
        image = obs["image"]
        state = np.asarray(obs.get("state", np.zeros(8)), dtype=np.float32)
        if state.size >= 8:
            tof = state[4:8]
            front_edge = bool(np.any(tof[:2] > self._edge_threshold_m))
            rear_edge = bool(np.any(tof[2:] > self._edge_threshold_m))
            if front_edge and rear_edge:
                wheel = 0.0
            elif front_edge:
                wheel = -0.35
            elif rear_edge:
                wheel = 0.35
            else:
                wheel = None
            if wheel is not None:
                tilt = float(
                    np.clip(18.0, *self._spec.joint_by_name("neck_tilt").range_deg)
                )
                physical = np.array(
                    [wheel, wheel, 0.0, tilt], dtype=np.float32
                ) * np.array(
                    [
                        self._spec.base.max_wheel_speed_rad_s,
                        self._spec.base.max_wheel_speed_rad_s,
                        1.0,
                        1.0,
                    ],
                    dtype=np.float32,
                )
                return np.clip(self._action_space.normalize(physical), -1.0, 1.0)

        detection = self._detector.detect(image, target_label)
        h, w = image.shape[:2]
        if detection is None:
            self._lost_count += 1
            # Sweep the neck across its useful range without translating while
            # the target is outside the camera field of view.
            pan_limit = self._spec.joint_by_name("neck_pan").range_deg
            span = min(abs(float(pan_limit[0])), abs(float(pan_limit[1])), 85.0)
            scan_index = (self._lost_count // 8) % 22
            if scan_index > 11:
                scan_index = 22 - scan_index
            pan = -span + 2.0 * span * scan_index / 11.0
            tilt_limit = self._spec.joint_by_name("neck_tilt").range_deg
            tilt = float(np.clip(18.0, *tilt_limit))
            # A slow chassis turn complements the neck sweep so objects behind
            # the head camera's pan range remain searchable.
            search_turn = 0.12
            physical = np.array(
                [
                    -search_turn * self._spec.base.max_wheel_speed_rad_s,
                    search_turn * self._spec.base.max_wheel_speed_rad_s,
                    pan,
                    tilt,
                ],
                dtype=np.float32,
            )
            return np.clip(self._action_space.normalize(physical), -1.0, 1.0)
        self._lost_count = 0

        x_error = (detection.center_xy[0] - (w - 1) / 2) / max(w / 2, 1)
        bbox = detection.bbox_xyxy
        extent = max(bbox[2] - bbox[0], bbox[3] - bbox[1]) / max(h, w)
        turn = float(np.clip(-self._align_gain * x_error, -0.55, 0.55))
        if abs(x_error) > 0.12:
            left, right = -turn, turn
        elif extent >= self._stop_bbox_fraction:
            left, right = 0.0, 0.0
        else:
            # Reduce speed near the apparent-size stopping threshold.
            speed_scale = float(
                np.clip((self._stop_bbox_fraction - extent) / 0.3, 0.2, 1.0)
            )
            forward = self._drive_speed * speed_scale
            left = float(np.clip(forward - turn, -0.7, 0.7))
            right = float(np.clip(forward + turn, -0.7, 0.7))

        # Keep the head angled toward the tabletop; object tracking itself is
        # performed with base yaw so the camera remains a stable sensor.
        tilt = float(np.clip(18.0, *self._spec.joint_by_name("neck_tilt").range_deg))
        physical = np.array(
            [
                left * self._spec.base.max_wheel_speed_rad_s,
                right * self._spec.base.max_wheel_speed_rad_s,
                0.0,
                tilt,
            ],
            dtype=np.float32,
        )
        return np.clip(self._action_space.normalize(physical), -1.0, 1.0)


__all__ = ["VisualServoingApproach"]
