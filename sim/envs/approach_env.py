"""Gymnasium environment for the `approach(object)` skill."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from interface.experiment_log import FailureReason
from interface.spec import RobotSpec
from sim.envs.base_env import BaseDeskEnv, make_vec_env
from sim.models.randomization import RandomizationConfig


def _wrapped_heading_error_deg(
    robot_xy: tuple[float, float],
    robot_yaw_deg: float,
    target_xy: tuple[float, float],
) -> float:
    desired_deg = math.degrees(math.atan2(target_xy[1] - robot_xy[1], target_xy[0] - robot_xy[0]))
    err = (desired_deg - robot_yaw_deg + 180.0) % 360.0 - 180.0
    return abs(err)


class ApproachEnv(BaseDeskEnv):
    """Approach target object until within distance and heading thresholds."""

    def __init__(
        self,
        spec: RobotSpec | None = None,
        randomization: str | Path | RandomizationConfig = "none",
        render_camera: bool = True,
        scenario: dict[str, Any] | None = None,
        max_steps: int | None = None,
    ) -> None:
        super().__init__(
            task_name="approach",
            spec=spec,
            randomization=randomization,
            render_camera=render_camera,
            scenario=scenario,
            max_steps=max_steps,
            needs_goal_zone=False,
        )
        success_cfg = self._task_cfg["success"]
        self._max_distance_m = float(success_cfg["max_distance_m"])
        self._max_heading_err_deg = float(success_cfg["max_heading_err_deg"])
        self._prev_dist_m = 0.0

    def _compute_metrics(self, priv: dict[str, Any]) -> tuple[float, float, bool]:
        rx, ry = float(priv["robot_pos_xyz"][0]), float(priv["robot_pos_xyz"][1])
        obj_xyz = priv["objects"][self._active_object_id]
        ox, oy, oz = float(obj_xyz[0]), float(obj_xyz[1]), float(obj_xyz[2])
        dist_m = math.hypot(ox - rx, oy - ry)
        heading_err_deg = _wrapped_heading_error_deg(
            (rx, ry),
            float(priv["robot_yaw_deg"]),
            (ox, oy),
        )
        obj_on_table = oz >= self._active_desk.height_m - 0.05
        return dist_m, heading_err_deg, obj_on_table

    def _on_episode_reset(self, priv: dict[str, Any]) -> None:
        dist_m, _, _ = self._compute_metrics(priv)
        self._prev_dist_m = dist_m

    def _evaluate_step(
        self,
        priv: dict[str, Any],
    ) -> tuple[float, bool, bool, FailureReason | None, dict[str, Any]]:
        dist_m, heading_err_deg, obj_on_table = self._compute_metrics(priv)
        robot_on_table = bool(priv["robot_on_table"])

        progress = self._prev_dist_m - dist_m
        self._prev_dist_m = dist_m
        heading_bonus = 0.02 * (1.0 - heading_err_deg / 180.0)
        reward = 2.0 * progress + heading_bonus - 0.01

        extra = {
            "distance_m": dist_m,
            "heading_err_deg": heading_err_deg,
            "object_on_table": obj_on_table,
        }

        if not robot_on_table or not obj_on_table:
            return reward - 10.0, True, False, FailureReason.FELL_OFF, extra

        if dist_m <= self._max_distance_m and heading_err_deg <= self._max_heading_err_deg:
            return reward + 10.0, True, True, None, extra

        return reward, False, False, None, extra


__all__ = ["ApproachEnv", "make_vec_env"]
