"""Gymnasium environment for the `push_to(object, zone)` skill."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from interface.experiment_log import FailureReason
from interface.spec import RobotSpec
from sim.envs.base_env import BaseDeskEnv, make_vec_env
from sim.models.randomization import RandomizationConfig


class PushToEnv(BaseDeskEnv):
    """Push target object into the designated goal zone without dropping off the desk."""

    def __init__(
        self,
        spec: RobotSpec | None = None,
        randomization: str | Path | RandomizationConfig = "none",
        render_camera: bool = True,
        scenario: dict[str, Any] | None = None,
        max_steps: int | None = None,
    ) -> None:
        super().__init__(
            task_name="push_to",
            spec=spec,
            randomization=randomization,
            render_camera=render_camera,
            scenario=scenario,
            max_steps=max_steps,
            needs_goal_zone=True,
        )
        self._default_goal_radius_m = float(self._task_cfg["success"]["goal_radius_m"])
        self._prev_obj_to_goal_m = 0.0
        self._prev_robot_to_obj_m = 0.0

    def _compute_metrics(self, priv: dict[str, Any]) -> tuple[float, float, bool]:
        rx, ry = float(priv["robot_pos_xyz"][0]), float(priv["robot_pos_xyz"][1])
        obj_xyz = priv["objects"][self._active_object_id]
        ox, oy, oz = float(obj_xyz[0]), float(obj_xyz[1]), float(obj_xyz[2])

        goal_zone = priv["goal_zone"] or self._active_goal_zone
        assert goal_zone is not None
        gx, gy = goal_zone.pos_xy

        obj_to_goal_m = math.hypot(ox - gx, oy - gy)
        robot_to_obj_m = math.hypot(ox - rx, oy - ry)
        obj_on_table = oz >= self._active_desk.height_m - 0.05
        return obj_to_goal_m, robot_to_obj_m, obj_on_table

    def _on_episode_reset(self, priv: dict[str, Any]) -> None:
        obj_to_goal_m, robot_to_obj_m, _ = self._compute_metrics(priv)
        self._prev_obj_to_goal_m = obj_to_goal_m
        self._prev_robot_to_obj_m = robot_to_obj_m

    def _evaluate_step(
        self,
        priv: dict[str, Any],
    ) -> tuple[float, bool, bool, FailureReason | None, dict[str, Any]]:
        obj_to_goal_m, robot_to_obj_m, obj_on_table = self._compute_metrics(priv)
        robot_on_table = bool(priv["robot_on_table"])
        goal_zone = priv["goal_zone"] or self._active_goal_zone
        goal_radius = goal_zone.radius_m if goal_zone is not None else self._default_goal_radius_m

        goal_progress = self._prev_obj_to_goal_m - obj_to_goal_m
        approach_progress = self._prev_robot_to_obj_m - robot_to_obj_m
        self._prev_obj_to_goal_m = obj_to_goal_m
        self._prev_robot_to_obj_m = robot_to_obj_m
        reward = 3.0 * goal_progress + 0.5 * approach_progress - 0.01

        extra = {
            "object_to_goal_m": obj_to_goal_m,
            "robot_to_object_m": robot_to_obj_m,
            "object_on_table": obj_on_table,
        }

        if not robot_on_table or not obj_on_table:
            return reward - 10.0, True, False, FailureReason.FELL_OFF, extra

        if obj_to_goal_m <= goal_radius:
            return reward + 10.0, True, True, None, extra

        return reward, False, False, None, extra


__all__ = ["PushToEnv", "make_vec_env"]
