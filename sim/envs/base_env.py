"""Shared Gymnasium base environment and vectorized factory for desktop tasks."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import gymnasium as gym
import numpy as np
import yaml

from interface.experiment_log import FailureReason
from interface.sim_backend import SimRobotBackend
from interface.spec import RobotSpec, load_robot_spec
from interface.types import ActionChunk
from sim.models.randomization import RandomizationConfig, load_randomization_config
from sim.scenes.desk import DeskConfig, GoalZoneSpec, ObjectKind, TableObjectSpec

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_SPEC_PATH = _REPO_ROOT / "robot_spec.yaml"
_DEFAULT_TASKS_PATH = _REPO_ROOT / "configs" / "tasks" / "tasks.yaml"
_RAND_DIR = _REPO_ROOT / "configs" / "randomization"

_OBJECT_CATALOG: dict[str, tuple[ObjectKind, tuple[float, float, float, float]]] = {
    "block_blue": ("block", (0.15, 0.35, 0.88, 1.0)),
    "mug_red": ("mug", (0.85, 0.18, 0.18, 1.0)),
    "pen_black": ("pen", (0.12, 0.12, 0.14, 1.0)),
    "sticky_note_yellow": ("sticky_note", (0.95, 0.85, 0.22, 1.0)),
    "bottle_green": ("mug", (0.16, 0.65, 0.28, 1.0)),
    "can_silver": ("mug", (0.72, 0.74, 0.78, 1.0)),
    "cube_orange": ("block", (0.92, 0.48, 0.12, 1.0)),
    "eraser_white": ("sticky_note", (0.94, 0.94, 0.94, 1.0)),
}

_SEEN_OBJECT_IDS: tuple[str, ...] = (
    "block_blue",
    "mug_red",
    "pen_black",
    "sticky_note_yellow",
)

_TEXTURE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "default": (0.76, 0.60, 0.42, 1.0),
    "wood_oak": (0.76, 0.60, 0.42, 1.0),
    "matte_white": (0.90, 0.90, 0.89, 1.0),
    "desk_gray": (0.48, 0.50, 0.53, 1.0),
    "gray_slate": (0.48, 0.50, 0.53, 1.0),
    "dark_walnut": (0.36, 0.25, 0.17, 1.0),
    "wood_walnut_dark": (0.36, 0.25, 0.17, 1.0),
    "slate_blue": (0.32, 0.40, 0.52, 1.0),
    "patterned_grid": (0.64, 0.66, 0.69, 1.0),
}


def load_tasks_config(path: Path | str | None = None) -> dict[str, Any]:
    """Load frozen task definitions and thresholds from `configs/tasks/tasks.yaml`."""
    tasks_path = Path(path) if path is not None else _DEFAULT_TASKS_PATH
    raw = yaml.safe_load(tasks_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "tasks" not in raw:
        raise ValueError(f"Expected 'tasks' mapping in {tasks_path}")
    return raw


def object_spec_from_id(object_id: str, pos_xy: tuple[float, float]) -> TableObjectSpec:
    """Create a `TableObjectSpec` matching a seen/unseen catalog ID."""
    kind, rgba = _OBJECT_CATALOG.get(object_id, ("block", (0.80, 0.25, 0.25, 1.0)))
    return TableObjectSpec(id=object_id, kind=kind, pos_xy=pos_xy, rgba=rgba)


def desk_rgba_for_texture(texture_name: str | None) -> tuple[float, float, float, float]:
    if texture_name is None:
        return _TEXTURE_RGBA["default"]
    return _TEXTURE_RGBA.get(texture_name, _TEXTURE_RGBA["default"])


def _resolve_randomization(
    randomization: str | Path | RandomizationConfig,
) -> RandomizationConfig:
    if isinstance(randomization, RandomizationConfig):
        return randomization
    if isinstance(randomization, str):
        direct = _RAND_DIR / f"{randomization}.yaml"
        if direct.exists():
            return load_randomization_config(direct)
        ablation = _RAND_DIR / "ablations" / f"{randomization}.yaml"
        if ablation.exists():
            return load_randomization_config(ablation)
    return load_randomization_config(randomization)


class BaseDeskEnv(gym.Env):
    """Base Gymnasium environment wrapping `SimRobotBackend` for desktop tasks."""

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        task_name: Literal["approach", "push_to"],
        spec: RobotSpec | None = None,
        randomization: str | Path | RandomizationConfig = "none",
        render_camera: bool = True,
        scenario: dict[str, Any] | None = None,
        max_steps: int | None = None,
        needs_goal_zone: bool = False,
    ) -> None:
        super().__init__()
        self._task_name = task_name
        self._spec = spec if spec is not None else load_robot_spec(_DEFAULT_SPEC_PATH)
        self._tasks_cfg = load_tasks_config()
        self._task_cfg: dict[str, Any] = self._tasks_cfg["tasks"][task_name]
        self._table_cfg: dict[str, Any] = self._tasks_cfg["table_default_m"]
        self._rand_cfg = _resolve_randomization(randomization)
        self._render_camera = render_camera
        self._default_scenario = scenario
        self._needs_goal_zone = needs_goal_zone

        timeout_s = float(self._task_cfg["timeout_s"])
        computed_steps = max(1, int(round(timeout_s * float(self._spec.control.policy_hz))))
        self._max_steps = max_steps if max_steps is not None else computed_steps

        h, w = self._spec.sensors.head_camera.resolution
        self.observation_space = gym.spaces.Dict(
            {
                "image": gym.spaces.Box(low=0, high=255, shape=(h, w, 3), dtype=np.uint8),
                "state": gym.spaces.Box(
                    low=-np.inf,
                    high=np.inf,
                    shape=(8,),
                    dtype=np.float32,
                ),
            }
        )
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)

        self._backend = SimRobotBackend(
            self._spec,
            randomization_cfg=self._rand_cfg,
            render_camera=self._render_camera,
        )

        self._step_count = 0
        self._active_object_id = _SEEN_OBJECT_IDS[0]
        self._active_desk = DeskConfig(
            length_x_m=float(self._table_cfg["length_x"]),
            width_y_m=float(self._table_cfg["width_y"]),
        )
        self._active_goal_zone: GoalZoneSpec | None = None
        self._scenario_id: str | None = None
        self._last_obs_image = np.zeros((h, w, 3), dtype=np.uint8)

    def _sample_random_layout(
        self,
    ) -> tuple[
        DeskConfig,
        list[TableObjectSpec],
        GoalZoneSpec | None,
        tuple[float, float],
        float,
    ]:
        desk = DeskConfig(
            length_x_m=float(self._table_cfg["length_x"]),
            width_y_m=float(self._table_cfg["width_y"]),
        )
        margin = float(self._table_cfg["safe_margin_m"])
        x_lim = max(0.05, 0.5 * desk.length_x_m - margin)
        y_lim = max(0.05, 0.5 * desk.width_y_m - margin)

        obj_id = str(self.np_random.choice(_SEEN_OBJECT_IDS))
        robot_xy = (-0.18, 0.0)
        robot_yaw_deg = float(self.np_random.uniform(-180.0, 180.0))
        obj_xy = (0.04, 0.0)
        goal_xy = (0.22, 0.0)

        for _ in range(200):
            rx = float(self.np_random.uniform(-x_lim, x_lim))
            ry = float(self.np_random.uniform(-y_lim, y_lim))
            ox = float(self.np_random.uniform(-x_lim, x_lim))
            oy = float(self.np_random.uniform(-y_lim, y_lim))
            if math.hypot(rx - ox, ry - oy) < 0.14:
                continue
            if self._needs_goal_zone:
                gx = float(self.np_random.uniform(-x_lim, x_lim))
                gy = float(self.np_random.uniform(-y_lim, y_lim))
                if math.hypot(ox - gx, oy - gy) < 0.12 or math.hypot(rx - gx, ry - gy) < 0.10:
                    continue
                goal_xy = (gx, gy)
            robot_xy = (rx, ry)
            obj_xy = (ox, oy)
            break

        goal_zone = None
        if self._needs_goal_zone:
            goal_radius = float(self._task_cfg["success"]["goal_radius_m"])
            goal_zone = GoalZoneSpec(pos_xy=goal_xy, radius_m=goal_radius)

        return (
            desk,
            [object_spec_from_id(obj_id, obj_xy)],
            goal_zone,
            robot_xy,
            robot_yaw_deg,
        )

    def _layout_from_scenario(
        self,
        scenario: dict[str, Any],
    ) -> tuple[
        DeskConfig,
        list[TableObjectSpec],
        GoalZoneSpec | None,
        tuple[float, float],
        float,
    ]:
        desk = DeskConfig(
            length_x_m=float(self._table_cfg["length_x"]),
            width_y_m=float(self._table_cfg["width_y"]),
            rgba=desk_rgba_for_texture(scenario.get("table_texture")),
        )
        r_start = scenario["robot_start"]
        robot_xy = (float(r_start["x"]), float(r_start["y"]))
        robot_yaw_deg = float(r_start["yaw_deg"])

        obj_id = str(scenario["object_id"])
        o_pos = scenario["object_pos"]
        obj_spec = object_spec_from_id(obj_id, (float(o_pos["x"]), float(o_pos["y"])))

        goal_zone: GoalZoneSpec | None = None
        if "goal_zone" in scenario and scenario["goal_zone"] is not None:
            gz = scenario["goal_zone"]
            goal_zone = GoalZoneSpec(
                pos_xy=(float(gz["x"]), float(gz["y"])),
                radius_m=float(gz.get("radius_m", 0.04)),
            )
        elif self._needs_goal_zone:
            goal_radius = float(self._task_cfg["success"]["goal_radius_m"])
            goal_zone = GoalZoneSpec(pos_xy=(0.24, 0.0), radius_m=goal_radius)

        return desk, [obj_spec], goal_zone, robot_xy, robot_yaw_deg

    def _on_episode_reset(self, priv: dict[str, Any]) -> None:
        """Hook for subclasses to initialize per-episode distance trackers."""

    def _evaluate_step(
        self,
        priv: dict[str, Any],
    ) -> tuple[float, bool, bool, FailureReason | None, dict[str, Any]]:
        """Return `(reward, terminated, success, failure_reason, extra_info)`."""
        raise NotImplementedError

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed)
        scenario = (options or {}).get("scenario") or self._default_scenario

        if scenario is not None:
            desk, objects, goal_zone, robot_xy, robot_yaw = self._layout_from_scenario(scenario)
            self._scenario_id = str(scenario.get("id", "custom"))
        else:
            desk, objects, goal_zone, robot_xy, robot_yaw = self._sample_random_layout()
            self._scenario_id = None

        self._step_count = 0
        self._active_desk = desk
        self._active_object_id = objects[0].id
        self._active_goal_zone = goal_zone

        backend_seed = int(self.np_random.integers(0, 2**31 - 1))
        obs = self._backend.reset(
            seed=backend_seed,
            desk=desk,
            objects=objects,
            goal_zone=goal_zone,
            robot_start_xy=robot_xy,
            robot_start_yaw_deg=robot_yaw,
            preserve_appearance=(scenario is not None),
        )
        priv = self._backend.get_privileged_state()
        self._on_episode_reset(priv)

        self._last_obs_image = obs.image.copy()
        obs_dict = {
            "image": obs.image,
            "state": obs.to_proprio_vector(),
        }
        info = {
            "privileged": priv,
            "scenario_id": self._scenario_id,
            "success": False,
            "failure_reason": None,
            "step_count": 0,
        }
        return obs_dict, info

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        arr = np.asarray(action, dtype=np.float32)
        if arr.shape != (4,):
            raise ValueError(f"Expected action shape (4,), got {arr.shape}")
        clipped = np.clip(arr, -1.0, 1.0).astype(np.float32, copy=False)

        chunk = ActionChunk(
            actions=clipped.reshape(1, 4),
            hz=float(self._spec.control.policy_hz),
        )
        self._backend.send_action_chunk(chunk)
        obs = self._backend.get_observation()
        priv = self._backend.get_privileged_state()

        self._step_count += 1
        reward, terminated, success, failure_reason, extra = self._evaluate_step(priv)

        truncated = False
        if not terminated and self._step_count >= self._max_steps:
            truncated = True
            if failure_reason is None:
                failure_reason = FailureReason.TIMEOUT

        self._last_obs_image = obs.image.copy()
        obs_dict = {
            "image": obs.image,
            "state": obs.to_proprio_vector(),
        }
        info = {
            "privileged": priv,
            "scenario_id": self._scenario_id,
            "success": success,
            "failure_reason": failure_reason,
            "step_count": self._step_count,
            **extra,
        }
        return obs_dict, float(reward), bool(terminated), bool(truncated), info

    def render(self) -> np.ndarray:
        return self._last_obs_image.copy()

    def close(self) -> None:
        self._backend.close()


def _build_env_instance(
    task: Literal["approach", "push_to"],
    randomization: str,
    render_camera: bool,
) -> gym.Env:
    from sim.envs.approach_env import ApproachEnv
    from sim.envs.push_to_env import PushToEnv

    if task == "approach":
        return ApproachEnv(randomization=randomization, render_camera=render_camera)
    if task == "push_to":
        return PushToEnv(randomization=randomization, render_camera=render_camera)
    raise ValueError(f"Unknown task '{task}'; expected 'approach' or 'push_to'")


def _make_env_thunk(
    task: Literal["approach", "push_to"],
    randomization: str,
    render_camera: bool,
) -> Callable[[], gym.Env]:
    def _thunk() -> gym.Env:
        return _build_env_instance(
            task=task,
            randomization=randomization,
            render_camera=render_camera,
        )

    return _thunk


def make_vec_env(
    task: Literal["approach", "push_to"],
    num_envs: int,
    randomization: str = "none",
    render_camera: bool = False,
    async_mode: bool = False,
) -> gym.vector.VectorEnv:
    """Create a vectorized Gymnasium `SyncVectorEnv` or `AsyncVectorEnv` for `task`."""
    if num_envs < 1:
        raise ValueError(f"num_envs must be >= 1, got {num_envs}")
    fns = [_make_env_thunk(task, randomization, render_camera) for _ in range(num_envs)]
    if async_mode:
        return gym.vector.AsyncVectorEnv(fns)
    return gym.vector.SyncVectorEnv(fns)
