"""MuJoCo-backed SimRobotBackend adhering strictly to RobotInterface."""

from __future__ import annotations

import math
import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

if sys.platform.startswith("linux") and (
    not os.environ.get("DISPLAY")
    or (os.environ.get("WAYLAND_DISPLAY") and not os.environ.get("XDG_RUNTIME_DIR"))
):
    os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

from interface.robot_interface import RobotInterface
from interface.spec import RobotSpec
from interface.types import ActionChunk, ActionSpace, Observation
from motion.reflex.safety_reflex import ReflexFlags, SafetyReflex
from sim.mjcf.builder import MJCF_JOINT_NAMES, TOF_SENSOR_NAMES
from sim.models.actuation import ActuationModel
from sim.models.latency import LatencyQueue, delay_steps_from_ms
from sim.models.randomization import (
    ActuationRandomizationConfig,
    CameraRandomizationConfig,
    ColorJitterConfig,
    DomainRandomizer,
    EpisodeRandomization,
    LightingRandomizationConfig,
    PhysicsRandomizationConfig,
    RandomizationConfig,
    SensorsRandomizationConfig,
    TexturesRandomizationConfig,
    load_randomization_config,
)
from sim.models.sensors import SensorNoiseModel
from sim.scenes.desk import (
    DeskConfig,
    GoalZoneSpec,
    TableObjectSpec,
    build_desk_scene_mjcf,
    parse_tof_readings,
    sample_object_rgba,
    sample_table_rgba,
)


def _kelvin_to_raw_rgb(temp_k: float) -> np.ndarray:
    """Approximate blackbody RGB in [0, 1] using Tanner Helland's algorithm."""
    t = float(np.clip(temp_k, 1000.0, 40000.0)) / 100.0
    if t <= 66.0:
        r = 255.0
        g = 99.4708025861 * math.log(t) - 161.1195681661
        b = 0.0 if t <= 19.0 else 138.5177312231 * math.log(t - 10.0) - 305.0447927307
    else:
        r = 329.698727446 * ((t - 60.0) ** -0.1332047592)
        g = 288.1221695283 * ((t - 60.0) ** -0.0755148492)
        b = 255.0
    return np.clip(np.array([r, g, b], dtype=np.float64) / 255.0, 1e-3, 1.0)


def kelvin_to_rgb_tint(temp_k: float) -> np.ndarray:
    """Convert color temperature in Kelvin to a luminance-normalized RGB tint relative to 5500 K."""
    raw = _kelvin_to_raw_rgb(temp_k)
    ref = _kelvin_to_raw_rgb(5500.0)
    tint = raw / ref
    luma = 0.299 * float(tint[0]) + 0.587 * float(tint[1]) + 0.114 * float(tint[2])
    if luma > 0.0:
        tint = tint / luma
    return tint


def _default_none_randomization_config() -> RandomizationConfig:
    return RandomizationConfig(
        preset="none",
        camera=CameraRandomizationConfig(
            noise_std=(0.0, 0.0),
            blur_kernel=(0, 0),
            color_jitter=ColorJitterConfig(brightness=0.0, contrast=0.0, saturation=0.0, hue=0.0),
            exposure_shift=(0.0, 0.0),
            distortion=(0.0, 0.0),
        ),
        lighting=LightingRandomizationConfig(
            intensity=(1.0, 1.0),
            direction_jitter_deg=0.0,
            color_temp_k=(5500.0, 5500.0),
        ),
        textures=TexturesRandomizationConfig(table="default", objects="default"),
        physics=PhysicsRandomizationConfig(
            wheel_friction=(1.0, 1.0),
            object_friction=(0.6, 0.6),
            object_mass_scale=(1.0, 1.0),
            robot_mass_scale=(1.0, 1.0),
        ),
        actuation=ActuationRandomizationConfig(
            servo_backlash_deg=(0.0, 0.0),
            servo_speed_scale=(1.0, 1.0),
            wheel_motor_gain=(1.0, 1.0),
        ),
        latency_ms=(0.0, 0.0),
        sensors=SensorsRandomizationConfig(tof_noise_std_m=(0.0, 0.0), tof_dropout_prob=(0.0, 0.0)),
    )


class SimRobotBackend(RobotInterface):
    """MuJoCo physics simulation backend executing `RobotInterface` at 50 Hz."""

    def __init__(
        self,
        spec: RobotSpec,
        desk: DeskConfig | None = None,
        objects: list[TableObjectSpec] | None = None,
        goal_zone: GoalZoneSpec | None = None,
        randomization_cfg: RandomizationConfig | Path | str | None = None,
        render_camera: bool = True,
        enable_models: bool = True,
    ) -> None:
        self._spec = spec
        self._action_space = ActionSpace(spec)
        self._default_desk = desk or DeskConfig()
        self._default_objects = list(objects) if objects is not None else []
        self._default_goal_zone = goal_zone
        self._render_camera = render_camera
        self._enable_models = enable_models

        if randomization_cfg is None:
            self._rand_cfg = _default_none_randomization_config()
        elif isinstance(randomization_cfg, RandomizationConfig):
            self._rand_cfg = randomization_cfg
        else:
            self._rand_cfg = load_randomization_config(randomization_cfg)

        self._randomizer = DomainRandomizer(self._rand_cfg)
        self._rng = np.random.default_rng(0)

        self._active_desk = self._default_desk
        self._active_objects: list[TableObjectSpec] = list(self._default_objects)
        self._active_goal_zone = self._default_goal_zone

        self._model: mujoco.MjModel | None = None
        self._data: mujoco.MjData | None = None
        self._renderer: mujoco.Renderer | None = None

        self._reflex = SafetyReflex(spec)
        self._episode_dr: EpisodeRandomization = self._randomizer.sample(self._rng)
        self._actuation = ActuationModel(spec, self._episode_dr, enabled=enable_models)
        self._latency_queue = LatencyQueue(delay_steps=0, enabled=enable_models)
        self._sensor_noise = SensorNoiseModel(spec, self._episode_dr, enabled=enable_models)

        self._estop_active = False
        self._timestamp_s = 0.0
        self._reflex_trigger_count = 0
        self._last_reflex_flags = ReflexFlags.NONE
        self._stub_edge_override: np.ndarray | None = None
        self._arm_target_deg = np.zeros(2, dtype=np.float32)

        h, w = spec.sensors.head_camera.resolution
        self._image = np.zeros((h, w, 3), dtype=np.uint8)

        self._base_body_id = -1
        self._object_body_ids: dict[str, int] = {}
        self._joint_qpos_adr: dict[str, int] = {}
        self._joint_dof_adr: dict[str, int] = {}
        self._actuator_ids: dict[str, int] = {}
        self._tof_sensor_adrs: list[int] = []

        self._setup_scene(
            seed=0,
            desk=self._default_desk,
            objects=self._default_objects,
            goal_zone=self._default_goal_zone,
            robot_start_xy=(-0.18, 0.0),
            robot_start_yaw_deg=0.0,
            render=False,
            preserve_appearance=False,
        )

    def _close_renderer(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def _cache_model_ids(self, model: mujoco.MjModel, objects: list[TableObjectSpec]) -> None:
        self._base_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot_base")
        self._object_body_ids = {
            obj.id: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"obj_{obj.id}")
            for obj in objects
        }
        self._joint_qpos_adr = {}
        self._joint_dof_adr = {}
        for jname in MJCF_JOINT_NAMES:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            self._joint_qpos_adr[jname] = int(model.jnt_qposadr[jid])
            self._joint_dof_adr[jname] = int(model.jnt_dofadr[jid])

        self._actuator_ids = {}
        for jname in MJCF_JOINT_NAMES:
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{jname}")
            self._actuator_ids[jname] = int(aid)

        self._tof_sensor_adrs = []
        for sname in TOF_SENSOR_NAMES:
            sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, sname)
            self._tof_sensor_adrs.append(int(model.sensor_adr[sid]))

    def _setup_scene(
        self,
        seed: int | None,
        desk: DeskConfig,
        objects: list[TableObjectSpec],
        goal_zone: GoalZoneSpec | None,
        robot_start_xy: tuple[float, float],
        robot_start_yaw_deg: float,
        render: bool,
        preserve_appearance: bool = False,
    ) -> None:
        self._close_renderer()
        self._rng = np.random.default_rng(seed)
        self._estop_active = False
        self._timestamp_s = 0.0
        self._reflex_trigger_count = 0
        self._last_reflex_flags = ReflexFlags.NONE
        self._stub_edge_override = None
        self._arm_target_deg = np.zeros(2, dtype=np.float32)

        self._active_desk = desk
        self._active_objects = list(objects)
        self._active_goal_zone = goal_zone

        dr = self._randomizer.sample(self._rng)
        self._episode_dr = dr

        eff_spec = self._spec
        eff_desk = desk
        eff_objects = list(objects)
        if self._enable_models:
            if dr.robot_mass_scale != 1.0:
                new_body = eff_spec.body.model_copy(
                    update={"mass_kg": eff_spec.body.mass_kg * dr.robot_mass_scale}
                )
                eff_spec = eff_spec.model_copy(update={"body": new_body})
            if dr.wheel_friction != 1.0:
                new_base = eff_spec.base.model_copy(
                    update={"wheel_friction": eff_spec.base.wheel_friction * dr.wheel_friction}
                )
                eff_spec = eff_spec.model_copy(update={"base": new_base})
                eff_desk = replace(desk, friction=desk.friction * dr.wheel_friction)
            if dr.preset != "none":
                eff_objects = [
                    replace(
                        obj,
                        mass_kg=obj.mass_kg * dr.object_mass_scale,
                        friction=dr.object_friction,
                    )
                    for obj in objects
                ]
            if not preserve_appearance:
                if dr.table_texture_pool != "default":
                    eff_desk = replace(
                        eff_desk,
                        rgba=sample_table_rgba(dr.table_texture_pool, eff_desk.rgba, self._rng),
                    )
                if dr.objects_texture_pool != "default":
                    eff_objects = [
                        replace(
                            obj,
                            rgba=sample_object_rgba(dr.objects_texture_pool, obj.rgba, self._rng),
                        )
                        for obj in eff_objects
                    ]

        xml = build_desk_scene_mjcf(
            eff_spec,
            desk=eff_desk,
            objects=eff_objects,
            goal_zone=goal_zone,
            robot_start_xy=robot_start_xy,
            robot_start_yaw_deg=robot_start_yaw_deg,
        )
        model = mujoco.MjModel.from_xml_string(xml)
        if self._enable_models and model.nlight > 0:
            if dr.light_intensity != 1.0 or dr.light_color_temp_k != 5500.0:
                tint = kelvin_to_rgb_tint(dr.light_color_temp_k)
                model.light_diffuse[0] = np.clip(
                    model.light_diffuse[0] * dr.light_intensity * tint, 0.1, 2.0
                )
            if dr.light_dir_jitter_deg != 0.0:
                jitter_rad = math.radians(dr.light_dir_jitter_deg)
                c, s = math.cos(jitter_rad), math.sin(jitter_rad)
                dx, dy, dz = model.light_dir[0]
                model.light_dir[0] = np.array(
                    [c * dx - s * dy, s * dx + c * dy, dz], dtype=np.float64
                )

        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

        # Let wheels and objects settle cleanly onto the table surface.
        for _ in range(25):
            mujoco.mj_step(model, data)

        self._model = model
        self._data = data
        self._cache_model_ids(model, eff_objects)

        self._reflex = SafetyReflex(self._spec)
        self._reflex.reset(now_ms=0)
        self._actuation = ActuationModel(self._spec, dr, enabled=self._enable_models)
        self._actuation.reset(self._read_neck_angles_deg())
        delay_steps = delay_steps_from_ms(dr.latency_ms, self._spec.control.mcu_loop_hz)
        self._latency_queue = LatencyQueue(delay_steps=delay_steps, enabled=self._enable_models)
        self._sensor_noise = SensorNoiseModel(self._spec, dr, enabled=self._enable_models)

        if render:
            self._image = self._render_head_image()
        else:
            h, w = self._spec.sensors.head_camera.resolution
            self._image = np.zeros((h, w, 3), dtype=np.uint8)

    def _render_head_image(self) -> np.ndarray:
        h, w = self._spec.sensors.head_camera.resolution
        if not self._render_camera or self._model is None or self._data is None:
            return np.zeros((h, w, 3), dtype=np.uint8)

        if self._renderer is None:
            self._renderer = mujoco.Renderer(self._model, height=h, width=w)
        self._renderer.update_scene(self._data, camera="head_camera")
        rgb = self._renderer.render()
        return self._sensor_noise.apply_camera(rgb, self._rng)

    def _read_neck_angles_deg(self) -> np.ndarray:
        assert self._data is not None
        pan_rad = float(self._data.qpos[self._joint_qpos_adr["neck_pan"]])
        tilt_rad = float(self._data.qpos[self._joint_qpos_adr["neck_tilt"]])
        return np.array([math.degrees(pan_rad), math.degrees(tilt_rad)], dtype=np.float32)

    def _read_arm_angles_deg(self) -> np.ndarray:
        assert self._data is not None
        sh_rad = float(self._data.qpos[self._joint_qpos_adr["arm_shoulder"]])
        el_rad = float(self._data.qpos[self._joint_qpos_adr["arm_elbow"]])
        return np.array([math.degrees(sh_rad), math.degrees(el_rad)], dtype=np.float32)

    def _read_wheel_velocities_rad_s(self) -> np.ndarray:
        assert self._data is not None
        fl = float(self._data.qvel[self._joint_dof_adr["wheel_fl"]])
        rl = float(self._data.qvel[self._joint_dof_adr["wheel_rl"]])
        fr = float(self._data.qvel[self._joint_dof_adr["wheel_fr"]])
        rr = float(self._data.qvel[self._joint_dof_adr["wheel_rr"]])
        left = 0.5 * (fl + rl)
        right = 0.5 * (fr + rr)
        vel = np.array([left, right], dtype=np.float32)
        if self._estop_active or bool(
            self._last_reflex_flags
            & (ReflexFlags.FRONT_EDGE | ReflexFlags.REAR_EDGE | ReflexFlags.SENSOR_FAULT)
        ):
            vel = np.where(np.abs(vel) < 1e-2, 0.0, vel).astype(np.float32)
        return vel

    def _read_tof_distances_m(self, apply_noise: bool = True) -> np.ndarray:
        if self._stub_edge_override is not None:
            return self._stub_edge_override.copy()
        assert self._data is not None
        raw = np.array(
            [self._data.sensordata[adr] for adr in self._tof_sensor_adrs],
            dtype=np.float32,
        )
        parsed = parse_tof_readings(raw, self._spec)
        if apply_noise:
            return self._sensor_noise.apply_tof(parsed, self._rng)
        return parsed

    def set_stub_edge_distances(self, distances_m: np.ndarray) -> None:
        """Test helper to inject synthetic 4-corner ToF readings (FL, FR, RL, RR)."""
        arr = np.asarray(distances_m, dtype=np.float32)
        if arr.shape != (4,):
            raise ValueError(f"Expected 4 edge distances, got {arr.shape}")
        self._stub_edge_override = arr.copy()

    def set_arm_gesture_deg(self, shoulder_deg: float, elbow_deg: float) -> None:
        """Set target mini-arm joint angles in degrees (scripted gestures only, outside policy)."""
        sh = self._spec.joint_by_name("arm_shoulder")
        el = self._spec.joint_by_name("arm_elbow")
        self._arm_target_deg = np.array(
            [
                float(np.clip(shoulder_deg, sh.range_deg[0], sh.range_deg[1])),
                float(np.clip(elbow_deg, el.range_deg[0], el.range_deg[1])),
            ],
            dtype=np.float32,
        )

    def get_observation(self) -> Observation:
        obs = Observation(
            image=self._image.copy(),
            neck_angles_deg=self._read_neck_angles_deg(),
            arm_angles_deg=self._read_arm_angles_deg(),
            wheel_velocities_rad_s=self._read_wheel_velocities_rad_s(),
            edge_distances_m=self._read_tof_distances_m(apply_noise=True),
            timestamp_s=self._timestamp_s,
            imu=None,
        )
        obs.validate(self._spec)
        return obs

    def send_action_chunk(self, chunk: ActionChunk) -> None:
        chunk.validate(self._spec)
        assert self._model is not None and self._data is not None

        physical = self._action_space.denormalize(chunk.actions)
        mcu_hz = float(self._spec.control.mcu_loop_hz)
        mcu_dt = 1.0 / mcu_hz
        n_substeps = max(1, int(round(mcu_dt / float(self._model.opt.timestep))))
        total_ticks = max(1, int(round((len(chunk.actions) / chunk.hz) * mcu_hz)))
        t_len = len(physical)

        for tick in range(total_ticks):
            now_ms = int(round(self._timestamp_s * 1000.0))
            self._reflex.feed_command(now_ms)

            if t_len == 1 or total_ticks == 1:
                cmd = physical[0]
            else:
                pos = tick * (t_len - 1) / (total_ticks - 1)
                lo = int(math.floor(pos))
                hi = min(t_len - 1, lo + 1)
                alpha = pos - lo
                cmd = (1.0 - alpha) * physical[lo] + alpha * physical[hi]

            delayed = self._latency_queue.push_and_pop(cmd)
            tof = self._read_tof_distances_m(apply_noise=True)
            curr_neck = self._read_neck_angles_deg()

            reflex_res = self._reflex.filter(
                target_wheels_rad_s=delayed[:2],
                target_neck_deg=delayed[2:4],
                current_neck_deg=curr_neck,
                edge_distances_m=tof,
                dt_s=mcu_dt,
                now_ms=now_ms,
            )
            if reflex_res.triggered:
                self._reflex_trigger_count += 1
            self._last_reflex_flags = reflex_res.flags

            wheels_cmd, neck_cmd_deg = self._actuation.step(
                reflex_res.wheel_rad_s,
                reflex_res.neck_deg,
                dt_s=mcu_dt,
            )

            self._data.ctrl[self._actuator_ids["wheel_fl"]] = float(wheels_cmd[0])
            self._data.ctrl[self._actuator_ids["wheel_rl"]] = float(wheels_cmd[0])
            self._data.ctrl[self._actuator_ids["wheel_fr"]] = float(wheels_cmd[1])
            self._data.ctrl[self._actuator_ids["wheel_rr"]] = float(wheels_cmd[1])
            self._data.ctrl[self._actuator_ids["neck_pan"]] = math.radians(float(neck_cmd_deg[0]))
            self._data.ctrl[self._actuator_ids["neck_tilt"]] = math.radians(float(neck_cmd_deg[1]))
            self._data.ctrl[self._actuator_ids["arm_shoulder"]] = math.radians(
                float(self._arm_target_deg[0])
            )
            self._data.ctrl[self._actuator_ids["arm_elbow"]] = math.radians(
                float(self._arm_target_deg[1])
            )

            for _ in range(n_substeps):
                mujoco.mj_step(self._model, self._data)

            if self._estop_active or np.allclose(wheels_cmd, 0.0):
                for wname in ("wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr"):
                    dof_adr = self._joint_dof_adr[wname]
                    if abs(self._data.qvel[dof_adr]) < 0.05:
                        self._data.qvel[dof_adr] = 0.0

            self._timestamp_s += mcu_dt

        self._image = self._render_head_image()

    def emergency_stop(self) -> None:
        self._estop_active = True
        self._reflex.trigger_estop()
        if self._data is not None:
            for wname in ("wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr"):
                self._data.ctrl[self._actuator_ids[wname]] = 0.0
                self._data.qvel[self._joint_dof_adr[wname]] = 0.0

    def reset(
        self,
        seed: int | None = None,
        *,
        desk: DeskConfig | None = None,
        objects: list[TableObjectSpec] | None = None,
        goal_zone: GoalZoneSpec | None = None,
        robot_start_xy: tuple[float, float] = (-0.18, 0.0),
        robot_start_yaw_deg: float = 0.0,
        preserve_appearance: bool = False,
    ) -> Observation:
        self._setup_scene(
            seed=seed,
            desk=desk if desk is not None else self._default_desk,
            objects=list(objects) if objects is not None else list(self._default_objects),
            goal_zone=goal_zone if goal_zone is not None else self._default_goal_zone,
            robot_start_xy=robot_start_xy,
            robot_start_yaw_deg=robot_start_yaw_deg,
            render=self._render_camera,
            preserve_appearance=preserve_appearance,
        )
        return self.get_observation()

    def get_privileged_state(self) -> dict[str, Any]:
        """Return ground-truth simulation state for envs/experts (never exposed in Observation)."""
        assert self._model is not None and self._data is not None
        pos = self._data.xpos[self._base_body_id].copy()
        quat = self._data.xquat[self._base_body_id].copy()
        rot = self._data.xmat[self._base_body_id].reshape(3, 3)
        yaw_deg = math.degrees(math.atan2(float(rot[1, 0]), float(rot[0, 0])))
        up_z = float(rot[2, 2])
        robot_tipped = up_z < 0.7
        robot_on_table = bool(pos[2] >= self._active_desk.height_m - 0.02 and not robot_tipped)

        objects_state = {
            obj_id: self._data.xpos[body_id].copy()
            for obj_id, body_id in self._object_body_ids.items()
        }
        torques = {
            jname: float(self._data.actuator_force[aid])
            for jname, aid in self._actuator_ids.items()
        }

        return {
            "robot_pos_xyz": pos,
            "robot_quat_wxyz": quat,
            "robot_yaw_deg": yaw_deg,
            "robot_on_table": robot_on_table,
            "robot_tipped": robot_tipped,
            "objects": objects_state,
            "goal_zone": self._active_goal_zone,
            "reflex_trigger_count": self._reflex_trigger_count,
            "last_reflex_flags": self._last_reflex_flags,
            "joint_torques_nm": torques,
            "episode_randomization": self._episode_dr,
        }

    def spec(self) -> RobotSpec:
        return self._spec

    def close(self) -> None:
        self.emergency_stop()
        self._close_renderer()
