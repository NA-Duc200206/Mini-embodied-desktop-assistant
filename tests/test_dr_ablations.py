"""Tests for Q2 leave-one-out DR presets and wired texture/lighting/camera randomization."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from interface.sim_backend import SimRobotBackend, kelvin_to_rgb_tint
from interface.spec import load_robot_spec
from sim.envs.base_env import _resolve_randomization
from sim.models.randomization import (
    DomainRandomizer,
    EpisodeRandomization,
    load_randomization_config,
)
from sim.models.sensors import SensorNoiseModel
from sim.scenes.desk import DeskConfig, TableObjectSpec

ROOT = Path(__file__).resolve().parent.parent
RAND_DIR = ROOT / "configs" / "randomization"
ABLATIONS_DIR = RAND_DIR / "ablations"

ABLATION_GROUP_MAP: dict[str, str] = {
    "no_camera": "camera",
    "no_lighting": "lighting",
    "no_textures": "textures",
    "no_physics": "physics",
    "no_actuation": "actuation",
    "no_latency": "latency_ms",
    "no_tof_noise": "sensors",
}
DR_GROUPS: tuple[str, ...] = tuple(ABLATION_GROUP_MAP.values())


def test_ablation_presets_are_valid_leave_one_out_from_full() -> None:
    full_cfg = load_randomization_config(RAND_DIR / "full.yaml")
    none_cfg = load_randomization_config(RAND_DIR / "none.yaml")

    found_stems = sorted(p.stem for p in ABLATIONS_DIR.glob("*.yaml"))
    assert found_stems == sorted(ABLATION_GROUP_MAP.keys())

    for stem, disabled_group in ABLATION_GROUP_MAP.items():
        cfg_path = ABLATIONS_DIR / f"{stem}.yaml"
        cfg = load_randomization_config(cfg_path)
        assert cfg.preset == stem
        assert _resolve_randomization(stem) == cfg

        for group in DR_GROUPS:
            val = getattr(cfg, group)
            full_val = getattr(full_cfg, group)
            none_val = getattr(none_cfg, group)
            if group == disabled_group:
                assert val == none_val, f"{stem}: {group} should match none.yaml"
                assert val != full_val, f"{stem}: {group} should differ from full.yaml"
            else:
                assert val == full_val, f"{stem}: {group} should match full.yaml"


def test_kelvin_to_rgb_tint_properties() -> None:
    neutral = kelvin_to_rgb_tint(5500.0)
    assert np.allclose(neutral, np.array([1.0, 1.0, 1.0]), atol=1e-6)

    warm = kelvin_to_rgb_tint(3500.0)
    assert warm[0] > warm[1] > warm[2]
    assert np.isclose(0.299 * warm[0] + 0.587 * warm[1] + 0.114 * warm[2], 1.0, atol=1e-6)

    cool = kelvin_to_rgb_tint(7500.0)
    assert cool[2] > cool[1] >= cool[0]
    assert np.isclose(0.299 * cool[0] + 0.587 * cool[1] + 0.114 * cool[2], 1.0, atol=1e-6)


def _geom_rgba(backend: SimRobotBackend, geom_name: str) -> np.ndarray:
    assert backend._model is not None
    gid = mujoco.mj_name2id(backend._model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
    assert gid >= 0
    return backend._model.geom_rgba[gid].copy()


def _light_state(backend: SimRobotBackend) -> tuple[np.ndarray, np.ndarray]:
    assert backend._model is not None
    return backend._model.light_diffuse[0].copy(), backend._model.light_dir[0].copy()


def test_sim_backend_wires_textures_and_color_temp_deterministically() -> None:
    spec = load_robot_spec(ROOT / "robot_spec.yaml")
    obj = TableObjectSpec(id="mug_red", kind="mug", pos_xy=(0.12, 0.0))

    b_full = SimRobotBackend(
        spec,
        desk=DeskConfig(),
        objects=[obj],
        randomization_cfg=RAND_DIR / "full.yaml",
        render_camera=True,
    )
    b_no_tex = SimRobotBackend(
        spec,
        desk=DeskConfig(),
        objects=[obj],
        randomization_cfg=ABLATIONS_DIR / "no_textures.yaml",
        render_camera=True,
    )
    b_no_light = SimRobotBackend(
        spec,
        desk=DeskConfig(),
        objects=[obj],
        randomization_cfg=ABLATIONS_DIR / "no_lighting.yaml",
        render_camera=True,
    )
    b_none = SimRobotBackend(
        spec,
        desk=DeskConfig(),
        objects=[obj],
        randomization_cfg=RAND_DIR / "none.yaml",
        render_camera=True,
    )
    try:
        # Same seed determinism
        obs_1 = b_full.reset(seed=101)
        desk_rgba_1 = _geom_rgba(b_full, "desk_top")
        obj_rgba_1 = _geom_rgba(b_full, "obj_mug_red_geom")
        light_diff_1, _ = _light_state(b_full)

        obs_1_repeat = b_full.reset(seed=101)
        assert np.array_equal(obs_1.image, obs_1_repeat.image)
        assert np.allclose(desk_rgba_1, _geom_rgba(b_full, "desk_top"))
        assert np.allclose(obj_rgba_1, _geom_rgba(b_full, "obj_mug_red_geom"))
        assert np.allclose(light_diff_1, _light_state(b_full)[0])

        # Different seeds vary textures and color-temp tint ratios under full.yaml
        desk_rgbas = []
        obj_rgbas = []
        rb_ratios = []
        for s in (101, 102, 103, 104):
            b_full.reset(seed=s)
            desk_rgbas.append(_geom_rgba(b_full, "desk_top"))
            obj_rgbas.append(_geom_rgba(b_full, "obj_mug_red_geom"))
            ld, _ = _light_state(b_full)
            rb_ratios.append(float(ld[0] / ld[2]))

        assert not np.allclose(desk_rgbas[0], desk_rgbas[1])
        assert not np.allclose(obj_rgbas[0], obj_rgbas[1])
        assert max(rb_ratios) - min(rb_ratios) > 0.05

        # preserve_appearance=True keeps base desk & object colors even under full.yaml
        b_full.reset(seed=101, preserve_appearance=True)
        assert np.allclose(_geom_rgba(b_full, "desk_top"), DeskConfig().rgba, atol=1e-5)
        assert np.allclose(_geom_rgba(b_full, "obj_mug_red_geom"), obj.rgba, atol=1e-5)

        # no_textures keeps desk and object RGBA identical across seeds and to none.yaml
        b_none.reset(seed=101)
        none_desk = _geom_rgba(b_none, "desk_top")
        none_obj = _geom_rgba(b_none, "obj_mug_red_geom")
        none_light_diff, none_light_dir = _light_state(b_none)

        b_no_tex.reset(seed=101)
        assert np.allclose(_geom_rgba(b_no_tex, "desk_top"), none_desk)
        assert np.allclose(_geom_rgba(b_no_tex, "obj_mug_red_geom"), none_obj)
        b_no_tex.reset(seed=202)
        assert np.allclose(_geom_rgba(b_no_tex, "desk_top"), none_desk)
        assert np.allclose(_geom_rgba(b_no_tex, "obj_mug_red_geom"), none_obj)

        # no_lighting keeps light_diffuse and light_dir identical to none.yaml
        b_no_light.reset(seed=101)
        no_l_diff, no_l_dir = _light_state(b_no_light)
        assert np.allclose(no_l_diff, none_light_diff)
        assert np.allclose(no_l_dir, none_light_dir)

        # Rendered camera images reflect textures and lighting differences
        obs_full = b_full.reset(seed=105)
        obs_no_tex = b_no_tex.reset(seed=105)
        obs_no_light = b_no_light.reset(seed=105)
        assert not np.array_equal(obs_full.image, obs_no_tex.image)
        assert not np.array_equal(obs_full.image, obs_no_light.image)
    finally:
        b_full.close()
        b_no_tex.close()
        b_no_light.close()
        b_none.close()


def test_camera_hue_distortion_and_no_camera_identity() -> None:
    spec = load_robot_spec(ROOT / "robot_spec.yaml")
    no_cam_cfg = load_randomization_config(ABLATIONS_DIR / "no_camera.yaml")
    no_cam_sample = DomainRandomizer(no_cam_cfg).sample(np.random.default_rng(7))

    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[:, :32, 0] = 200
    img[16:48, 16:48, 1] = 180
    img[:, 32:, 2] = 210
    img_orig = img.copy()

    # no_camera.yaml produces exact identity
    no_cam_model = SensorNoiseModel(spec, no_cam_sample, enabled=True)
    assert np.array_equal(no_cam_model.apply_camera(img, np.random.default_rng(1)), img_orig)
    assert np.array_equal(img, img_orig)

    base_kw = {
        "preset": "test",
        "camera_noise_std": 0.0,
        "camera_blur_kernel": 0,
        "camera_brightness": 1.0,
        "camera_contrast": 1.0,
        "camera_saturation": 1.0,
        "camera_hue": 0.0,
        "camera_exposure_shift": 0.0,
        "camera_distortion": 0.0,
        "light_intensity": 1.0,
        "light_dir_jitter_deg": 0.0,
        "light_color_temp_k": 5500.0,
        "table_texture_pool": "default",
        "objects_texture_pool": "default",
        "wheel_friction": 1.0,
        "object_friction": 0.6,
        "object_mass_scale": 1.0,
        "robot_mass_scale": 1.0,
        "servo_backlash_deg": 0.0,
        "servo_speed_scale": 1.0,
        "wheel_motor_gain": 1.0,
        "latency_ms": 0.0,
        "tof_noise_std_m": 0.0,
        "tof_dropout_prob": 0.0,
    }

    hue_sample = EpisodeRandomization(**{**base_kw, "camera_hue": 0.08})
    hue_out = SensorNoiseModel(spec, hue_sample, enabled=True).apply_camera(
        img, np.random.default_rng(1)
    )
    assert hue_out.shape == img.shape and hue_out.dtype == np.uint8
    assert not np.array_equal(hue_out, img_orig)
    assert np.array_equal(img, img_orig)

    dist_sample = EpisodeRandomization(**{**base_kw, "camera_distortion": 0.1})
    dist_out = SensorNoiseModel(spec, dist_sample, enabled=True).apply_camera(
        img, np.random.default_rng(1)
    )
    assert dist_out.shape == img.shape and dist_out.dtype == np.uint8
    assert not np.array_equal(dist_out, img_orig)
    assert np.array_equal(img, img_orig)
