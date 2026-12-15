"""Tests for actuation, latency, sensor noise models, and YAML domain randomizer."""

from __future__ import annotations

import numpy as np
import pytest

from interface.spec import load_robot_spec
from sim.models.actuation import ActuationModel
from sim.models.latency import LatencyQueue, delay_steps_from_ms
from sim.models.randomization import DomainRandomizer, load_randomization_config
from sim.models.sensors import SensorNoiseModel


def test_none_randomization_is_identity_and_deterministic() -> None:
    spec = load_robot_spec("robot_spec.yaml")
    cfg = load_randomization_config("configs/randomization/none.yaml")
    sample = DomainRandomizer(cfg).sample(np.random.default_rng(42))

    assert sample.preset == "none"
    assert sample.latency_ms == 0.0
    assert sample.wheel_friction == pytest.approx(1.0)
    assert sample.camera_noise_std == 0.0
    assert sample.camera_blur_kernel == 0
    assert sample.servo_backlash_deg == 0.0
    assert sample.tof_noise_std_m == 0.0
    assert sample.tof_dropout_prob == 0.0

    noise = SensorNoiseModel(spec, sample, enabled=True)
    img = np.full((64, 64, 3), 120, dtype=np.uint8)
    img_orig = img.copy()
    cam_out = noise.apply_camera(img, np.random.default_rng(1))
    assert np.array_equal(cam_out, img_orig)
    assert np.array_equal(img, img_orig)

    tof = np.array([0.02, 0.02, 0.02, 0.02], dtype=np.float32)
    tof_orig = tof.copy()
    tof_out = noise.apply_tof(tof, np.random.default_rng(1))
    assert np.allclose(tof_out, tof_orig)
    assert np.array_equal(tof, tof_orig)


def test_full_randomization_and_toggleable_models() -> None:
    spec = load_robot_spec("robot_spec.yaml")
    light_cfg = load_randomization_config("configs/randomization/light.yaml")
    assert light_cfg.preset == "light"

    cfg = load_randomization_config("configs/randomization/full.yaml")
    s1 = DomainRandomizer(cfg).sample(np.random.default_rng(7))
    s2 = DomainRandomizer(cfg).sample(np.random.default_rng(7))
    assert s1 == s2
    assert 50.0 <= s1.latency_ms <= 150.0
    assert 0.6 <= s1.wheel_friction <= 1.4
    assert s1.camera_blur_kernel in (0, 3, 5)

    # Latency queue delays output by k steps when enabled, passes through when disabled.
    q = LatencyQueue(delay_steps=2, enabled=True)
    a0 = np.array([1.0], dtype=np.float32)
    a1 = np.array([2.0], dtype=np.float32)
    a2 = np.array([3.0], dtype=np.float32)
    assert np.allclose(q.push_and_pop(a0), 0.0)
    assert np.allclose(q.push_and_pop(a1), 0.0)
    assert np.allclose(q.push_and_pop(a2), a0)

    q_off = LatencyQueue(delay_steps=2, enabled=False)
    assert np.allclose(q_off.push_and_pop(a1), a1)
    assert delay_steps_from_ms(100.0, 50.0) == 5

    # Actuation slew-rate limits neck speed when enabled, passes clamped targets when disabled.
    act = ActuationModel(spec, s1, enabled=True)
    wheels_in = np.array([10.0, -10.0], dtype=np.float32)
    neck_in = np.array([90.0, 45.0], dtype=np.float32)
    wheels_out, neck_out = act.step(wheels_in, neck_in, dt_s=0.02)
    assert neck_out[0] <= spec.joint_by_name("neck_pan").max_speed_deg_s * 0.02 + 1e-4
    assert np.all(np.abs(wheels_out) <= spec.base.max_wheel_speed_rad_s + 1e-5)

    act_off = ActuationModel(spec, s1, enabled=False)
    w_off, n_off = act_off.step(wheels_in, neck_in, dt_s=0.02)
    assert np.allclose(w_off, wheels_in)
    assert np.allclose(n_off, neck_in)


def test_sensor_noise_model_preserves_shape_dtype_and_toggles() -> None:
    spec = load_robot_spec("robot_spec.yaml")
    cfg = load_randomization_config("configs/randomization/full.yaml")
    sample = DomainRandomizer(cfg).sample(np.random.default_rng(123))

    rng = np.random.default_rng(9)
    img = np.linspace(20, 220, 64 * 64 * 3, dtype=np.uint8).reshape(64, 64, 3)
    img_orig = img.copy()
    tof = np.array([0.015, 0.025, 0.05, 0.12], dtype=np.float32)
    tof_orig = tof.copy()

    noise_on = SensorNoiseModel(spec, sample, enabled=True)
    cam_noisy = noise_on.apply_camera(img, rng)
    tof_noisy = noise_on.apply_tof(tof, rng)

    assert cam_noisy.shape == (64, 64, 3)
    assert cam_noisy.dtype == np.uint8
    assert np.array_equal(img, img_orig)

    lo, hi = spec.sensors.edge_tof.range_m
    assert tof_noisy.shape == (4,)
    assert tof_noisy.dtype == np.float32
    assert np.all((tof_noisy >= lo) & (tof_noisy <= hi))
    assert np.array_equal(tof, tof_orig)

    noise_off = SensorNoiseModel(spec, sample, enabled=False)
    assert np.array_equal(noise_off.apply_camera(img, rng), img_orig)
    assert np.allclose(noise_off.apply_tof(tof, rng), tof_orig)
