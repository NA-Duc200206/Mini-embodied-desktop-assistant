"""Tests for the Python SafetyReflex layer (edge, fault, slew, E-stop, timeout)."""

from __future__ import annotations

import numpy as np

from interface.spec import load_robot_spec
from motion.reflex.safety_reflex import ReflexFlags, SafetyReflex


def test_edge_reflex_blocks_forward_and_pivot_on_front_edge() -> None:
    spec = load_robot_spec("robot_spec.yaml")
    reflex = SafetyReflex(spec)
    reflex.reset(now_ms=0)
    reflex.feed_command(now_ms=10)

    # FL sees drop-off (> 0.04 m); policy commands single-wheel pivot [+15, -15] (Review Focus #2)
    res_pivot = reflex.filter(
        target_wheels_rad_s=np.array([15.0, -15.0], dtype=np.float32),
        target_neck_deg=np.array([0.0, 0.0], dtype=np.float32),
        current_neck_deg=np.array([0.0, 0.0], dtype=np.float32),
        edge_distances_m=np.array([0.12, 0.02, 0.02, 0.02], dtype=np.float32),
        dt_s=0.02,
        now_ms=20,
    )
    assert res_pivot.triggered is True
    assert ReflexFlags.FRONT_EDGE in res_pivot.flags
    assert np.allclose(res_pivot.wheel_rad_s, 0.0)

    # Straight reverse [-8, -8] IS allowed when only front edge is triggered
    res_rev = reflex.filter(
        target_wheels_rad_s=np.array([-8.0, -8.0], dtype=np.float32),
        target_neck_deg=np.array([0.0, 0.0], dtype=np.float32),
        current_neck_deg=np.array([0.0, 0.0], dtype=np.float32),
        edge_distances_m=np.array([0.12, 0.02, 0.02, 0.02], dtype=np.float32),
        dt_s=0.02,
        now_ms=30,
    )
    assert res_rev.triggered is True
    assert ReflexFlags.FRONT_EDGE in res_rev.flags
    assert np.allclose(res_rev.wheel_rad_s, [-8.0, -8.0])


def test_edge_reflex_blocks_reverse_and_pivot_on_rear_edge_and_both_edges() -> None:
    spec = load_robot_spec("robot_spec.yaml")
    reflex = SafetyReflex(spec)
    reflex.reset(now_ms=0)
    reflex.feed_command(now_ms=10)

    for cmd in ([-10.0, 10.0], [-10.0, -10.0]):
        res = reflex.filter(
            target_wheels_rad_s=np.array(cmd, dtype=np.float32),
            target_neck_deg=np.zeros(2, dtype=np.float32),
            current_neck_deg=np.zeros(2, dtype=np.float32),
            edge_distances_m=np.array([0.02, 0.02, 0.15, 0.02], dtype=np.float32),
            dt_s=0.02,
            now_ms=20,
        )
        assert ReflexFlags.REAR_EDGE in res.flags
        assert np.allclose(res.wheel_rad_s, 0.0)

    res_fwd = reflex.filter(
        target_wheels_rad_s=np.array([8.0, 8.0], dtype=np.float32),
        target_neck_deg=np.zeros(2, dtype=np.float32),
        current_neck_deg=np.zeros(2, dtype=np.float32),
        edge_distances_m=np.array([0.02, 0.02, 0.15, 0.02], dtype=np.float32),
        dt_s=0.02,
        now_ms=30,
    )
    assert ReflexFlags.REAR_EDGE in res_fwd.flags
    assert np.allclose(res_fwd.wheel_rad_s, [8.0, 8.0])

    # Simultaneous front + rear edge -> halt completely
    res_both = reflex.filter(
        target_wheels_rad_s=np.array([5.0, 5.0], dtype=np.float32),
        target_neck_deg=np.zeros(2, dtype=np.float32),
        current_neck_deg=np.zeros(2, dtype=np.float32),
        edge_distances_m=np.array([0.10, 0.02, 0.02, 0.10], dtype=np.float32),
        dt_s=0.02,
        now_ms=40,
    )
    assert ReflexFlags.FRONT_EDGE in res_both.flags
    assert ReflexFlags.REAR_EDGE in res_both.flags
    assert np.allclose(res_both.wheel_rad_s, 0.0)


def test_edge_reflex_fails_safe_on_sensor_fault_and_comm_timeout() -> None:
    spec = load_robot_spec("robot_spec.yaml")
    reflex = SafetyReflex(spec)
    reflex.reset(now_ms=0)
    reflex.feed_command(now_ms=0)

    for bad in (-1.0, 0.0, float("nan"), float("inf")):
        res = reflex.filter(
            np.array([10.0, 10.0], dtype=np.float32),
            np.zeros(2, dtype=np.float32),
            np.zeros(2, dtype=np.float32),
            np.array([bad, 0.02, 0.02, 0.02], dtype=np.float32),
            dt_s=0.02,
            now_ms=50,
        )
        assert ReflexFlags.SENSOR_FAULT in res.flags
        assert np.allclose(res.wheel_rad_s, 0.0)

    # Comm timeout > 300 ms -> halt wheels
    res_to = reflex.filter(
        np.array([10.0, 10.0], dtype=np.float32),
        np.zeros(2, dtype=np.float32),
        np.zeros(2, dtype=np.float32),
        np.full(4, 0.02, dtype=np.float32),
        dt_s=0.02,
        now_ms=350,
    )
    assert ReflexFlags.COMM_TIMEOUT in res_to.flags
    assert np.allclose(res_to.wheel_rad_s, 0.0)


def test_estop_latches_until_reset_and_neck_clamping() -> None:
    spec = load_robot_spec("robot_spec.yaml")
    reflex = SafetyReflex(spec)
    reflex.reset(now_ms=0)
    reflex.feed_command(now_ms=10)
    reflex.trigger_estop()

    res_estop = reflex.filter(
        target_wheels_rad_s=np.array([10.0, 10.0], dtype=np.float32),
        target_neck_deg=np.array([30.0, 20.0], dtype=np.float32),
        current_neck_deg=np.array([5.0, -5.0], dtype=np.float32),
        edge_distances_m=np.full(4, 0.02, dtype=np.float32),
        dt_s=0.02,
        now_ms=20,
    )
    assert res_estop.triggered is True
    assert ReflexFlags.ESTOP in res_estop.flags
    assert np.allclose(res_estop.wheel_rad_s, 0.0)
    assert np.allclose(res_estop.neck_deg, [5.0, -5.0])

    # Reset clears E-stop latch
    reflex.reset(now_ms=100)
    reflex.feed_command(now_ms=110)

    # Out-of-range and too-fast neck command clamps & sets JOINT_CLAMPED
    res_clamp = reflex.filter(
        target_wheels_rad_s=np.array([50.0, -50.0], dtype=np.float32),
        target_neck_deg=np.array([150.0, -60.0], dtype=np.float32),
        current_neck_deg=np.array([0.0, 0.0], dtype=np.float32),
        edge_distances_m=np.full(4, 0.02, dtype=np.float32),
        dt_s=0.02,
        now_ms=120,
    )
    assert ReflexFlags.JOINT_CLAMPED in res_clamp.flags
    max_w = spec.base.max_wheel_speed_rad_s
    assert np.allclose(res_clamp.wheel_rad_s, [max_w, -max_w])
    max_pan_step = spec.joint_by_name("neck_pan").max_speed_deg_s * 0.02
    max_tilt_step = spec.joint_by_name("neck_tilt").max_speed_deg_s * 0.02
    assert np.allclose(res_clamp.neck_deg, [max_pan_step, -max_tilt_step])
