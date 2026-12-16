"""Tests for the MuJoCo-backed SimRobotBackend with 50 Hz interpolation and SafetyReflex."""

from __future__ import annotations

import numpy as np

from interface.sim_backend import SimRobotBackend
from interface.spec import load_robot_spec
from interface.types import ActionChunk
from sim.scenes.desk import DeskConfig, GoalZoneSpec, TableObjectSpec


def test_mujoco_backend_moves_robot_and_renders_head_camera() -> None:
    spec = load_robot_spec("robot_spec.yaml")
    backend = SimRobotBackend(
        spec,
        desk=DeskConfig(),
        objects=[TableObjectSpec(id="mug_red", kind="mug", pos_xy=(0.12, 0.0))],
        goal_zone=GoalZoneSpec(pos_xy=(0.24, 0.0), radius_m=0.04),
        render_camera=True,
    )
    obs0 = backend.reset(seed=42)
    assert obs0.image.shape == (224, 224, 3)
    assert obs0.image.dtype == np.uint8

    p0 = backend.get_privileged_state()["robot_pos_xyz"][0]
    chunk = ActionChunk(
        actions=np.tile(np.array([[0.6, 0.6, 0.0, 0.0]], dtype=np.float32), (10, 1)),
        hz=15.0,
    )
    backend.send_action_chunk(chunk)
    obs1 = backend.get_observation()
    p1 = backend.get_privileged_state()["robot_pos_xyz"][0]

    assert p1 > p0 + 0.01
    assert obs1.image.shape == (224, 224, 3)
    assert obs1.image.dtype == np.uint8
    assert obs1.image.std() > 1.0  # Real MuJoCo camera render, not a flat black frame
    backend.close()


def test_mujoco_backend_edge_reflex_saves_robot_in_50_random_approaches() -> None:
    spec = load_robot_spec("robot_spec.yaml")
    backend = SimRobotBackend(spec, render_camera=False)
    rng = np.random.default_rng(123)

    fwd = ActionChunk(
        actions=np.tile(np.array([[1.0, 1.0, 0.0, 0.0]], dtype=np.float32), (10, 1)),
        hz=15.0,
    )
    for trial in range(50):
        yaw = float(rng.uniform(-180.0, 180.0))
        backend.reset(seed=trial, robot_start_xy=(0.0, 0.0), robot_start_yaw_deg=yaw)
        for _ in range(8):
            backend.send_action_chunk(fwd)
        priv = backend.get_privileged_state()
        assert priv["robot_on_table"] is True, f"Trial {trial} (yaw={yaw}) fell off table!"
        assert priv["robot_tipped"] is False, f"Trial {trial} (yaw={yaw}) tipped over!"
        assert priv["reflex_trigger_count"] > 0, (
            f"Trial {trial} (yaw={yaw}) never triggered edge reflex!"
        )
    backend.close()


def test_mujoco_backend_no_render_returns_black_frame_and_arm_gesture() -> None:
    spec = load_robot_spec("robot_spec.yaml")
    backend = SimRobotBackend(
        spec,
        objects=[TableObjectSpec(id="block_a", kind="block", pos_xy=(0.1, 0.05))],
        goal_zone=GoalZoneSpec(pos_xy=(0.25, 0.05), radius_m=0.04),
        render_camera=False,
    )
    obs0 = backend.reset(seed=7)
    assert obs0.image.shape == (224, 224, 3)
    assert obs0.image.dtype == np.uint8
    assert np.all(obs0.image == 0)

    backend.set_arm_gesture_deg(45.0, 60.0)
    idle = ActionChunk(actions=np.zeros((10, 4), dtype=np.float32), hz=15.0)
    backend.send_action_chunk(idle)
    obs1 = backend.get_observation()
    assert obs1.arm_angles_deg[0] > 5.0
    assert obs1.arm_angles_deg[1] > 5.0

    priv = backend.get_privileged_state()
    assert "block_a" in priv["objects"]
    assert "joint_torques_nm" in priv
    assert "robot_yaw_deg" in priv
    assert priv["robot_on_table"] is True
    assert priv["goal_zone"] is not None
    backend.close()


def test_mujoco_backend_respects_randomization_preset_and_determinism() -> None:
    spec = load_robot_spec("robot_spec.yaml")
    backend = SimRobotBackend(
        spec,
        randomization_cfg="configs/randomization/light.yaml",
        render_camera=False,
    )
    obs_a = backend.reset(seed=99)
    dr_a = backend.get_privileged_state()["episode_randomization"]

    obs_b = backend.reset(seed=99)
    dr_b = backend.get_privileged_state()["episode_randomization"]

    assert dr_a == dr_b
    assert np.array_equal(obs_a.image, obs_b.image)
    assert np.allclose(obs_a.edge_distances_m, obs_b.edge_distances_m)
    assert np.allclose(obs_a.neck_angles_deg, obs_b.neck_angles_deg)
    backend.close()
