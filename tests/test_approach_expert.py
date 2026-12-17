"""Tests for the privileged ApproachExpert controller."""

from __future__ import annotations

import numpy as np
import pytest

from interface.spec import load_robot_spec
from interface.types import ActionChunk, ActionSpace
from motion.expert.approach_expert import ApproachExpert, ApproachExpertConfig
from sim.envs.approach_env import ApproachEnv


def test_approach_expert_achieves_95_percent_success_and_valid_actions() -> None:
    spec = load_robot_spec("robot_spec.yaml")
    env = ApproachEnv(spec=spec, randomization="none", render_camera=False)
    expert = ApproachExpert(spec)
    successes = 0
    for seed in range(20):
        obs, info = env.reset(seed=seed)
        expert.reset()
        done = False
        while not done:
            action = expert.act(obs, info["privileged"])
            assert action.shape == (4,) and action.dtype == np.float32
            assert np.all(np.isfinite(action)) and np.all(np.abs(action) <= 1.0)
            obs, _, term, trunc, info = env.step(action)
            done = term or trunc
        assert info["privileged"]["robot_on_table"] is True
        if info["success"]:
            successes += 1
    env.close()
    assert successes >= 19  # >= 95% trên 20 seed ngẫu nhiên


def test_approach_expert_succeeds_across_all_seen_and_unseen_object_kinds() -> None:
    spec = load_robot_spec("robot_spec.yaml")
    env = ApproachEnv(spec=spec, randomization="none", render_camera=False)
    expert = ApproachExpert(spec)
    catalog_ids = (
        "block_blue",
        "mug_red",
        "pen_black",
        "sticky_note_yellow",
        "bottle_green",
        "can_silver",
        "cube_orange",
        "eraser_white",
    )
    for idx, obj_id in enumerate(catalog_ids):
        scenario = {
            "id": f"catalog_{obj_id}",
            "seed": 500 + idx,
            "task": "approach",
            "robot_start": {"x": -0.18, "y": -0.05 if idx % 2 == 0 else 0.05, "yaw_deg": 25.0},
            "object_id": obj_id,
            "object_pos": {"x": 0.14, "y": 0.02 if idx % 2 == 0 else -0.02},
            "table_texture": "wood_oak",
            "lighting": "warm_4200k",
        }
        obs, info = env.reset(seed=500 + idx, options={"scenario": scenario})
        expert.reset()
        done = False
        while not done:
            action = expert.act(obs, info["privileged"])
            obs, _, term, trunc, info = env.step(action)
            done = term or trunc
        assert info["privileged"]["robot_on_table"] is True, f"{obj_id} fell off"
        assert info["object_on_table"] is True, f"{obj_id} knocked off table"
        assert info["success"] is True, f"{obj_id} failed: {info['failure_reason']}"
    env.close()


def test_approach_expert_under_full_randomization_stays_safe_and_succeeds() -> None:
    spec = load_robot_spec("robot_spec.yaml")
    env = ApproachEnv(spec=spec, randomization="full", render_camera=False)
    expert = ApproachExpert(spec)
    successes = 0
    for seed in range(100, 110):
        obs, info = env.reset(seed=seed)
        expert.reset()
        done = False
        while not done:
            action = expert.act(obs, info["privileged"])
            obs, _, term, trunc, info = env.step(action)
            done = term or trunc
        assert info["privileged"]["robot_on_table"] is True
        if info["success"]:
            successes += 1
    env.close()
    assert successes >= 9


def test_approach_expert_edge_backoff_is_compatible_with_safety_reflex() -> None:
    spec = load_robot_spec("robot_spec.yaml")
    cfg = ApproachExpertConfig(edge_backoff_steps=4)
    expert = ApproachExpert(spec, config=cfg)

    priv = {
        "robot_pos_xyz": np.array([0.0, 0.0, 0.78], dtype=np.float64),
        "robot_yaw_deg": 0.0,
        "objects": {"block_blue": np.array([0.2, 0.0, 0.74], dtype=np.float64)},
    }
    safe_tof = np.array([0.02, 0.02, 0.02, 0.02], dtype=np.float32)

    def _make_obs(tof: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "image": np.zeros((224, 224, 3), dtype=np.uint8),
            "state": np.concatenate([np.zeros(4, dtype=np.float32), tof]),
        }

    # Front edges: must produce non-positive wheel commands (so SafetyReflex does not zero them)
    for front_tof in (
        np.array([0.10, 0.02, 0.02, 0.02], dtype=np.float32),
        np.array([0.02, 0.10, 0.02, 0.02], dtype=np.float32),
        np.array([0.10, 0.10, 0.02, 0.02], dtype=np.float32),
    ):
        expert.reset()
        act = expert.act(_make_obs(front_tof), priv)
        assert act[0] <= 0.0 and act[1] <= 0.0
        assert act[0] < 0.0 or act[1] < 0.0

    # Backoff persists for edge_backoff_steps and clears on reset()
    expert.reset()
    _ = expert.act(_make_obs(np.array([0.10, 0.10, 0.02, 0.02], dtype=np.float32)), priv)
    for _ in range(cfg.edge_backoff_steps - 1):
        act_hold = expert.act(_make_obs(safe_tof), priv)
        assert act_hold[0] < 0.0 and act_hold[1] < 0.0
    act_after = expert.act(_make_obs(safe_tof), priv)
    assert act_after[0] > 0.0 and act_after[1] > 0.0

    expert.reset()
    _ = expert.act(_make_obs(np.array([0.10, 0.10, 0.02, 0.02], dtype=np.float32)), priv)
    expert.reset()
    act_post_reset = expert.act(_make_obs(safe_tof), priv)
    assert act_post_reset[0] > 0.0 and act_post_reset[1] > 0.0

    # Rear edges: must produce non-negative wheel commands
    for rear_tof in (
        np.array([0.02, 0.02, 0.10, 0.02], dtype=np.float32),
        np.array([0.02, 0.02, 0.02, 0.10], dtype=np.float32),
        np.array([0.02, 0.02, 0.10, 0.10], dtype=np.float32),
    ):
        expert.reset()
        act = expert.act(_make_obs(rear_tof), priv)
        assert act[0] >= 0.0 and act[1] >= 0.0
        assert act[0] > 0.0 or act[1] > 0.0

    # Both front and rear edge simultaneously: stop
    expert.reset()
    act_both = expert.act(_make_obs(np.array([0.10, 0.02, 0.10, 0.02], dtype=np.float32)), priv)
    assert act_both[0] == 0.0 and act_both[1] == 0.0


def test_approach_expert_neck_tilt_normalization_and_fuzz_safety() -> None:
    spec = load_robot_spec("robot_spec.yaml")
    aspace = ActionSpace(spec)
    expert = ApproachExpert(spec)
    hz = float(spec.control.policy_hz)

    obs = {
        "image": np.zeros((224, 224, 3), dtype=np.uint8),
        "state": np.array([0.0, 0.0, 0.0, 0.0, 0.02, 0.02, 0.02, 0.02], dtype=np.float32),
    }
    priv = {
        "robot_pos_xyz": np.array([0.0, 0.0, 0.78], dtype=np.float64),
        "robot_yaw_deg": 0.0,
        "objects": {"block_blue": np.array([0.2, 0.0, 0.74], dtype=np.float64)},
    }
    act = expert.act(obs, priv)
    phys = aspace.denormalize(act.reshape(1, 4))[0]
    assert phys[3] == pytest.approx(18.0, abs=1e-3)

    # Fuzz extreme yaws and malformed / non-finite inputs
    fuzz_cases = [
        (
            obs,
            {
                "robot_pos_xyz": np.array([0.0, 0.0, 0.78]),
                "robot_yaw_deg": 720.0,
                "objects": {"block_blue": np.array([0.2, 0.1, 0.74])},
            },
        ),
        (
            obs,
            {
                "robot_pos_xyz": np.array([0.0, 0.0, 0.78]),
                "robot_yaw_deg": -540.0,
                "objects": {},
            },
        ),
        (
            obs,
            {
                "robot_pos_xyz": np.array([np.nan, 0.0, 0.78]),
                "robot_yaw_deg": 0.0,
                "objects": {"block_blue": np.array([0.2, 0.0, 0.74])},
            },
        ),
        (
            {
                "image": np.zeros((224, 224, 3), dtype=np.uint8),
                "state": np.array([0.0, 0.0, 0.0, 0.0, np.nan, 0.02, 0.02, 0.02], dtype=np.float32),
            },
            priv,
        ),
        (
            obs,
            {
                "robot_pos_xyz": np.array([0.0, 0.0, 0.78]),
                "robot_yaw_deg": np.inf,
                "objects": {"block_blue": np.array([np.inf, 0.0, 0.74])},
            },
        ),
    ]
    for f_obs, f_priv in fuzz_cases:
        expert.reset()
        f_act = expert.act(f_obs, f_priv)
        assert f_act.shape == (4,) and f_act.dtype == np.float32
        assert np.all(np.isfinite(f_act)) and np.all(np.abs(f_act) <= 1.0)
        ActionChunk(actions=f_act.reshape(1, 4), hz=hz).validate(spec)
