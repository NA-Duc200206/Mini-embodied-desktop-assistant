"""Tests for the privileged PushToExpert state-machine controller."""

from __future__ import annotations

import numpy as np
import pytest

from interface.spec import load_robot_spec
from interface.types import ActionChunk, ActionSpace
from motion.expert.push_to_expert import PushPhase, PushToExpert
from sim.envs.push_to_env import PushToEnv


def test_push_to_expert_arcs_around_object_when_starting_between_object_and_goal() -> None:
    spec = load_robot_spec("robot_spec.yaml")
    # Robot đứng CHẮN GIỮA vật (-0.08, 0.0) và đích (0.20, 0.0) -> phải đi vòng không húc lệch!
    scenario = {
        "id": "synthetic_front_start",
        "seed": 7,
        "task": "push_to",
        "robot_start": {"x": 0.05, "y": 0.0, "yaw_deg": 0.0},
        "object_id": "block_blue",
        "object_pos": {"x": -0.08, "y": 0.0},
        "goal_zone": {"x": 0.20, "y": 0.0, "radius_m": 0.04},
        "table_texture": "wood_oak",
        "lighting": "warm_4200k",
    }
    env = PushToEnv(spec=spec, randomization="none", render_camera=False)
    expert = PushToExpert(spec)
    obs, info = env.reset(seed=7, options={"scenario": scenario})
    expert.reset()
    seen_phases: set[PushPhase] = set()
    done = False
    while not done:
        action = expert.act(obs, info["privileged"])
        assert isinstance(expert.phase, PushPhase)
        seen_phases.add(expert.phase)
        assert action.shape == (4,) and action.dtype == np.float32
        assert np.all(np.isfinite(action)) and np.all(np.abs(action) <= 1.0)
        obs, _, term, trunc, info = env.step(action)
        done = term or trunc
    env.close()
    assert PushPhase.MOVE_TO_STAGING in seen_phases
    assert PushPhase.PUSH in seen_phases
    assert info["success"] is True


def test_push_to_expert_achieves_95_percent_success_on_random_spawns() -> None:
    spec = load_robot_spec("robot_spec.yaml")
    env = PushToEnv(spec=spec, randomization="none", render_camera=False)
    expert = PushToExpert(spec)
    successes = 0
    for seed in range(20):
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
    assert successes >= 19  # >= 95% trên 20 seed ngẫu nhiên


def test_push_to_expert_succeeds_across_all_object_kinds() -> None:
    spec = load_robot_spec("robot_spec.yaml")
    env = PushToEnv(spec=spec, randomization="none", render_camera=False)
    expert = PushToExpert(spec)
    scenarios = [
        {
            "id": "kind_block_blue",
            "seed": 601,
            "task": "push_to",
            "robot_start": {"x": -0.22, "y": -0.06, "yaw_deg": 40.0},
            "object_id": "block_blue",
            "object_pos": {"x": -0.04, "y": 0.0},
            "goal_zone": {"x": 0.20, "y": 0.03, "radius_m": 0.04},
        },
        {
            "id": "kind_mug_red",
            "seed": 602,
            "task": "push_to",
            "robot_start": {"x": 0.05, "y": 0.14, "yaw_deg": -90.0},
            "object_id": "mug_red",
            "object_pos": {"x": -0.06, "y": 0.02},
            "goal_zone": {"x": 0.18, "y": -0.04, "radius_m": 0.04},
        },
        {
            "id": "kind_pen_black_along_y",
            "seed": 603,
            "task": "push_to",
            "robot_start": {"x": 0.02, "y": -0.20, "yaw_deg": 80.0},
            "object_id": "pen_black",
            "object_pos": {"x": 0.0, "y": -0.05},
            "goal_zone": {"x": 0.0, "y": 0.16, "radius_m": 0.04},
        },
        {
            "id": "kind_sticky_note_yellow",
            "seed": 604,
            "task": "push_to",
            "robot_start": {"x": 0.06, "y": -0.08, "yaw_deg": 150.0},
            "object_id": "sticky_note_yellow",
            "object_pos": {"x": -0.08, "y": 0.0},
            "goal_zone": {"x": 0.18, "y": 0.0, "radius_m": 0.04},
        },
    ]
    for sc in scenarios:
        obs, info = env.reset(seed=sc["seed"], options={"scenario": sc})
        expert.reset()
        done = False
        while not done:
            action = expert.act(obs, info["privileged"])
            obs, _, term, trunc, info = env.step(action)
            done = term or trunc
        oid = sc["object_id"]
        assert info["privileged"]["robot_on_table"] is True, f"{oid} robot fell"
        assert info["object_on_table"] is True, f"{oid} object fell"
        assert info["success"] is True, f"{oid} failed: {info['failure_reason']}"
    env.close()


def test_push_to_expert_edge_recovery_and_fuzz_safety() -> None:
    from sim.scenes.desk import GoalZoneSpec

    spec = load_robot_spec("robot_spec.yaml")
    aspace = ActionSpace(spec)
    expert = PushToExpert(spec)
    hz = float(spec.control.policy_hz)

    priv = {
        "robot_pos_xyz": np.array([0.0, 0.0, 0.78], dtype=np.float64),
        "robot_yaw_deg": 0.0,
        "objects": {"block_blue": np.array([0.15, 0.0, 0.74], dtype=np.float64)},
        "goal_zone": GoalZoneSpec(pos_xy=(0.28, 0.0), radius_m=0.04),
    }

    def _obs(tof: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "image": np.zeros((224, 224, 3), dtype=np.uint8),
            "state": np.concatenate([np.zeros(4, dtype=np.float32), tof]),
        }

    # Front edge -> RECOVER + non-positive wheel commands
    for front_tof in (
        np.array([0.10, 0.02, 0.02, 0.02], dtype=np.float32),
        np.array([0.02, 0.10, 0.02, 0.02], dtype=np.float32),
        np.array([0.10, 0.10, 0.02, 0.02], dtype=np.float32),
    ):
        expert.reset()
        act = expert.act(_obs(front_tof), priv)
        assert expert.phase == PushPhase.RECOVER
        assert act[0] <= 0.0 and act[1] <= 0.0
        assert act[0] < 0.0 or act[1] < 0.0

    # Rear edge -> RECOVER + non-negative wheel commands
    for rear_tof in (
        np.array([0.02, 0.02, 0.10, 0.02], dtype=np.float32),
        np.array([0.02, 0.02, 0.02, 0.10], dtype=np.float32),
        np.array([0.02, 0.02, 0.10, 0.10], dtype=np.float32),
    ):
        expert.reset()
        act = expert.act(_obs(rear_tof), priv)
        assert expert.phase == PushPhase.RECOVER
        assert act[0] >= 0.0 and act[1] >= 0.0
        assert act[0] > 0.0 or act[1] > 0.0

    # Both edges -> RECOVER + stop
    expert.reset()
    act_both = expert.act(_obs(np.array([0.10, 0.02, 0.10, 0.02], dtype=np.float32)), priv)
    assert expert.phase == PushPhase.RECOVER
    assert act_both[0] == 0.0 and act_both[1] == 0.0

    # Verify neck tilt (25 deg) normalization across asymmetric [-30, 45] range
    safe_obs = _obs(np.array([0.02, 0.02, 0.02, 0.02], dtype=np.float32))
    expert.reset()
    act_ok = expert.act(safe_obs, priv)
    phys = aspace.denormalize(act_ok.reshape(1, 4))[0]
    assert phys[3] == pytest.approx(25.0, abs=1e-3)

    # Fuzz extreme yaw, missing/empty objects or goal_zone, and non-finite inputs
    fuzz_cases = [
        (
            safe_obs,
            {
                "robot_pos_xyz": np.array([0.0, 0.0, 0.78]),
                "robot_yaw_deg": 720.0,
                "objects": {"block_blue": np.array([0.15, 0.05, 0.74])},
                "goal_zone": GoalZoneSpec(pos_xy=(0.28, 0.0), radius_m=0.04),
            },
        ),
        (
            safe_obs,
            {
                "robot_pos_xyz": np.array([0.0, 0.0, 0.78]),
                "robot_yaw_deg": 0.0,
                "objects": {},
                "goal_zone": GoalZoneSpec(pos_xy=(0.28, 0.0), radius_m=0.04),
            },
        ),
        (
            safe_obs,
            {
                "robot_pos_xyz": np.array([0.0, 0.0, 0.78]),
                "robot_yaw_deg": 0.0,
                "objects": {"block_blue": np.array([0.15, 0.0, 0.74])},
                "goal_zone": None,
            },
        ),
        (
            safe_obs,
            {
                "robot_pos_xyz": np.array([np.nan, 0.0, 0.78]),
                "robot_yaw_deg": np.inf,
                "objects": {"block_blue": np.array([0.15, 0.0, 0.74])},
                "goal_zone": GoalZoneSpec(pos_xy=(0.28, 0.0), radius_m=0.04),
            },
        ),
        (
            _obs(np.array([np.nan, 0.02, 0.02, 0.02], dtype=np.float32)),
            priv,
        ),
    ]
    for f_obs, f_priv in fuzz_cases:
        expert.reset()
        f_act = expert.act(f_obs, f_priv)
        assert f_act.shape == (4,) and f_act.dtype == np.float32
        assert np.all(np.isfinite(f_act)) and np.all(np.abs(f_act) <= 1.0)
        ActionChunk(actions=f_act.reshape(1, 4), hz=hz).validate(spec)
