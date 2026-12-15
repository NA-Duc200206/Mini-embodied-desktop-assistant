"""Tests for Gymnasium ApproachEnv, PushToEnv, frozen scenarios, and VectorEnv."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from interface.experiment_log import FailureReason
from sim.envs.approach_env import ApproachEnv
from sim.envs.push_to_env import PushToEnv, make_vec_env

ROOT = Path(__file__).resolve().parent.parent


def test_approach_and_push_to_pass_gymnasium_check_env() -> None:
    for env_cls in (ApproachEnv, PushToEnv):
        env = env_cls(render_camera=False)
        check_env(env.unwrapped, skip_render_check=True)
        obs, info = env.reset(seed=10)
        assert set(obs.keys()) == {"image", "state"}
        assert obs["state"].shape == (8,)
        assert obs["state"].dtype == np.float32
        assert "privileged" in info
        assert "failure_reason" in info
        assert info["failure_reason"] is None
        env.close()


def test_vectorized_envs_step_in_parallel() -> None:
    vec = make_vec_env("approach", num_envs=4, randomization="light", render_camera=False)
    obs, infos = vec.reset(seed=42)
    assert obs["state"].shape == (4, 8)
    assert obs["image"].shape[0] == 4
    actions = vec.action_space.sample()
    obs2, rewards, terms, truncs, infos2 = vec.step(actions)
    assert obs2["state"].shape == (4, 8)
    assert rewards.shape == (4,)
    assert terms.shape == (4,)
    assert truncs.shape == (4,)
    assert "privileged" in infos2
    vec.close()

    async_vec = make_vec_env(
        "push_to",
        num_envs=2,
        randomization="none",
        render_camera=False,
        async_mode=True,
    )
    a_obs, _ = async_vec.reset(seed=7)
    assert a_obs["state"].shape == (2, 8)
    _, a_rew, _, _, _ = async_vec.step(async_vec.action_space.sample())
    assert a_rew.shape == (2,)
    async_vec.close()


def test_envs_load_frozen_scenarios_from_test_seen_and_unseen() -> None:
    seen = json.loads((ROOT / "configs/tasks/test_seen.json").read_text(encoding="utf-8"))
    unseen = json.loads((ROOT / "configs/tasks/test_unseen.json").read_text(encoding="utf-8"))

    approach_sc = next(s for s in seen["scenarios"] if s["task"] == "approach")
    push_sc = next(s for s in unseen["scenarios"] if s["task"] == "push_to")

    app_env = ApproachEnv(render_camera=False)
    _, info_a = app_env.reset(seed=approach_sc["seed"], options={"scenario": approach_sc})
    assert info_a["scenario_id"] == approach_sc["id"]
    priv_a = info_a["privileged"]
    assert priv_a["robot_pos_xyz"][0] == pytest.approx(approach_sc["robot_start"]["x"], abs=0.015)
    assert priv_a["robot_pos_xyz"][1] == pytest.approx(approach_sc["robot_start"]["y"], abs=0.015)
    obj_xyz = priv_a["objects"][approach_sc["object_id"]]
    assert obj_xyz[0] == pytest.approx(approach_sc["object_pos"]["x"], abs=0.01)
    assert obj_xyz[1] == pytest.approx(approach_sc["object_pos"]["y"], abs=0.01)
    app_env.close()

    push_env = PushToEnv(render_camera=False)
    _, info_p = push_env.reset(seed=push_sc["seed"], options={"scenario": push_sc})
    assert info_p["scenario_id"] == push_sc["id"]
    priv_p = info_p["privileged"]
    assert push_sc["object_id"] in priv_p["objects"]
    assert priv_p["goal_zone"] is not None
    assert priv_p["goal_zone"].pos_xy[0] == pytest.approx(push_sc["goal_zone"]["x"], abs=1e-4)
    push_env.close()


def test_timeout_and_random_spawn_safety_margins() -> None:
    push_env = PushToEnv(render_camera=False, max_steps=3)
    for seed in range(25):
        obs, info = push_env.reset(seed=seed)
        assert np.all(np.isfinite(obs["state"]))
        priv = info["privileged"]
        rx, ry = float(priv["robot_pos_xyz"][0]), float(priv["robot_pos_xyz"][1])
        obj_id = next(iter(priv["objects"]))
        ox, oy = float(priv["objects"][obj_id][0]), float(priv["objects"][obj_id][1])
        gx, gy = priv["goal_zone"].pos_xy
        assert math.hypot(rx - ox, ry - oy) >= 0.125  # 0.14 m spawn minus settle tolerance
        assert math.hypot(ox - gx, oy - gy) >= 0.115  # 0.12 m spawn minus settle tolerance
        for px, py in ((rx, ry), (ox, oy), (gx, gy)):
            assert abs(px) <= 0.40 - 0.08 + 0.015
            assert abs(py) <= 0.30 - 0.08 + 0.015

    # Step 3 times with zero action -> timeout truncation
    zero_act = np.zeros(4, dtype=np.float32)
    for _ in range(2):
        _, _, term, trunc, _ = push_env.step(zero_act)
        assert not term and not trunc
    _, _, term, trunc, info = push_env.step(zero_act)
    assert term is False
    assert trunc is True
    assert info["failure_reason"] == FailureReason.TIMEOUT
    push_env.close()
