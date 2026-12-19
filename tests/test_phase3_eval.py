"""Unit tests for ACTPolicyAdapter, Phase 3 evaluation harness, and Sim-to-Real gate."""

from __future__ import annotations

import ast
import importlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import motion.learned as learned_pkg
from brain.dialog.manager import DeskContext
from brain.planner.planner import SkillPlanner
from brain.vlm.schema import AssistantActionResponse
from interface.experiment_log import EpisodeLogger
from interface.sim_backend import SimRobotBackend
from interface.spec import load_robot_spec
from interface.types import Observation
from motion.learned import ACTPolicyAdapter
from motion.learned.act_adapter import _load_inference_stack
from motion.reflex.safety_reflex import ReflexFlags
from scripts.evaluate_phase3 import (
    evaluate_phase3_and_gate,
    evaluate_policy_on_split,
    is_reflex_conflict_step,
)

ROOT = Path(__file__).resolve().parent.parent
SPEC_PATH = ROOT / "robot_spec.yaml"


def _dummy_obs(spec_h: int = 224, spec_w: int = 224, ts: float = 0.0) -> Observation:
    img = np.full((spec_h, spec_w, 3), 128, dtype=np.uint8)
    return Observation(
        image=img,
        neck_angles_deg=np.array([5.0, -2.0], dtype=np.float32),
        arm_angles_deg=np.zeros((2,), dtype=np.float32),
        wheel_velocities_rad_s=np.array([1.0, 1.0], dtype=np.float32),
        edge_distances_m=np.array([0.02, 0.02, 0.02, 0.02], dtype=np.float32),
        timestamp_s=ts,
    )


def test_act_adapter_implements_skill_policy_and_integrates_with_skill_planner(
    tmp_path: Path,
) -> None:
    spec = load_robot_spec(SPEC_PATH)
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "train_manifest.json").write_text(
        json.dumps(
            {
                "policy_type": "act",
                "config_hash": "a" * 64,
                "config": {"image_size": 128, "use_proprio": True, "n_action_steps": 5},
            }
        ),
        encoding="utf-8",
    )

    seen_inputs: list[dict[str, np.ndarray]] = []

    def _mock_policy_fn(inputs: dict[str, np.ndarray]) -> np.ndarray:
        seen_inputs.append(inputs)
        # Emit a (10, 4) sequence with values > 1 to confirm clipping to [-1, 1]
        seq = np.tile(np.array([[1.4, 0.5, 0.0, -0.2]], dtype=np.float32), (10, 1))
        seq[:, 1] = np.linspace(0.0, 0.9, 10, dtype=np.float32)
        return seq

    adapter = ACTPolicyAdapter(ckpt_dir, spec, policy_fn=_mock_policy_fn)
    assert adapter.image_size == 128
    assert adapter.use_proprio is True
    assert adapter.n_action_steps == 5
    assert adapter.config_hash == "a" * 64

    obs = _dummy_obs()
    chunk = adapter.predict_chunk(obs)
    assert chunk.actions.shape == (5, 4)
    assert chunk.hz == pytest.approx(spec.control.policy_hz)
    assert np.all(chunk.actions >= -1.0) and np.all(chunk.actions <= 1.0)
    assert seen_inputs[0]["observation.images.head"].shape == (1, 3, 128, 128)
    assert seen_inputs[0]["observation.images.head"].dtype == np.float32
    assert 0.0 <= float(seen_inputs[0]["observation.images.head"].max()) <= 1.0
    assert seen_inputs[0]["observation.state"].shape == (1, 8)
    assert adapter.mean_inference_ms >= 0.0

    # predict_step buffers a chunk of 5 and only re-infers on step 6
    adapter.reset()
    seen_inputs.clear()
    for _ in range(5):
        act = adapter.predict_step(obs)
        assert act.shape == (4,)
    assert len(seen_inputs) == 1
    _ = adapter.predict_step(obs)
    assert len(seen_inputs) == 2

    # use_proprio=False omits observation.state
    no_prop_inputs: list[dict[str, np.ndarray]] = []
    adapter_no_prop = ACTPolicyAdapter(
        None,
        spec,
        image_size=96,
        use_proprio=False,
        temporal_ensemble_coeff=0.05,
        policy_fn=lambda inp: (
            no_prop_inputs.append(inp) or np.zeros((4, 4), dtype=np.float32)
        ),
    )
    ens_chunk = adapter_no_prop.predict_chunk(obs)
    assert ens_chunk.actions.shape == (1, 4)
    assert no_prop_inputs[0]["observation.images.head"].shape == (1, 3, 96, 96)
    assert "observation.state" not in no_prop_inputs[0]
    _ = adapter_no_prop.predict_chunk(obs)
    assert len(no_prop_inputs) == 2

    # Direct integration inside SkillPlanner
    backend = SimRobotBackend(spec, render_camera=False)
    try:
        backend.reset(seed=1)
        planner = SkillPlanner(backend, skill_policies={"approach": adapter})
        res = planner.execute(
            AssistantActionResponse(
                speech="Going to mug",
                emotion="happy",
                skill="approach",
                target="mug_red",
            ),
            DeskContext(visible_objects=("mug_red",)),
            max_steps=3,
        )
        assert res.success is True
        assert res.steps == 3
    finally:
        backend.close()


def test_act_adapter_missing_gpu_stack_raises_actionable_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fail_import(name: str, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise ModuleNotFoundError(f"No module named '{name}'")

    monkeypatch.setattr(importlib, "import_module", _fail_import)
    with pytest.raises(RuntimeError, match="uv sync --extra train"):
        _load_inference_stack("act")


def test_reflex_conflict_rate_distinguishes_fighting_vs_stopping_policy() -> None:
    assert is_reflex_conflict_step(np.array([0.8, 0.8, 0.0, 0.0]), ReflexFlags.FRONT_EDGE) is True
    assert (
        is_reflex_conflict_step(np.array([-0.5, -0.5, 0.0, 0.0]), ReflexFlags.FRONT_EDGE) is False
    )
    assert is_reflex_conflict_step(np.array([0.0, 0.0, 0.0, 0.0]), ReflexFlags.FRONT_EDGE) is False
    assert is_reflex_conflict_step(np.array([-0.8, 0.0, 0.0, 0.0]), ReflexFlags.REAR_EDGE) is True
    assert is_reflex_conflict_step(np.array([0.5, 0.5, 0.0, 0.0]), ReflexFlags.REAR_EDGE) is False
    both = ReflexFlags.FRONT_EDGE | ReflexFlags.REAR_EDGE
    assert is_reflex_conflict_step(np.array([0.2, 0.0, 0.0, 0.0]), both) is True
    assert is_reflex_conflict_step(np.array([0.01, -0.01, 0.0, 0.0]), both) is False
    assert is_reflex_conflict_step(np.array([1.0, 1.0, 0.0, 0.0]), ReflexFlags.NONE) is False

    spec = load_robot_spec(SPEC_PATH)
    push_fwd = ACTPolicyAdapter(
        None,
        spec,
        n_action_steps=5,
        policy_fn=lambda _: np.tile(np.array([[1.0, 1.0, 0.0, 0.0]], dtype=np.float32), (5, 1)),
    )
    stop_pol = ACTPolicyAdapter(
        None,
        spec,
        n_action_steps=5,
        policy_fn=lambda _: np.zeros((5, 4), dtype=np.float32),
    )

    fwd_res = evaluate_policy_on_split(
        task="approach",
        split="test_seen",
        policy=push_fwd,
        randomization="none",
        limit=2,
        render_camera=False,
        spec_path=SPEC_PATH,
    )
    stop_res = evaluate_policy_on_split(
        task="approach",
        split="test_seen",
        policy=stop_pol,
        randomization="none",
        limit=2,
        render_camera=False,
        spec_path=SPEC_PATH,
    )

    assert fwd_res["robot_falls"] == 0
    assert fwd_res["reflex_conflict_rate"] == pytest.approx(1.0)
    assert stop_res["robot_falls"] == 0
    assert stop_res["reflex_conflict_rate"] == pytest.approx(0.0)


def test_evaluate_phase3_and_gate_writes_jsonl_and_evaluates_verdict(tmp_path: Path) -> None:
    spec = load_robot_spec(SPEC_PATH)
    policy = ACTPolicyAdapter(
        None,
        spec,
        n_action_steps=5,
        policy_fn=lambda _: np.zeros((5, 4), dtype=np.float32),
    )
    report = evaluate_phase3_and_gate(
        task="approach",
        policy=policy,
        splits=("test_seen", "test_unseen"),
        randomization="full",
        limit=2,
        render_camera=False,
        log_dir=tmp_path,
        run_tag="smoke_eval",
        spec_path=SPEC_PATH,
    )

    assert report["frozen_checksums_verified"] is True
    assert report["splits"]["test_seen"]["configured_max_latency_ms"] == pytest.approx(150.0)
    assert report["evidence"]["tested_max_latency_ms"] == pytest.approx(150.0)
    assert report["evidence"]["noise_and_latency_enabled"] is True
    assert report["evidence"]["reflex_enabled"] is True
    assert report["gate_passed"] is False
    assert any("seen_episodes" in r for r in report["gate_reasons"])
    assert any("unseen_episodes" in r for r in report["gate_reasons"])

    for split_name in ("test_seen", "test_unseen"):
        log_path = tmp_path / f"smoke_eval_{split_name}.jsonl"
        assert log_path.exists()
        records = EpisodeLogger(log_path).read_all()
        assert len(records) == 2
        assert all(r.split == split_name and r.task == "approach" for r in records)
        assert all("reflex_conflict_steps" in r.extra_metrics for r in records)
        assert all("path_length_m" in r.extra_metrics for r in records)


def test_act_adapter_export_and_architecture_boundary() -> None:
    assert "ACTPolicyAdapter" in learned_pkg.__all__
    assert learned_pkg.ACTPolicyAdapter is ACTPolicyAdapter

    forbidden = {"torch", "lerobot", "mujoco", "serial", "socket", "sim"}
    path = ROOT / "motion" / "learned" / "act_adapter.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names = {node.module.split(".")[0]}
        else:
            names = set()
        assert not (names & forbidden), f"{path} imports forbidden module {names & forbidden}"
