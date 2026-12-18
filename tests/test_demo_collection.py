"""Tests for LeRobot-compatible demo dataset writer and collection pipeline."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from interface.experiment_log import EpisodeLogger
from interface.spec import load_robot_spec
from motion.learned.dataset_writer import DatasetReader, LeRobotEpisodeWriter
from scripts.collect_demos import collect_demos

ROOT = Path(__file__).resolve().parent.parent


def test_dataset_writer_discards_failures_and_validates_lerobot_contract(tmp_path: Path) -> None:
    spec = load_robot_spec(ROOT / "robot_spec.yaml")
    ds_dir = tmp_path / "ds_approach"
    res = collect_demos(
        task="approach",
        num_demos=3,
        randomization="light",
        output_dir=ds_dir,
        seed=42,
        render_camera=True,
    )
    assert res["saved_episodes"] == 3
    assert res["attempted_episodes"] >= 3
    assert res["demos_per_day"] > 0.0

    summary = DatasetReader().validate(ds_dir, spec)
    assert summary["num_episodes"] == 3
    assert summary["total_frames"] > 0
    assert summary["task_name"] == "approach"

    records = EpisodeLogger(ds_dir / "attempts.jsonl").read_all()
    assert len(records) == res["attempted_episodes"]
    assert all(r.split == "train" and r.task == "approach" for r in records)

    # Verify discard_episode drops buffered frames without polluting the dataset
    ds_discard = tmp_path / "ds_discard"
    writer = LeRobotEpisodeWriter(ds_discard, spec, task_name="approach")
    writer.start_episode()
    h, w = spec.sensors.head_camera.resolution
    writer.add_frame(
        image=np.zeros((h, w, 3), dtype=np.uint8),
        state=np.zeros((8,), dtype=np.float32),
        action=np.zeros((4,), dtype=np.float32),
        timestamp_s=0.0,
    )
    writer.discard_episode()
    writer.finalize()
    assert DatasetReader().validate(ds_discard, spec)["num_episodes"] == 0


def test_dataset_writer_enforces_contract_and_rejects_privileged_and_failures(
    tmp_path: Path,
) -> None:
    spec = load_robot_spec(ROOT / "robot_spec.yaml")
    h, w = spec.sensors.head_camera.resolution
    good_img = np.zeros((h, w, 3), dtype=np.uint8)
    good_state = np.zeros((8,), dtype=np.float32)
    good_action = np.zeros((4,), dtype=np.float32)

    ds_dir = tmp_path / "ds_contract"
    writer = LeRobotEpisodeWriter(ds_dir, spec, task_name="approach")
    writer.start_episode()

    with pytest.raises(ValueError):
        writer.add_frame(np.zeros((h, w, 4), dtype=np.uint8), good_state, good_action, 0.0)
    with pytest.raises(ValueError):
        writer.add_frame(np.zeros((h, w, 3), dtype=np.float32), good_state, good_action, 0.0)
    with pytest.raises(ValueError):
        writer.add_frame(good_img, np.zeros((7,), dtype=np.float32), good_action, 0.0)
    with pytest.raises(ValueError):
        bad_state = good_state.copy()
        bad_state[0] = np.nan
        writer.add_frame(good_img, bad_state, good_action, 0.0)
    with pytest.raises(ValueError):
        writer.add_frame(good_img, good_state, np.full((4,), 1.5, dtype=np.float32), 0.0)
    with pytest.raises(ValueError):
        bad_act = good_action.copy()
        bad_act[1] = np.nan
        writer.add_frame(good_img, good_state, bad_act, 0.0)
    with pytest.raises(ValueError):
        writer.add_frame(good_img, good_state, good_action, -0.1)

    with pytest.raises(ValueError):
        writer.commit_episode({"success": True})

    writer.add_frame(good_img, good_state, good_action, 0.1)
    with pytest.raises(ValueError):
        writer.add_frame(good_img, good_state, good_action, 0.05)

    with pytest.raises(ValueError):
        writer.commit_episode({"success": False})
    with pytest.raises(ValueError):
        writer.commit_episode({"success": True, "nested": {"privileged_state": 1}})

    ep_idx = writer.commit_episode({"success": True, "seed": 123})
    assert ep_idx == 0
    writer.finalize()

    ep_path = ds_dir / "episodes" / "episode_000000.npz"
    with np.load(ep_path, allow_pickle=False) as loaded:
        tampered = {k: loaded[k] for k in loaded.files}
    tampered["privileged_pose"] = np.zeros((1, 3), dtype=np.float32)
    with ep_path.open("wb") as fh:
        np.savez(fh, **tampered)
    with pytest.raises(ValueError, match="privileged"):
        DatasetReader().validate(ds_dir, spec)

    # Restore clean npz and tamper meta/episodes.jsonl with success=False
    del tampered["privileged_pose"]
    with ep_path.open("wb") as fh:
        np.savez(fh, **tampered)
    ep_meta_path = ds_dir / "meta" / "episodes.jsonl"
    rec = json.loads(ep_meta_path.read_text(encoding="utf-8").strip())
    rec["success"] = False
    ep_meta_path.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="success"):
        DatasetReader().validate(ds_dir, spec)


def test_collect_demos_push_to_and_multiprocessing_workers(tmp_path: Path) -> None:
    spec = load_robot_spec(ROOT / "robot_spec.yaml")
    ds_push = tmp_path / "ds_push"
    res = collect_demos(
        task="push_to",
        num_demos=2,
        randomization="none",
        output_dir=ds_push,
        seed=7,
        workers=2,
        render_camera=False,
    )
    assert res["saved_episodes"] == 2
    assert res["workers"] == 2
    summary = DatasetReader().validate(ds_push, spec)
    assert summary["num_episodes"] == 2
    assert summary["total_frames"] > 0


def test_motion_learned_architecture_boundary() -> None:
    forbidden = {"mujoco", "serial", "socket", "sim", "torch", "lerobot"}
    for py_file in (ROOT / "motion" / "learned").rglob("*.py"):
        src = py_file.read_text(encoding="utf-8")
        assert "privileged" not in src or "assert_no_privileged" in src
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = {node.module.split(".")[0]}
            else:
                names = set()
            assert not (names & forbidden), (
                f"{py_file} imports forbidden module {names & forbidden}"
            )
