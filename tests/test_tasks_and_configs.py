import json
from pathlib import Path

import pytest
import yaml

from interface.experiment_log import (
    EpisodeLogger,
    EpisodeRecord,
    FailureReason,
    compute_file_sha256,
)

ROOT = Path(__file__).resolve().parent.parent


def test_randomization_configs_exist_and_have_expected_sections() -> None:
    expected_keys = {
        "camera",
        "lighting",
        "textures",
        "physics",
        "actuation",
        "latency_ms",
        "sensors",
    }
    for name in ("none.yaml", "light.yaml", "full.yaml"):
        path = ROOT / "configs" / "randomization" / name
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert expected_keys.issubset(cfg.keys()), f"{name} missing keys"

    full = yaml.safe_load(
        (ROOT / "configs" / "randomization" / "full.yaml").read_text(encoding="utf-8")
    )
    assert full["latency_ms"] == [50, 150]
    assert full["physics"]["wheel_friction"] == [0.6, 1.4]
    assert full["sensors"]["tof_noise_std_m"] == [0.001, 0.008]


def test_tasks_yaml_matches_spec_thresholds() -> None:
    tasks = yaml.safe_load(
        (ROOT / "configs" / "tasks" / "tasks.yaml").read_text(encoding="utf-8")
    )
    assert tasks["tasks"]["approach"]["success"]["max_distance_m"] == pytest.approx(0.08)
    assert tasks["tasks"]["approach"]["success"]["max_heading_err_deg"] == pytest.approx(20.0)
    assert tasks["tasks"]["approach"]["timeout_s"] == pytest.approx(20.0)
    assert tasks["tasks"]["push_to"]["success"]["goal_radius_m"] == pytest.approx(0.04)
    assert tasks["tasks"]["push_to"]["timeout_s"] == pytest.approx(40.0)
    assert tasks["tasks"]["look_at"]["success"]["center_tolerance_ratio"] == pytest.approx(0.10)
    assert set(tasks["failure_reasons"]) == {
        "timeout",
        "fell_off",
        "lost_target",
        "collision",
        "other",
    }


def test_frozen_test_sets_checksum_and_disjointness() -> None:
    tasks_dir = ROOT / "configs" / "tasks"
    seen = json.loads((tasks_dir / "test_seen.json").read_text(encoding="utf-8"))
    unseen = json.loads((tasks_dir / "test_unseen.json").read_text(encoding="utf-8"))
    real = yaml.safe_load((tasks_dir / "test_real.yaml").read_text(encoding="utf-8"))
    checksums = json.loads((tasks_dir / "checksums.json").read_text(encoding="utf-8"))

    assert len(seen["scenarios"]) == 200
    assert len(unseen["scenarios"]) == 200
    assert len(real["scenarios"]) == 30

    seen_seeds = {s["seed"] for s in seen["scenarios"]}
    unseen_seeds = {s["seed"] for s in unseen["scenarios"]}
    assert len(seen_seeds) == 200 and len(unseen_seeds) == 200
    assert seen_seeds.isdisjoint(unseen_seeds)

    seen_objects = {s["object_id"] for s in seen["scenarios"]}
    unseen_objects = {s["object_id"] for s in unseen["scenarios"]}
    assert seen_objects.isdisjoint(unseen_objects)

    seen_textures = {s["table_texture"] for s in seen["scenarios"]}
    unseen_textures = {s["table_texture"] for s in unseen["scenarios"]}
    assert seen_textures.isdisjoint(unseen_textures)

    seen_lighting = {s["lighting"] for s in seen["scenarios"]}
    unseen_lighting = {s["lighting"] for s in unseen["scenarios"]}
    assert seen_lighting.isdisjoint(unseen_lighting)

    # C1: Enforce minimum non-degenerate separation and OOD spatial coverage
    import math

    for split_data in (seen, unseen):
        for s in split_data["scenarios"]:
            rx, ry = s["robot_start"]["x"], s["robot_start"]["y"]
            ox, oy = s["object_pos"]["x"], s["object_pos"]["y"]
            assert math.hypot(ox - rx, oy - ry) >= 0.14, f"{s['id']} spawns robot too close"
            if s["task"] == "push_to":
                gx, gy = s["goal_zone"]["x"], s["goal_zone"]["y"]
                assert math.hypot(gx - ox, gy - oy) >= 0.12, f"{s['id']} spawns object in goal"

    # Unseen must include wider OOD yaw angles beyond seen's [-45, 45]
    seen_max_yaw = max(abs(s["robot_start"]["yaw_deg"]) for s in seen["scenarios"])
    unseen_max_yaw = max(abs(s["robot_start"]["yaw_deg"]) for s in unseen["scenarios"])
    assert seen_max_yaw <= 45.0
    assert unseen_max_yaw > 60.0

    assert compute_file_sha256(tasks_dir / "test_seen.json") == checksums["test_seen.json"]
    assert compute_file_sha256(tasks_dir / "test_unseen.json") == checksums["test_unseen.json"]


def test_verify_rejects_missing_checksum_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.generate_frozen_tests as gen

    (tmp_path / "checksums.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(gen, "TASKS_DIR", tmp_path)
    assert gen.verify() == 1


def test_episode_logger_requires_reproducibility_fields(tmp_path: Path) -> None:
    log_path = tmp_path / "episodes.jsonl"
    logger = EpisodeLogger(log_path)
    rec = EpisodeRecord(
        episode_id="ep_001",
        task="approach",
        split="test_seen",
        seed=10001,
        git_commit="abc1234",
        config_hash="deadbeef",
        start_pose={"x": 0.0, "y": 0.0, "yaw_deg": 0.0},
        object_id="mug_red",
        lighting="neutral_5000k",
        success=False,
        duration_s=20.0,
        reflex_triggers=2,
        failure_reason=FailureReason.TIMEOUT,
    )
    logger.log(rec)
    loaded = logger.read_all()
    assert len(loaded) == 1 and loaded[0] == rec

    # Failure without failure_reason -> error
    with pytest.raises(ValueError):
        EpisodeRecord(**{**rec.model_dump(), "failure_reason": None})

    # Success with failure_reason -> error
    with pytest.raises(ValueError):
        EpisodeRecord(**{**rec.model_dump(), "success": True})

    # Empty or whitespace-only config_hash / git_commit -> error (Rule 5, I3)
    with pytest.raises(ValueError):
        EpisodeRecord(**{**rec.model_dump(), "config_hash": ""})
    with pytest.raises(ValueError):
        EpisodeRecord(**{**rec.model_dump(), "git_commit": "    "})

    # Non-finite floats in duration_s or dict fields -> error (I3)
    with pytest.raises(ValueError):
        EpisodeRecord(**{**rec.model_dump(), "duration_s": float("inf")})
    with pytest.raises(ValueError):
        EpisodeRecord(**{**rec.model_dump(), "start_pose": {"x": float("nan")}})
