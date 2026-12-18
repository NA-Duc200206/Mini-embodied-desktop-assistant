"""Tests for the Phase 2 reproducible evaluation harness on frozen splits."""

from __future__ import annotations

from pathlib import Path

import pytest

from interface.experiment_log import EpisodeLogger
from scripts.evaluate_phase2 import (
    available_agents,
    evaluate_policy_on_split,
    run_phase2_evaluation,
)


def test_evaluate_policy_on_split_logs_valid_episode_records(tmp_path: Path) -> None:
    log_file = tmp_path / "approach_expert_seen.jsonl"
    summary = evaluate_policy_on_split(
        agent_name="approach_expert",
        split_name="test_seen",
        randomization="none",
        limit=5,
        log_path=log_file,
    )
    assert summary["total"] == 5
    assert 0.0 <= summary["success_rate"] <= 1.0
    records = EpisodeLogger(log_file).read_all()
    assert len(records) == 5
    assert all(r.split == "test_seen" and len(r.git_commit) >= 4 for r in records)


def test_run_phase2_evaluation_writes_logs_and_markdown_summary(tmp_path: Path) -> None:
    logs_dir = tmp_path / "logs"
    summary_md = tmp_path / "summary.md"
    result = run_phase2_evaluation(
        splits=("test_seen", "test_unseen"),
        randomization="none",
        limit=2,
        output_dir=logs_dir,
        summary_path=summary_md,
        agents=("approach_expert", "push_to_expert"),
    )
    assert len(result["results"]) == 4
    text = summary_md.read_text(encoding="utf-8")
    for token in ("approach_expert", "push_to_expert", "test_seen", "test_unseen", "Failure"):
        assert token in text

    for agent in ("approach_expert", "push_to_expert"):
        for split in ("test_seen", "test_unseen"):
            log_file = logs_dir / f"{agent}_{split}.jsonl"
            assert log_file.exists()
            records = EpisodeLogger(log_file).read_all()
            assert len(records) == 2


def test_evaluate_policy_rejects_invalid_agent_and_split(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="agent"):
        evaluate_policy_on_split(
            agent_name="unknown_agent",
            split_name="test_seen",
            limit=1,
            log_path=tmp_path / "bad.jsonl",
        )
    with pytest.raises(ValueError, match="split"):
        evaluate_policy_on_split(
            agent_name="approach_expert",
            split_name="test_real",  # type: ignore[arg-type]
            limit=1,
            log_path=tmp_path / "bad_split.jsonl",
        )


def test_classic_agents_lazy_loading_behavior(tmp_path: Path) -> None:
    avail = available_agents()
    assert "approach_expert" in avail and "push_to_expert" in avail
    if "look_at_pid" in avail:
        look_summary = evaluate_policy_on_split(
            agent_name="look_at_pid",
            split_name="test_seen",
            randomization="none",
            limit=1,
            log_path=tmp_path / "look_at.jsonl",
        )
        assert "mean_pct_time_centered" in look_summary["look_at_metrics"]
        vs_summary = evaluate_policy_on_split(
            agent_name="visual_servoing_approach",
            split_name="test_seen",
            randomization="none",
            limit=1,
            log_path=tmp_path / "vs.jsonl",
        )
        assert vs_summary["total"] == 1
    else:
        with pytest.raises(ImportError):
            evaluate_policy_on_split(
                agent_name="look_at_pid",
                split_name="test_seen",
                limit=1,
                log_path=tmp_path / "look_at.jsonl",
            )
