"""Unit tests for the Q1 scaling study orchestrator, CSV aggregator, and Go/No-Go checks."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from interface.experiment_log import EpisodeLogger, EpisodeRecord, FailureReason
from interface.spec import RobotSpec
from interface.types import ActionChunk, Observation
from motion.learned.trainer import TrainConfig
from scripts.run_scaling_study import (
    SCALING_CSV_COLUMNS,
    aggregate_from_eval_logs,
    evaluate_checkpoint2_go_no_go,
    parse_split_label,
    read_scaling_csv,
    resolve_raw_npz_dir,
    run_scaling_study,
)
from scripts.run_scaling_study import (
    main as scaling_main,
)

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = ROOT / "scripts" / "run_scaling_study.py"
SPEC_PATH = ROOT / "robot_spec.yaml"


class _ZeroSkillPolicy:
    """Fast deterministic dummy policy emitting zero action chunks."""

    def __init__(self, spec: RobotSpec) -> None:
        self._spec = spec
        self.config_hash = "d" * 64
        self.inference_times_ms: list[float] = []

    @property
    def mean_inference_ms(self) -> float:
        return 1.25

    def reset(self) -> None:
        pass

    def predict_chunk(self, obs: Observation) -> ActionChunk:
        del obs
        return ActionChunk(
            actions=np.zeros((1, len(self._spec.policy_action_names())), dtype=np.float32),
            hz=float(self._spec.control.policy_hz),
            chunk_id=0,
        )


def _fake_train_fn(
    *,
    config: TrainConfig,
    dataset_dir: Path,
    output_dir: Path,
    repo_id: str | None,
    spec_path: Path,
    device: str,
    resume_from: str | None,
) -> dict[str, Any]:
    del dataset_dir, spec_path, device, resume_from
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "policy_type": config.policy_type,
        "task": config.task,
        "seed": config.seed,
        "git_commit": "abc1234",
        "config_hash": "b" * 64,
        "repo_id": repo_id or f"local/{config.task}",
        "completed_steps": config.steps,
        "final_loss": 0.123456,
        "wall_time_s": 42.5,
        "peak_vram_mb": 1024.75,
        "config": config.model_dump(mode="json"),
    }
    (output_dir / "train_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    return manifest


def _make_record(
    *,
    ep_id: str,
    task: str,
    split: str,
    seed: int,
    success: bool,
    failure_reason: FailureReason | None = None,
    robot_fell: bool = False,
    conflict_ep: bool = False,
    latency_ms: float = 150.0,
) -> EpisodeRecord:
    return EpisodeRecord(
        episode_id=ep_id,
        task=task,  # type: ignore[arg-type]
        split=split,  # type: ignore[arg-type]
        seed=seed,
        git_commit="abc1234",
        config_hash="c" * 64,
        start_pose={"x": 0.0, "y": 0.0, "yaw_deg": 0.0},
        object_id="mug_red",
        lighting="full",
        success=success,
        duration_s=5.0,
        reflex_triggers=1 if conflict_ep else 0,
        failure_reason=failure_reason,
        extra_metrics={
            "robot_fell": 1.0 if robot_fell else 0.0,
            "reflex_conflict_episode": 1.0 if conflict_ep else 0.0,
            "episode_latency_ms": latency_ms,
        },
    )


def test_run_scaling_study_has_no_top_level_gpu_imports() -> None:
    tree = ast.parse(SCRIPT_PATH.read_text(encoding="utf-8"), filename=str(SCRIPT_PATH))
    forbidden = {"torch", "lerobot", "serial", "socket"}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                assert root_mod not in forbidden, f"Forbidden top-level import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            root_mod = node.module.split(".")[0]
            assert root_mod not in forbidden, f"Forbidden top-level import: {node.module}"


def test_parse_split_label_variants() -> None:
    assert parse_split_label("1k") == 1000
    assert parse_split_label("3K") == 3000
    assert parse_split_label("10000") == 10000
    assert parse_split_label(3000) == 3000
    with pytest.raises(ValueError):
        parse_split_label("0k")
    with pytest.raises(ValueError):
        parse_split_label("abc")


def test_staged_scaling_run_upserts_csv_and_overwrites_stale_jsonl(tmp_path: Path) -> None:
    lr_root = tmp_path / "lerobot"
    ckpt_root = tmp_path / "runs"
    log_dir = tmp_path / "eval_logs"
    csv_path = tmp_path / "phase3_scaling.csv"

    # Pre-create converted LeRobot sentinel dirs for approach 1k, approach 3k, push_to 3k
    for sub in ("approach_1k", "approach_3k", "push_to_3k"):
        meta = lr_root / sub / "meta"
        meta.mkdir(parents=True)
        (meta / "info.json").write_text("{}", encoding="utf-8")

    # Stage 1: fail-fast approach 1k
    res1 = run_scaling_study(
        tasks=("approach",),
        splits=(1000,),
        lerobot_root=lr_root,
        checkpoint_root=ckpt_root,
        log_dir=log_dir,
        csv_path=csv_path,
        eval_randomization="none",
        eval_limit=2,
        render_camera=False,
        spec_path=SPEC_PATH,
        config_overrides={"steps": 100},
        train_fn=_fake_train_fn,
        policy_factory=lambda ckpt, spec, cfg: _ZeroSkillPolicy(spec),
    )
    assert res1["total_csv_rows"] == 2
    rows1 = read_scaling_csv(csv_path)
    assert tuple(rows1[0].keys()) == SCALING_CSV_COLUMNS
    assert len(rows1) == 2
    assert all(row["train_config_hash"] == "b" * 64 for row in rows1)
    assert all(row["episodes"] == "2" for row in rows1)
    for sp in ("test_seen", "test_unseen"):
        jsonl = log_dir / f"phase3_q1_act_approach_1k_{sp}.jsonl"
        assert len(EpisodeLogger(jsonl).read_all()) == 2

    # Re-run approach 1k: CSV must stay 2 rows and JSONL must NOT duplicate to 4
    res_rerun = run_scaling_study(
        tasks=("approach",),
        splits=(1000,),
        lerobot_root=lr_root,
        checkpoint_root=ckpt_root,
        log_dir=log_dir,
        csv_path=csv_path,
        eval_randomization="none",
        eval_limit=2,
        render_camera=False,
        spec_path=SPEC_PATH,
        config_overrides={"steps": 100},
        train_fn=_fake_train_fn,
        policy_factory=lambda ckpt, spec, cfg: _ZeroSkillPolicy(spec),
    )
    assert res_rerun["total_csv_rows"] == 2
    for sp in ("test_seen", "test_unseen"):
        jsonl = log_dir / f"phase3_q1_act_approach_1k_{sp}.jsonl"
        assert len(EpisodeLogger(jsonl).read_all()) == 2

    # Stage 2: add approach 3k + push_to 3k -> 6 sorted rows preserving approach 1k
    res2 = run_scaling_study(
        tasks=("approach", "push_to"),
        splits=(3000,),
        lerobot_root=lr_root,
        checkpoint_root=ckpt_root,
        log_dir=log_dir,
        csv_path=csv_path,
        eval_randomization="none",
        eval_limit=2,
        render_camera=False,
        spec_path=SPEC_PATH,
        config_overrides={"steps": 100},
        train_fn=_fake_train_fn,
        policy_factory=lambda ckpt, spec, cfg: _ZeroSkillPolicy(spec),
    )
    assert res2["total_csv_rows"] == 6
    rows2 = read_scaling_csv(csv_path)
    keys = [(r["policy_type"], r["task"], int(r["num_demos"]), r["eval_split"]) for r in rows2]
    assert keys == [
        ("act", "approach", 1000, "test_seen"),
        ("act", "approach", 1000, "test_unseen"),
        ("act", "approach", 3000, "test_seen"),
        ("act", "approach", 3000, "test_unseen"),
        ("act", "push_to", 3000, "test_seen"),
        ("act", "push_to", 3000, "test_unseen"),
    ]


def test_auto_convert_from_raw_npz_when_lerobot_dir_missing(tmp_path: Path) -> None:
    raw_root = tmp_path / "demos"
    lr_root = tmp_path / "lerobot"
    ckpt_root = tmp_path / "runs"
    log_dir = tmp_path / "eval_logs"
    csv_path = tmp_path / "phase3_scaling.csv"

    raw_meta = raw_root / "approach_1000" / "meta"
    raw_meta.mkdir(parents=True)
    (raw_meta / "info.json").write_text(json.dumps({"total_episodes": 1000}), encoding="utf-8")
    # Larger raw dir should NOT be preferred over exact 1000 match
    raw_10k_meta = raw_root / "approach_10k" / "meta"
    raw_10k_meta.mkdir(parents=True)
    (raw_10k_meta / "info.json").write_text(json.dumps({"total_episodes": 10000}), encoding="utf-8")

    assert resolve_raw_npz_dir(raw_root, "approach", 1000) == raw_root / "approach_1000"
    assert resolve_raw_npz_dir(raw_root, "approach", 3000) == raw_root / "approach_10k"

    convert_calls: list[dict[str, Any]] = []

    def _fake_convert(**kwargs: Any) -> dict[str, Any]:
        convert_calls.append(kwargs)
        target = Path(kwargs["target_dir"]) / "meta"
        target.mkdir(parents=True, exist_ok=True)
        (target / "info.json").write_text("{}", encoding="utf-8")
        return {"num_episodes": int(kwargs["max_episodes"])}

    run_scaling_study(
        tasks=("approach",),
        splits=(1000,),
        lerobot_root=lr_root,
        raw_root=raw_root,
        checkpoint_root=ckpt_root,
        log_dir=log_dir,
        csv_path=csv_path,
        eval_randomization="none",
        eval_limit=1,
        render_camera=False,
        spec_path=SPEC_PATH,
        config_overrides={"steps": 50},
        convert_fn=_fake_convert,
        train_fn=_fake_train_fn,
        policy_factory=lambda ckpt, spec, cfg: _ZeroSkillPolicy(spec),
    )

    assert len(convert_calls) == 1
    assert convert_calls[0]["source_dir"] == raw_root / "approach_1000"
    assert convert_calls[0]["target_dir"] == lr_root / "approach_1k"
    assert convert_calls[0]["max_episodes"] == 1000


def test_aggregate_from_eval_logs_rebuilds_csv_and_gate(tmp_path: Path) -> None:
    log_dir = tmp_path / "eval_logs"
    ckpt_root = tmp_path / "runs"
    csv_path = tmp_path / "phase3_scaling.csv"

    ckpt_dir = ckpt_root / "act_approach_1k"
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / "train_manifest.json").write_text(
        json.dumps(
            {
                "policy_type": "act",
                "task": "approach",
                "seed": 42,
                "git_commit": "abc1234",
                "config_hash": "e" * 64,
                "completed_steps": 50000,
                "final_loss": 0.05,
                "wall_time_s": 120.0,
                "peak_vram_mb": 2048.5,
                "config": {
                    "batch_size": 32,
                    "lr": 1e-4,
                    "image_size": 224,
                    "chunk_len": 10,
                    "use_proprio": True,
                    "vision_backbone": "resnet18",
                },
            }
        ),
        encoding="utf-8",
    )

    seen_logger = EpisodeLogger(log_dir / "phase3_q1_act_approach_1k_test_seen.jsonl")
    for idx in range(4):
        seen_logger.log(
            _make_record(ep_id=f"seen_{idx}", task="approach", split="test_seen", seed=idx,
                         success=True)
        )

    unseen_logger = EpisodeLogger(log_dir / "phase3_q1_act_approach_1k_test_unseen.jsonl")
    unseen_logger.log(
        _make_record(ep_id="u0", task="approach", split="test_unseen", seed=10, success=True)
    )
    unseen_logger.log(
        _make_record(ep_id="u1", task="approach", split="test_unseen", seed=11, success=True)
    )
    unseen_logger.log(
        _make_record(
            ep_id="u2",
            task="approach",
            split="test_unseen",
            seed=12,
            success=False,
            failure_reason=FailureReason.TIMEOUT,
            conflict_ep=True,
        )
    )
    unseen_logger.log(
        _make_record(
            ep_id="u3",
            task="approach",
            split="test_unseen",
            seed=13,
            success=False,
            failure_reason=FailureReason.FELL_OFF,
            robot_fell=True,
        )
    )

    rows = aggregate_from_eval_logs(
        log_dir,
        checkpoint_root=ckpt_root,
        csv_path=csv_path,
        spec_path=SPEC_PATH,
    )
    assert len(rows) == 2
    csv_rows = read_scaling_csv(csv_path)
    assert len(csv_rows) == 2
    by_split = {r["eval_split"]: r for r in csv_rows}

    seen = by_split["test_seen"]
    assert seen["episodes"] == "4"
    assert float(seen["success_rate"]) == pytest.approx(1.0)
    assert seen["train_config_hash"] == "e" * 64

    unseen = by_split["test_unseen"]
    assert unseen["episodes"] == "4"
    assert float(unseen["success_rate"]) == pytest.approx(0.5)
    assert unseen["robot_falls"] == "1"
    assert float(unseen["reflex_conflict_rate"]) == pytest.approx(0.25)
    assert unseen["fail_timeout"] == "1"
    assert unseen["fail_fell_off"] == "1"
    assert unseen["gate_passed"] == "false"


def test_checkpoint2_go_no_go_verdicts() -> None:
    def _row(
        task: str,
        num_demos: int,
        success_rate: float,
        *,
        episodes: int = 100,
        falls: int = 0,
        conflict: float = 0.01,
        gate_passed: str = "true",
    ) -> dict[str, Any]:
        return {
            "policy_type": "act",
            "task": task,
            "num_demos": num_demos,
            "eval_split": "test_unseen",
            "eval_randomization": "full",
            "episodes": episodes,
            "success_rate": success_rate,
            "robot_falls": falls,
            "reflex_conflict_rate": conflict,
            "gate_passed": gate_passed,
        }

    # Case A: only 1k present -> INCOMPLETE
    verdict_a = evaluate_checkpoint2_go_no_go(
        [_row("approach", 1000, 0.90), _row("push_to", 1000, 0.70)],
        spec_path=SPEC_PATH,
    )
    assert verdict_a["status"] == "INCOMPLETE"

    # Case B: both 10k pass -> GO_ACT
    verdict_b = evaluate_checkpoint2_go_no_go(
        [_row("approach", 10000, 0.85, conflict=0.02), _row("push_to", 10000, 0.65, conflict=0.01)],
        spec_path=SPEC_PATH,
    )
    assert verdict_b["status"] == "GO_ACT"

    # Case C: push_to 10k misses threshold -> NO_GO_TRIGGER_DIFFUSION
    verdict_c = evaluate_checkpoint2_go_no_go(
        [
            _row("approach", 10000, 0.85),
            _row("push_to", 10000, 0.55, gate_passed="false"),
        ],
        spec_path=SPEC_PATH,
    )
    assert verdict_c["status"] == "NO_GO_TRIGGER_DIFFUSION"


def test_cli_dry_run_and_go_no_go_flags(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc1 = scaling_main(["--tasks", "approach", "--splits", "1000", "--dry-run"])
    assert rc1 == 0
    payload1 = json.loads(capsys.readouterr().out)
    assert payload1["dry_run"] is True
    assert len(payload1["runs"]) == 1
    assert payload1["runs"][0]["run_tag"] == "phase3_q1_act_approach_1k"
    assert len(payload1["runs"][0]["config_hash"]) == 64

    rc2 = scaling_main(
        [
            "--tasks",
            "approach",
            "push_to",
            "--splits",
            "1000",
            "3000",
            "10000",
            "--dry-run",
        ]
    )
    assert rc2 == 0
    payload2 = json.loads(capsys.readouterr().out)
    assert len(payload2["runs"]) == 6
    tags = [r["run_tag"] for r in payload2["runs"]]
    assert tags == [
        "phase3_q1_act_approach_1k",
        "phase3_q1_act_approach_3k",
        "phase3_q1_act_approach_10k",
        "phase3_q1_act_push_to_1k",
        "phase3_q1_act_push_to_3k",
        "phase3_q1_act_push_to_10k",
    ]

    # --check-go-no-go on missing CSV exits cleanly with INCOMPLETE
    rc3 = scaling_main(
        ["--csv-path", str(tmp_path / "missing.csv"), "--check-go-no-go"]
    )
    assert rc3 == 0
    verdict = json.loads(capsys.readouterr().out)
    assert verdict["status"] == "INCOMPLETE"
