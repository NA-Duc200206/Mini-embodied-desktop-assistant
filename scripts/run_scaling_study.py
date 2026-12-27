"""Q1 scaling study orchestrator, CSV aggregator, and Checkpoint 2 Go/No-Go evaluator."""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import shlex
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from interface.experiment_log import EpisodeLogger, FailureReason, compute_file_sha256
from interface.spec import RobotSpec, load_robot_spec
from motion.learned.act_adapter import ACTPolicyAdapter, load_train_manifest
from motion.learned.dataset_writer import _atomic_write_text
from motion.learned.lerobot_bridge import convert_npz_dataset_to_lerobot
from motion.learned.policy_runner import (
    PolicyEvalEvidence,
    SimToRealGateThresholds,
    evaluate_sim_to_real_gate,
)
from motion.learned.trainer import (
    TrainConfig,
    apply_config_overrides,
    compute_train_config_hash,
    load_train_config,
    train_policy,
)
from scripts.evaluate_phase3 import evaluate_phase3_and_gate, verify_frozen_checksums
from sim.envs.base_env import _resolve_randomization

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_SPEC_PATH = _REPO_ROOT / "robot_spec.yaml"
_DEFAULT_TRAIN_CONFIG_DIR = _REPO_ROOT / "configs" / "train"

DEFAULT_TASKS: tuple[Literal["approach", "push_to"], ...] = ("approach", "push_to")
DEFAULT_SCALING_SPLITS: tuple[int, ...] = (1000, 3000, 10000)
DEFAULT_EVAL_SPLITS: tuple[Literal["test_seen", "test_unseen"], ...] = (
    "test_seen",
    "test_unseen",
)

SCALING_CSV_COLUMNS: tuple[str, ...] = (
    "policy_type",
    "task",
    "num_demos",
    "split_label",
    "eval_split",
    "eval_randomization",
    "seed",
    "steps",
    "batch_size",
    "lr",
    "image_size",
    "chunk_len",
    "use_proprio",
    "vision_backbone",
    "final_loss",
    "train_wall_time_s",
    "peak_vram_mb",
    "episodes",
    "successes",
    "success_rate",
    "robot_falls",
    "reflex_conflict_episodes",
    "reflex_conflict_rate",
    "total_reflex_triggers",
    "mean_duration_s",
    "mean_inference_ms",
    "fail_timeout",
    "fail_fell_off",
    "fail_lost_target",
    "fail_collision",
    "fail_other",
    "gate_passed",
    "gate_reasons",
    "git_commit",
    "train_config_hash",
    "eval_config_hash",
    "log_path",
)

_EVAL_LOG_PATTERN = re.compile(
    r"^phase3_q1_(act|diffusion)_(approach|push_to)_([0-9]+k?)_(test_seen|test_unseen)\.jsonl$"
)


def default_train_config_path(
    policy_type: Literal["act", "diffusion"],
    task: Literal["approach", "push_to"],
) -> Path:
    """Return the default YAML training config path for a `(policy_type, task)` pair."""
    if policy_type == "diffusion":
        return _DEFAULT_TRAIN_CONFIG_DIR / "diffusion_fallback.yaml"
    if task == "approach":
        return _DEFAULT_TRAIN_CONFIG_DIR / "act_approach.yaml"
    if task == "push_to":
        return _DEFAULT_TRAIN_CONFIG_DIR / "act_push_to.yaml"
    raise ValueError(f"Unsupported task '{task}'; expected 'approach' or 'push_to'")


def format_split_label(num_demos: int) -> str:
    """Format a demo count as a compact label (e.g., `1000 -> '1k'`)."""
    if num_demos < 1:
        raise ValueError(f"num_demos must be >= 1, got {num_demos}")
    if num_demos >= 1000 and num_demos % 1000 == 0:
        return f"{num_demos // 1000}k"
    return str(num_demos)


def parse_split_label(label: str | int) -> int:
    """Parse a split label such as `'1k'`, `'3k'`, `'10k'`, or `'1000'` into an int."""
    if isinstance(label, int) and not isinstance(label, bool):
        if label < 1:
            raise ValueError(f"Split count must be >= 1, got {label}")
        return label
    text = str(label).strip().lower()
    if not text:
        raise ValueError("Split label must not be empty")
    if text.endswith("k"):
        prefix = text[:-1]
        if not prefix.isdigit():
            raise ValueError(f"Invalid split label: {label!r}")
        value = int(prefix) * 1000
    elif text.isdigit():
        value = int(text)
    else:
        raise ValueError(f"Invalid split label: {label!r}")
    if value < 1:
        raise ValueError(f"Split count must be >= 1, got {label!r}")
    return value


def resolve_lerobot_dataset_dir(lerobot_root: Path, task: str, num_demos: int) -> Path:
    """Locate the converted LeRobot directory for `(task, num_demos)`, or return canonical path."""
    label = format_split_label(num_demos)
    for candidate in (
        lerobot_root / f"{task}_{label}",
        lerobot_root / f"{task}_{num_demos}",
    ):
        if candidate.exists():
            return candidate
    return lerobot_root / f"{task}_{label}"


def _read_raw_total_episodes(raw_dir: Path) -> int | None:
    info_path = raw_dir / "meta" / "info.json"
    if not info_path.is_file():
        return None
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    raw_total = info.get("total_episodes")
    if isinstance(raw_total, int) and not isinstance(raw_total, bool):
        return raw_total
    if isinstance(raw_total, str) and raw_total.isdigit():
        return int(raw_total)
    return None


def resolve_raw_npz_dir(raw_root: Path | None, task: str, num_demos: int) -> Path | None:
    """Return the smallest raw `.npz` directory for `task` with at least `num_demos` episodes."""
    if raw_root is None or not raw_root.exists():
        return None
    label = format_split_label(num_demos)
    priority_names = (
        f"{task}_{num_demos}",
        f"{task}_{label}",
        f"{task}_10k",
        f"{task}_10000",
        task,
    )
    seen: set[Path] = set()
    candidates: list[tuple[int, int, Path]] = []

    for idx, name in enumerate(priority_names):
        cand = raw_root / name
        if not cand.is_dir():
            continue
        resolved = cand.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        total = _read_raw_total_episodes(cand)
        if total is not None and total >= num_demos:
            candidates.append((total, idx, cand))

    extra_priority = len(priority_names)
    for cand in sorted(raw_root.glob(f"{task}_*")):
        if not cand.is_dir():
            continue
        resolved = cand.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        total = _read_raw_total_episodes(cand)
        if total is not None and total >= num_demos:
            candidates.append((total, extra_priority, cand))

    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1], item[2].name))
    return candidates[0][2]


def _fmt_float(value: Any, decimals: int) -> str | float:
    if value is None or value == "":
        return ""
    return round(float(value), decimals)


def _fmt_bool(value: Any) -> str:
    if value is None or value == "":
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    text = str(value).strip().lower()
    if text in ("true", "1", "yes"):
        return "true"
    if text in ("false", "0", "no"):
        return "false"
    return str(value)


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("true", "1", "yes")


def _parse_int(value: Any, default: int = 0) -> int:
    if value is None or value == "":
        return default
    return int(float(value))


def _parse_float(value: Any, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    return float(value)


def build_scaling_rows(
    *,
    policy_type: str,
    task: str,
    num_demos: int,
    eval_report: dict[str, Any],
    train_manifest: dict[str, Any] | None = None,
    effective_config: TrainConfig | None = None,
) -> list[dict[str, Any]]:
    """Build normalized `SCALING_CSV_COLUMNS` row dicts for each evaluated split."""
    manifest = train_manifest or {}
    cfg_dict: dict[str, Any] = {}
    if isinstance(manifest.get("config"), dict):
        cfg_dict.update(manifest["config"])
    if effective_config is not None:
        cfg_dict.update(effective_config.model_dump(mode="json"))

    split_label = format_split_label(num_demos)
    gate_passed = bool(eval_report.get("gate_passed", False))
    gate_reasons_raw = eval_report.get("gate_reasons") or []
    gate_reasons = "; ".join(str(r) for r in gate_reasons_raw)
    eval_randomization = str(eval_report.get("randomization", "full"))

    train_config_hash = str(manifest.get("config_hash", "") or "")
    seed = manifest.get("seed", cfg_dict.get("seed", ""))
    steps = manifest.get("completed_steps", cfg_dict.get("steps", ""))
    batch_size = cfg_dict.get("batch_size", "")
    lr = cfg_dict.get("lr", "")
    image_size = cfg_dict.get("image_size", "")
    chunk_len = cfg_dict.get("chunk_len", "")
    use_proprio = _fmt_bool(cfg_dict.get("use_proprio", ""))
    vision_backbone = str(cfg_dict.get("vision_backbone", "") or "")
    final_loss = _fmt_float(manifest.get("final_loss"), 6)
    train_wall_time_s = _fmt_float(manifest.get("wall_time_s"), 3)
    peak_vram_mb = _fmt_float(manifest.get("peak_vram_mb"), 2)

    rows: list[dict[str, Any]] = []
    splits_map = eval_report.get("splits") or {}
    for eval_split, split_res in splits_map.items():
        failure_counts = split_res.get("failure_counts") or {}
        row: dict[str, Any] = {
            "policy_type": str(policy_type),
            "task": str(task),
            "num_demos": int(num_demos),
            "split_label": split_label,
            "eval_split": str(eval_split),
            "eval_randomization": str(split_res.get("randomization", eval_randomization)),
            "seed": seed,
            "steps": steps,
            "batch_size": batch_size,
            "lr": lr,
            "image_size": image_size,
            "chunk_len": chunk_len,
            "use_proprio": use_proprio,
            "vision_backbone": vision_backbone,
            "final_loss": final_loss,
            "train_wall_time_s": train_wall_time_s,
            "peak_vram_mb": peak_vram_mb,
            "episodes": int(split_res.get("episodes", 0)),
            "successes": int(split_res.get("successes", 0)),
            "success_rate": _fmt_float(split_res.get("success_rate", 0.0), 4),
            "robot_falls": int(split_res.get("robot_falls", 0)),
            "reflex_conflict_episodes": int(split_res.get("reflex_conflict_episodes", 0)),
            "reflex_conflict_rate": _fmt_float(split_res.get("reflex_conflict_rate", 0.0), 4),
            "total_reflex_triggers": int(split_res.get("total_reflex_triggers", 0)),
            "mean_duration_s": _fmt_float(split_res.get("mean_duration_s", 0.0), 3),
            "mean_inference_ms": _fmt_float(split_res.get("mean_inference_ms", 0.0), 3),
            "fail_timeout": int(failure_counts.get(FailureReason.TIMEOUT.value, 0)),
            "fail_fell_off": int(failure_counts.get(FailureReason.FELL_OFF.value, 0)),
            "fail_lost_target": int(failure_counts.get(FailureReason.LOST_TARGET.value, 0)),
            "fail_collision": int(failure_counts.get(FailureReason.COLLISION.value, 0)),
            "fail_other": int(failure_counts.get(FailureReason.OTHER.value, 0)),
            "gate_passed": _fmt_bool(gate_passed),
            "gate_reasons": gate_reasons,
            "git_commit": str(split_res.get("git_commit") or manifest.get("git_commit") or ""),
            "train_config_hash": train_config_hash,
            "eval_config_hash": str(split_res.get("config_hash", "") or ""),
            "log_path": str(split_res.get("log_path") or ""),
        }
        rows.append(row)
    return rows


def _row_key(row: dict[str, Any]) -> tuple[str, str, int, str, str]:
    return (
        str(row["policy_type"]),
        str(row["task"]),
        int(row["num_demos"]),
        str(row["eval_split"]),
        str(row["eval_randomization"]),
    )


def read_scaling_csv(csv_path: Path | str) -> list[dict[str, Any]]:
    """Read existing scaling rows from CSV (returns `[]` if the file does not exist)."""
    path = Path(csv_path)
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = [dict(row) for row in reader]
    return rows


def upsert_scaling_csv(
    csv_path: Path | str,
    new_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Upsert rows into `csv_path`, sort deterministically, and write atomically."""
    path = Path(csv_path)
    merged: dict[tuple[str, str, int, str, str], dict[str, Any]] = {}
    for existing in read_scaling_csv(path):
        merged[_row_key(existing)] = existing
    for row in new_rows:
        merged[_row_key(row)] = {col: row.get(col, "") for col in SCALING_CSV_COLUMNS}

    sorted_rows = [merged[key] for key in sorted(merged.keys())]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(SCALING_CSV_COLUMNS), lineterminator="\n")
    writer.writeheader()
    for row in sorted_rows:
        writer.writerow({col: row.get(col, "") for col in SCALING_CSV_COLUMNS})
    _atomic_write_text(path, buf.getvalue())
    return sorted_rows


def _load_eval_summary_meta(
    ckpt_dir: Path | None,
    eval_split: str,
    override_randomization: str | None,
) -> tuple[str | None, float]:
    """Read `eval_randomization` and `mean_inference_ms` from persisted eval summaries."""
    if ckpt_dir is None or not ckpt_dir.is_dir():
        return override_randomization, 0.0
    candidates = sorted(ckpt_dir.glob("eval_summary_*.json"))
    if override_randomization is not None:
        preferred = ckpt_dir / f"eval_summary_{override_randomization}.json"
        if preferred.exists():
            candidates = [preferred]
    for path in candidates:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        rand_name = override_randomization or (
            str(data["randomization"]) if data.get("randomization") else None
        )
        split_entry = (data.get("splits") or {}).get(eval_split) or {}
        inf_ms = float(split_entry.get("mean_inference_ms", 0.0) or 0.0)
        return rand_name, inf_ms
    return override_randomization, 0.0


def _summarize_jsonl_records(jsonl_path: Path) -> dict[str, Any]:
    records = EpisodeLogger(jsonl_path).read_all()
    episodes = len(records)
    successes = 0
    robot_falls = 0
    conflict_episodes = 0
    total_reflex_triggers = 0
    durations_s: list[float] = []
    observed_max_latency_ms = 0.0
    failure_counts: Counter[str] = Counter()
    git_commit = "nogit"
    eval_config_hash = ""

    for rec in records:
        if rec.success:
            successes += 1
        elif rec.failure_reason is not None:
            failure_counts[rec.failure_reason.value] += 1

        extra = rec.extra_metrics
        robot_fell = (
            float(extra.get("robot_fell", 0.0)) > 0.5
            or rec.failure_reason == FailureReason.FELL_OFF
        )
        if robot_fell:
            robot_falls += 1
        if float(extra.get("reflex_conflict_episode", 0.0)) > 0.5:
            conflict_episodes += 1
        observed_max_latency_ms = max(
            observed_max_latency_ms,
            float(extra.get("episode_latency_ms", 0.0)),
        )
        total_reflex_triggers += int(rec.reflex_triggers)
        durations_s.append(float(rec.duration_s))
        if rec.git_commit:
            git_commit = rec.git_commit
        if rec.config_hash:
            eval_config_hash = rec.config_hash

    return {
        "episodes": episodes,
        "successes": successes,
        "success_rate": float(successes / episodes) if episodes > 0 else 0.0,
        "robot_falls": robot_falls,
        "reflex_conflict_episodes": conflict_episodes,
        "reflex_conflict_rate": float(conflict_episodes / episodes) if episodes > 0 else 0.0,
        "total_reflex_triggers": total_reflex_triggers,
        "mean_duration_s": float(sum(durations_s) / len(durations_s)) if durations_s else 0.0,
        "observed_max_latency_ms": round(observed_max_latency_ms, 3),
        "failure_counts": dict(failure_counts),
        "git_commit": git_commit,
        "config_hash": eval_config_hash,
        "log_path": str(jsonl_path),
    }


def aggregate_from_eval_logs(
    log_dir: Path | str,
    *,
    checkpoint_root: Path | str | None = None,
    csv_path: Path | str | None = None,
    eval_randomization: str | None = None,
    spec_path: Path | str = _DEFAULT_SPEC_PATH,
) -> list[dict[str, Any]]:
    """Rebuild Q1 scaling CSV rows directly from JSONL evaluation logs and train manifests."""
    log_root = Path(log_dir)
    if not log_root.exists():
        return []

    spec = load_robot_spec(spec_path)
    frozen_ok = verify_frozen_checksums()
    ckpt_root = Path(checkpoint_root) if checkpoint_root is not None else None

    grouped: dict[tuple[str, str, int, str], dict[str, Path]] = {}
    for jsonl_path in sorted(log_root.glob("phase3_q1_*.jsonl")):
        match = _EVAL_LOG_PATTERN.match(jsonl_path.name)
        if not match:
            continue
        policy_type, task, split_label, eval_split = match.groups()
        num_demos = parse_split_label(split_label)
        group_key = (policy_type, task, num_demos, split_label)
        grouped.setdefault(group_key, {})[eval_split] = jsonl_path

    rows: list[dict[str, Any]] = []
    for (policy_type, task, num_demos, split_label), split_files in sorted(grouped.items()):
        ckpt_dir = (
            ckpt_root / f"{policy_type}_{task}_{split_label}" if ckpt_root is not None else None
        )
        manifest: dict[str, Any] = (
            load_train_manifest(ckpt_dir) if ckpt_dir is not None and ckpt_dir.exists() else {}
        )

        splits_summary: dict[str, dict[str, Any]] = {}
        inferred_rand: str | None = eval_randomization
        max_observed_latency = 0.0
        for eval_split, jsonl_path in sorted(split_files.items()):
            summary = _summarize_jsonl_records(jsonl_path)
            rand_from_meta, mean_inf_ms = _load_eval_summary_meta(
                ckpt_dir, eval_split, eval_randomization
            )
            if inferred_rand is None and rand_from_meta is not None:
                inferred_rand = rand_from_meta
            summary["mean_inference_ms"] = mean_inf_ms
            max_observed_latency = max(
                max_observed_latency, float(summary["observed_max_latency_ms"])
            )
            splits_summary[eval_split] = summary

        resolved_rand = (
            inferred_rand
            if inferred_rand is not None
            else ("full" if max_observed_latency > 0.0 else "none")
        )
        configured_max_latency_ms = 0.0
        try:
            configured_max_latency_ms = float(_resolve_randomization(resolved_rand).latency_ms[1])
        except Exception:
            configured_max_latency_ms = max_observed_latency
        tested_max_latency_ms = max(configured_max_latency_ms, max_observed_latency)

        for summary in splits_summary.values():
            summary["randomization"] = resolved_rand

        seen = splits_summary.get("test_seen", {})
        unseen = splits_summary.get("test_unseen", {})
        ref = unseen or seen or {}
        evidence = PolicyEvalEvidence(
            task=task,  # type: ignore[arg-type]
            git_commit=str(ref.get("git_commit") or manifest.get("git_commit") or "nogit"),
            config_hash=str(ref.get("config_hash") or manifest.get("config_hash") or ""),
            frozen_checksums_verified=frozen_ok,
            has_reproducible_logs=bool(split_files),
            seen_episodes=int(seen.get("episodes", 0)),
            seen_success_rate=float(seen.get("success_rate", 0.0)),
            unseen_episodes=int(unseen.get("episodes", 0)),
            unseen_success_rate=float(unseen.get("success_rate", 0.0)),
            robot_falls=sum(int(s["robot_falls"]) for s in splits_summary.values()),
            reflex_conflict_rate=max(
                (float(s["reflex_conflict_rate"]) for s in splits_summary.values()),
                default=0.0,
            ),
            noise_and_latency_enabled=(resolved_rand != "none" and tested_max_latency_ms > 0.0),
            reflex_enabled=True,
            tested_max_latency_ms=tested_max_latency_ms,
        )
        gate = evaluate_sim_to_real_gate(evidence, spec)
        eval_report = {
            "task": task,
            "randomization": resolved_rand,
            "gate_passed": gate.passed,
            "gate_reasons": list(gate.reasons),
            "splits": splits_summary,
        }
        rows.extend(
            build_scaling_rows(
                policy_type=policy_type,
                task=task,
                num_demos=num_demos,
                eval_report=eval_report,
                train_manifest=manifest,
            )
        )

    if csv_path is not None:
        return upsert_scaling_csv(csv_path, rows)
    return rows


def evaluate_checkpoint2_go_no_go(
    rows: list[dict[str, Any]],
    *,
    target_num_demos: int = 10000,
    policy_type: str = "act",
    eval_randomization: str = "full",
    spec_path: Path | str = _DEFAULT_SPEC_PATH,
) -> dict[str, Any]:
    """Evaluate Checkpoint 2 Go/No-Go decision (`GO_ACT` vs `NO_GO_TRIGGER_DIFFUSION`)."""
    spec: RobotSpec = load_robot_spec(spec_path)
    del spec  # Loaded to keep contract aligned with spec-backed thresholds.

    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        if (
            str(row.get("policy_type")) == policy_type
            and _parse_int(row.get("num_demos"), 0) == target_num_demos
            and str(row.get("eval_split")) == "test_unseen"
            and str(row.get("eval_randomization")) == eval_randomization
        ):
            indexed[str(row.get("task"))] = row

    tasks_out: dict[str, dict[str, Any]] = {}
    reasons: list[str] = []
    missing_or_short = False
    any_failed = False

    for task in DEFAULT_TASKS:
        thresholds = SimToRealGateThresholds.for_task(task)
        row = indexed.get(task)
        if row is None:
            missing_or_short = True
            tasks_out[task] = {
                "present": False,
                "episodes": 0,
                "success_rate": 0.0,
                "threshold": thresholds.min_unseen_success_rate,
                "robot_falls": 0,
                "reflex_conflict_rate": 0.0,
                "gate_passed": False,
                "passed": False,
            }
            reasons.append(
                f"{task} ({target_num_demos}, {eval_randomization}): missing test_unseen row"
            )
            continue

        episodes = _parse_int(row.get("episodes"), 0)
        success_rate = _parse_float(row.get("success_rate"), 0.0)
        robot_falls = _parse_int(row.get("robot_falls"), 0)
        conflict_rate = _parse_float(row.get("reflex_conflict_rate"), 0.0)
        gate_passed = _parse_bool(row.get("gate_passed", False))

        if episodes < thresholds.min_episodes_per_split:
            missing_or_short = True
            passed = False
            reasons.append(
                f"{task} ({target_num_demos}): episodes ({episodes}) < "
                f"{thresholds.min_episodes_per_split}"
            )
        else:
            task_failures: list[str] = []
            if success_rate < thresholds.min_unseen_success_rate:
                task_failures.append(
                    f"success_rate {success_rate:.2%} < {thresholds.min_unseen_success_rate:.2%}"
                )
            if robot_falls > thresholds.max_robot_falls:
                task_failures.append(f"robot_falls {robot_falls} > {thresholds.max_robot_falls}")
            if conflict_rate > thresholds.max_reflex_conflict_rate:
                task_failures.append(
                    f"reflex_conflict_rate {conflict_rate:.2%} > "
                    f"{thresholds.max_reflex_conflict_rate:.2%}"
                )
            if not gate_passed:
                task_failures.append("gate_passed=false")
            passed = len(task_failures) == 0
            if not passed:
                any_failed = True
                reasons.append(f"{task} ({target_num_demos}): " + ", ".join(task_failures))

        tasks_out[task] = {
            "present": True,
            "episodes": episodes,
            "success_rate": round(success_rate, 4),
            "threshold": thresholds.min_unseen_success_rate,
            "robot_falls": robot_falls,
            "reflex_conflict_rate": round(conflict_rate, 4),
            "gate_passed": gate_passed,
            "passed": passed,
        }

    if missing_or_short:
        status = "INCOMPLETE"
    elif any_failed:
        status = "NO_GO_TRIGGER_DIFFUSION"
    else:
        status = "GO_ACT"
        reasons.append(
            f"All {policy_type.upper()} {format_split_label(target_num_demos)} targets met "
            f"on test_unseen ({eval_randomization})."
        )

    return {
        "status": status,
        "policy_type": policy_type,
        "target_num_demos": target_num_demos,
        "eval_randomization": eval_randomization,
        "tasks": tasks_out,
        "reasons": reasons,
    }


def _build_dry_run_commands(
    *,
    raw_dir: Path | None,
    dataset_dir: Path,
    repo_id: str,
    num_demos: int,
    config_path: Path,
    ckpt_dir: Path,
    task: str,
    eval_randomization: str,
    eval_splits: tuple[str, ...],
    log_dir: Path,
    run_tag: str,
    cfg: TrainConfig,
    device: str,
    resume: str | None,
    eval_limit: int | None,
) -> dict[str, str]:
    cmds: dict[str, str] = {}
    if raw_dir is not None and not (dataset_dir / "meta" / "info.json").exists():
        convert_parts = [
            "uv",
            "run",
            "python",
            "scripts/convert_to_lerobot.py",
            "--source",
            str(raw_dir),
            "--target",
            str(dataset_dir),
            "--repo-id",
            repo_id,
            "--max-episodes",
            str(num_demos),
            "--image-size",
            str(cfg.image_size),
        ]
        if not cfg.use_proprio:
            convert_parts.append("--no-proprio")
        cmds["convert"] = shlex.join(convert_parts)

    train_parts = [
        "uv",
        "run",
        "python",
        "scripts/train_policy.py",
        "--config",
        str(config_path),
        "--dataset-dir",
        str(dataset_dir),
        "--output-dir",
        str(ckpt_dir),
        "--repo-id",
        repo_id,
        "--device",
        device,
        "--steps",
        str(cfg.steps),
        "--batch-size",
        str(cfg.batch_size),
        "--seed",
        str(cfg.seed),
    ]
    if resume:
        train_parts.extend(["--resume", resume])
    cmds["train"] = shlex.join(train_parts)

    eval_parts = [
        "MUJOCO_GL=egl",
        "uv",
        "run",
        "python",
        "scripts/evaluate_phase3.py",
        "--task",
        task,
        "--checkpoint",
        str(ckpt_dir),
        "--splits",
        *eval_splits,
        "--randomization",
        eval_randomization,
        "--device",
        device,
        "--log-dir",
        str(log_dir),
        "--run-tag",
        run_tag,
    ]
    if eval_limit is not None:
        eval_parts.extend(["--limit", str(eval_limit)])
    cmds["eval"] = " ".join(
        [eval_parts[0], shlex.join(eval_parts[1:])]
    )
    return cmds


def run_scaling_study(
    *,
    tasks: tuple[Literal["approach", "push_to"], ...] = DEFAULT_TASKS,
    splits: tuple[int, ...] = DEFAULT_SCALING_SPLITS,
    policy_type: Literal["act", "diffusion"] = "act",
    lerobot_root: Path | str = Path("data/lerobot"),
    raw_root: Path | str | None = None,
    repo_prefix: str = "local",
    checkpoint_root: Path | str = Path("experiments/runs/q1"),
    log_dir: Path | str = Path("experiments/eval_logs"),
    csv_path: Path | str = Path("experiments/phase3_scaling.csv"),
    eval_randomization: str = "full",
    eval_splits: tuple[Literal["test_seen", "test_unseen"], ...] = DEFAULT_EVAL_SPLITS,
    eval_limit: int | None = None,
    render_camera: bool = True,
    device: str = "auto",
    resume: str | None = "auto",
    eval_only: bool = False,
    skip_existing: bool = False,
    dry_run: bool = False,
    spec_path: Path | str = _DEFAULT_SPEC_PATH,
    config_overrides: dict[str, Any] | None = None,
    n_action_steps: int | None = None,
    temporal_ensemble_coeff: float | None = None,
    convert_fn: Any = convert_npz_dataset_to_lerobot,
    train_fn: Any = train_policy,
    eval_fn: Any = evaluate_phase3_and_gate,
    policy_factory: Any | None = None,
) -> dict[str, Any]:
    """Run (or dry-run) the Q1 scaling study with incremental CSV persistence."""
    if not verify_frozen_checksums():
        raise RuntimeError(
            "Frozen test checksum verification failed. "
            "Run: uv run --no-sync python scripts/generate_frozen_tests.py --verify"
        )

    resolved_spec_path = Path(spec_path)
    spec = load_robot_spec(resolved_spec_path)
    spec_hash = compute_file_sha256(resolved_spec_path)
    lr_root = Path(lerobot_root)
    raw_root_path = Path(raw_root) if raw_root is not None else None
    ckpt_root = Path(checkpoint_root)
    log_root = Path(log_dir)
    csv_file = Path(csv_path)
    overrides = dict(config_overrides or {})

    planned_or_done: list[dict[str, Any]] = []
    for task in tasks:
        for num_demos in splits:
            label = format_split_label(num_demos)
            config_path = default_train_config_path(policy_type, task)
            base_cfg = load_train_config(config_path)
            merged_overrides = dict(overrides)
            if policy_type == "diffusion":
                merged_overrides["task"] = task
            effective_cfg = apply_config_overrides(base_cfg, **merged_overrides)
            train_config_hash = compute_train_config_hash(effective_cfg, spec_hash=spec_hash)

            dataset_dir = resolve_lerobot_dataset_dir(lr_root, task, num_demos)
            raw_dir = resolve_raw_npz_dir(raw_root_path, task, num_demos)
            repo_id = f"{repo_prefix}/{task}_{label}"
            ckpt_dir = ckpt_root / f"{policy_type}_{task}_{label}"
            run_tag = f"phase3_q1_{policy_type}_{task}_{label}"

            if dry_run:
                planned_or_done.append(
                    {
                        "policy_type": policy_type,
                        "task": task,
                        "num_demos": int(num_demos),
                        "split_label": label,
                        "repo_id": repo_id,
                        "config_path": str(config_path),
                        "config_hash": train_config_hash,
                        "raw_dir": str(raw_dir) if raw_dir is not None else None,
                        "dataset_dir": str(dataset_dir),
                        "checkpoint_dir": str(ckpt_dir),
                        "run_tag": run_tag,
                        "eval_splits": list(eval_splits),
                        "eval_randomization": eval_randomization,
                        "log_paths": [
                            str(log_root / f"{run_tag}_{sp}.jsonl") for sp in eval_splits
                        ],
                        "commands": _build_dry_run_commands(
                            raw_dir=raw_dir,
                            dataset_dir=dataset_dir,
                            repo_id=repo_id,
                            num_demos=num_demos,
                            config_path=config_path,
                            ckpt_dir=ckpt_dir,
                            task=task,
                            eval_randomization=eval_randomization,
                            eval_splits=eval_splits,
                            log_dir=log_root,
                            run_tag=run_tag,
                            cfg=effective_cfg,
                            device=device,
                            resume=resume,
                            eval_limit=eval_limit,
                        ),
                    }
                )
                continue

            # 1) Convert raw .npz demos if converted LeRobot dir is not yet present.
            if not eval_only and not (dataset_dir / "meta" / "info.json").exists():
                if raw_dir is None:
                    raise FileNotFoundError(
                        f"Converted LeRobot dataset not found at {dataset_dir}. "
                        f"Pass --raw-root pointing to raw .npz demos (e.g. --raw-root data/demos) "
                        f"or convert {task} ({label}) first with scripts/convert_to_lerobot.py."
                    )
                convert_fn(
                    source_dir=raw_dir,
                    target_dir=dataset_dir,
                    repo_id=repo_id,
                    max_episodes=num_demos,
                    spec_path=resolved_spec_path,
                    image_size=effective_cfg.image_size,
                    include_proprio=effective_cfg.use_proprio,
                )

            # 2) Train (or load existing manifest on eval_only / skip_existing).
            manifest_path = ckpt_dir / "train_manifest.json"
            existing_manifest = load_train_manifest(ckpt_dir) if manifest_path.exists() else {}
            if eval_only:
                if not ckpt_dir.exists():
                    raise FileNotFoundError(
                        f"Checkpoint directory not found for --eval-only: {ckpt_dir}"
                    )
                train_manifest = existing_manifest
            elif (
                skip_existing
                and manifest_path.exists()
                and _parse_int(existing_manifest.get("completed_steps"), 0) >= effective_cfg.steps
            ):
                train_manifest = existing_manifest
            else:
                train_manifest = train_fn(
                    config=effective_cfg,
                    dataset_dir=dataset_dir,
                    output_dir=ckpt_dir,
                    repo_id=repo_id,
                    spec_path=resolved_spec_path,
                    device=device,
                    resume_from=resume,
                )

            # 3) Remove stale JSONL logs before evaluating because EpisodeLogger appends.
            log_root.mkdir(parents=True, exist_ok=True)
            for sp in eval_splits:
                stale_jsonl = log_root / f"{run_tag}_{sp}.jsonl"
                if stale_jsonl.exists():
                    stale_jsonl.unlink()

            # 4) Instantiate policy adapter and evaluate across requested frozen splits.
            if policy_factory is not None:
                policy = policy_factory(ckpt_dir, spec, effective_cfg)
            else:
                policy = ACTPolicyAdapter(
                    checkpoint_dir=ckpt_dir,
                    spec=spec,
                    n_action_steps=n_action_steps,
                    temporal_ensemble_coeff=temporal_ensemble_coeff,
                    device=device,
                    policy_type=policy_type,
                )

            eval_report = eval_fn(
                task=task,
                policy=policy,
                splits=eval_splits,
                randomization=eval_randomization,
                limit=eval_limit,
                render_camera=render_camera,
                log_dir=log_root,
                run_tag=run_tag,
                spec_path=resolved_spec_path,
                config_hash=str(train_manifest.get("config_hash") or train_config_hash),
            )

            # 5) Persist per-run eval summary JSON and incrementally upsert scaling CSV.
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            _atomic_write_text(
                ckpt_dir / f"eval_summary_{eval_randomization}.json",
                json.dumps(eval_report, indent=2, ensure_ascii=False) + "\n",
            )
            new_rows = build_scaling_rows(
                policy_type=policy_type,
                task=task,
                num_demos=num_demos,
                eval_report=eval_report,
                train_manifest=train_manifest,
                effective_config=effective_cfg,
            )
            upsert_scaling_csv(csv_file, new_rows)
            planned_or_done.append(
                {
                    "policy_type": policy_type,
                    "task": task,
                    "num_demos": int(num_demos),
                    "split_label": label,
                    "run_tag": run_tag,
                    "checkpoint_dir": str(ckpt_dir),
                    "gate_passed": bool(eval_report.get("gate_passed", False)),
                    "gate_reasons": list(eval_report.get("gate_reasons") or []),
                    "rows_written": len(new_rows),
                }
            )

    if dry_run:
        return {
            "dry_run": True,
            "policy_type": policy_type,
            "spec_hash": spec_hash,
            "csv_path": str(csv_file),
            "runs": planned_or_done,
        }

    all_rows = read_scaling_csv(csv_file)
    checkpoint2 = evaluate_checkpoint2_go_no_go(
        all_rows,
        policy_type=policy_type,
        eval_randomization=eval_randomization,
        spec_path=resolved_spec_path,
    )
    return {
        "dry_run": False,
        "policy_type": policy_type,
        "csv_path": str(csv_file),
        "total_csv_rows": len(all_rows),
        "runs": planned_or_done,
        "checkpoint2": checkpoint2,
    }


def _print_checkpoint2(verdict: dict[str, Any]) -> None:
    print(
        f"CHECKPOINT 2 ({verdict['policy_type'].upper()} "
        f"{format_split_label(int(verdict['target_num_demos']))}, "
        f"rand={verdict['eval_randomization']}): {verdict['status']}"
    )
    for reason in verdict.get("reasons") or []:
        print(f"  - {reason}")


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for the Phase 3 Task 6 Q1 scaling study."""
    parser = argparse.ArgumentParser(
        description=(
            "Run, aggregate, or check Go/No-Go for the Phase 3 Q1 data-scaling study "
            "(approach / push_to across 1k, 3k, 10k demos)."
        )
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=("approach", "push_to"),
        default=list(DEFAULT_TASKS),
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        type=str,
        default=[str(s) for s in DEFAULT_SCALING_SPLITS],
        help="Demo counts or labels (e.g. 1000 3000 10000 or 1k 3k 10k).",
    )
    parser.add_argument("--policy-type", choices=("act", "diffusion"), default="act")
    parser.add_argument("--lerobot-root", type=Path, default=Path("data/lerobot"))
    parser.add_argument("--raw-root", type=Path, default=None)
    parser.add_argument("--repo-prefix", type=str, default="local")
    parser.add_argument("--checkpoint-root", type=Path, default=Path("experiments/runs/q1"))
    parser.add_argument("--log-dir", type=Path, default=Path("experiments/eval_logs"))
    parser.add_argument("--csv-path", type=Path, default=Path("experiments/phase3_scaling.csv"))
    parser.add_argument("--eval-randomization", type=str, default="full")
    parser.add_argument(
        "--eval-splits",
        nargs="+",
        choices=("test_seen", "test_unseen"),
        default=list(DEFAULT_EVAL_SPLITS),
    )
    parser.add_argument("--eval-limit", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--save-every-steps", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--resume", type=str, default="auto")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--n-action-steps", type=int, default=None)
    parser.add_argument("--temporal-ensemble-coeff", type=float, default=None)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--check-go-no-go", action="store_true")
    parser.add_argument("--spec", type=Path, default=_DEFAULT_SPEC_PATH)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Q1 scaling study orchestration and reporting."""
    args = build_arg_parser().parse_args(argv)

    if args.check_go_no_go:
        rows = read_scaling_csv(args.csv_path)
        verdict = evaluate_checkpoint2_go_no_go(
            rows,
            policy_type=args.policy_type,
            eval_randomization=args.eval_randomization,
            spec_path=args.spec,
        )
        print(json.dumps(verdict, indent=2, ensure_ascii=False))
        return 0

    if args.aggregate_only:
        rows = aggregate_from_eval_logs(
            args.log_dir,
            checkpoint_root=args.checkpoint_root,
            csv_path=args.csv_path,
            eval_randomization=None,
            spec_path=args.spec,
        )
        print(f"Aggregated {len(rows)} row(s) into {args.csv_path}")
        verdict = evaluate_checkpoint2_go_no_go(
            rows,
            policy_type=args.policy_type,
            eval_randomization=args.eval_randomization,
            spec_path=args.spec,
        )
        _print_checkpoint2(verdict)
        return 0

    parsed_splits = tuple(parse_split_label(s) for s in args.splits)
    overrides: dict[str, Any] = {
        "steps": args.steps,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "save_every_steps": args.save_every_steps,
        "num_workers": args.num_workers,
        "amp": False if args.no_amp else None,
    }

    result = run_scaling_study(
        tasks=tuple(args.tasks),
        splits=parsed_splits,
        policy_type=args.policy_type,
        lerobot_root=args.lerobot_root,
        raw_root=args.raw_root,
        repo_prefix=args.repo_prefix,
        checkpoint_root=args.checkpoint_root,
        log_dir=args.log_dir,
        csv_path=args.csv_path,
        eval_randomization=args.eval_randomization,
        eval_splits=tuple(args.eval_splits),
        eval_limit=args.eval_limit,
        render_camera=not args.no_render,
        device=args.device,
        resume=None if args.no_resume else args.resume,
        eval_only=args.eval_only,
        skip_existing=args.skip_existing,
        dry_run=args.dry_run,
        spec_path=args.spec,
        config_overrides=overrides,
        n_action_steps=args.n_action_steps,
        temporal_ensemble_coeff=args.temporal_ensemble_coeff,
    )

    if args.dry_run:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    for item in result["runs"]:
        verdict = "PASS" if item["gate_passed"] else "FAIL"
        print(
            f"[{item['run_tag']}] gate={verdict}, rows={item['rows_written']}, "
            f"ckpt={item['checkpoint_dir']}"
        )
    print(f"Scaling CSV updated: {result['csv_path']} ({result['total_csv_rows']} rows)")
    _print_checkpoint2(result["checkpoint2"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
