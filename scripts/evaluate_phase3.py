"""Reproducible Phase 3 policy evaluation harness and Sim-to-Real gate checker."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from collections import Counter, deque
from pathlib import Path
from typing import Any, Literal

import numpy as np

from interface.experiment_log import (
    EpisodeLogger,
    EpisodeRecord,
    FailureReason,
    compute_file_sha256,
)
from interface.spec import load_robot_spec
from interface.types import Observation
from motion.learned.act_adapter import ACTPolicyAdapter
from motion.learned.policy_runner import (
    PolicyEvalEvidence,
    SkillPolicy,
    evaluate_sim_to_real_gate,
)
from motion.reflex.safety_reflex import ReflexFlags
from sim.envs.approach_env import ApproachEnv
from sim.envs.base_env import _resolve_randomization
from sim.envs.push_to_env import PushToEnv

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_SPEC_PATH = _REPO_ROOT / "robot_spec.yaml"
_DEFAULT_TASKS_PATH = _REPO_ROOT / "configs" / "tasks" / "tasks.yaml"
_TASKS_DIR = _REPO_ROOT / "configs" / "tasks"
_SUPPORTED_SPLITS: tuple[str, ...] = ("test_seen", "test_unseen")
_REQUIRED_FROZEN_FILES: tuple[str, ...] = ("test_seen.json", "test_unseen.json")


def is_reflex_conflict_step(
    action: np.ndarray,
    reflex_flags: ReflexFlags,
    *,
    deadband: float = 0.05,
) -> bool:
    """Return True when policy wheel commands oppose an active `FRONT_EDGE`/`REAR_EDGE` guard."""
    wl = float(action[0])
    wr = float(action[1])
    front = bool(reflex_flags & ReflexFlags.FRONT_EDGE)
    rear = bool(reflex_flags & ReflexFlags.REAR_EDGE)
    if front and rear:
        return abs(wl) > deadband or abs(wr) > deadband
    if front:
        return wl > deadband or wr > deadband
    if rear:
        return wl < -deadband or wr < -deadband
    return False


def verify_frozen_checksums(tasks_dir: Path = _TASKS_DIR) -> bool:
    """Verify SHA-256 checksums of frozen `test_seen.json` and `test_unseen.json`."""
    checksums_path = tasks_dir / "checksums.json"
    if not checksums_path.exists():
        return False
    checksums = json.loads(checksums_path.read_text(encoding="utf-8"))
    if not isinstance(checksums, dict):
        return False
    for filename in _REQUIRED_FROZEN_FILES:
        file_path = tasks_dir / filename
        expected = checksums.get(filename)
        if not file_path.exists() or not isinstance(expected, str):
            return False
        if compute_file_sha256(file_path) != expected:
            return False
    return True


def _git_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        commit = res.stdout.strip()
        return commit if len(commit) >= 4 else "nogit"
    except Exception:
        return "nogit"


def _compute_eval_config_hash(
    task: str,
    split: str,
    randomization: str,
    spec_path: Path,
    policy_config_hash: str,
) -> str:
    digest = hashlib.sha256()
    digest.update(
        f"task={task};split={split};rand={randomization};policy={policy_config_hash};".encode()
    )
    for path in (spec_path, _DEFAULT_TASKS_PATH):
        if path.exists():
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _load_split_scenarios(
    split_name: str,
    task_filter: str,
    limit: int | None,
) -> list[dict[str, Any]]:
    if split_name not in _SUPPORTED_SPLITS:
        raise ValueError(f"Unsupported split '{split_name}'; expected one of {_SUPPORTED_SPLITS}")
    split_path = _TASKS_DIR / f"{split_name}.json"
    raw = json.loads(split_path.read_text(encoding="utf-8"))
    scenarios = [sc for sc in raw["scenarios"] if sc.get("task") == task_filter]
    if limit is not None:
        if limit < 0:
            raise ValueError(f"limit must be >= 0, got {limit}")
        scenarios = scenarios[:limit]
    return scenarios


def _observation_from_env_dict(obs_dict: dict[str, np.ndarray], timestamp_s: float) -> Observation:
    """Construct a hardware-agnostic `Observation` from a Gymnasium observation dict."""
    state = np.asarray(obs_dict["state"], dtype=np.float32)
    return Observation(
        image=np.asarray(obs_dict["image"], dtype=np.uint8),
        neck_angles_deg=state[0:2].copy(),
        arm_angles_deg=np.zeros((2,), dtype=np.float32),
        wheel_velocities_rad_s=state[2:4].copy(),
        edge_distances_m=state[4:8].copy(),
        timestamp_s=float(timestamp_s),
        imu=None,
    )


def _normalize_failure_reason(success: bool, raw_reason: Any) -> FailureReason | None:
    if success:
        return None
    if isinstance(raw_reason, FailureReason):
        return raw_reason
    if raw_reason is not None:
        return FailureReason(str(raw_reason))
    return FailureReason.OTHER


def evaluate_policy_on_split(
    *,
    task: Literal["approach", "push_to"],
    split: Literal["test_seen", "test_unseen"],
    policy: SkillPolicy,
    randomization: str = "full",
    limit: int | None = None,
    render_camera: bool = True,
    output_jsonl: Path | None = None,
    spec_path: Path = _DEFAULT_SPEC_PATH,
    config_hash: str | None = None,
    min_consecutive_conflict_steps: int = 3,
) -> dict[str, Any]:
    """Evaluate a `SkillPolicy` on one frozen split with `SafetyReflex` enabled."""
    if task not in ("approach", "push_to"):
        raise ValueError(f"Unsupported task '{task}'; expected 'approach' or 'push_to'")
    if min_consecutive_conflict_steps < 1:
        raise ValueError(
            f"min_consecutive_conflict_steps must be >= 1, got {min_consecutive_conflict_steps}"
        )

    spec = load_robot_spec(spec_path)
    rand_cfg = _resolve_randomization(randomization)
    configured_max_latency_ms = float(rand_cfg.latency_ms[1])
    policy_hz = float(spec.control.policy_hz)
    git_commit = _git_commit()
    policy_hash = str(getattr(policy, "config_hash", "") or "").strip()
    resolved_config_hash = (
        config_hash.strip()
        if isinstance(config_hash, str) and config_hash.strip()
        else _compute_eval_config_hash(task, split, randomization, spec_path, policy_hash)
    )

    scenarios = _load_split_scenarios(split, task, limit)
    env: ApproachEnv | PushToEnv = (
        ApproachEnv(spec=spec, randomization=rand_cfg, render_camera=render_camera)
        if task == "approach"
        else PushToEnv(spec=spec, randomization=rand_cfg, render_camera=render_camera)
    )
    logger = EpisodeLogger(output_jsonl) if output_jsonl is not None else None

    successes = 0
    robot_falls = 0
    conflict_episodes = 0
    failure_counts: Counter[str] = Counter()
    durations_s: list[float] = []
    observed_max_latency_ms = 0.0
    total_reflex_triggers = 0

    if hasattr(policy, "inference_times_ms"):
        policy.inference_times_ms.clear()  # type: ignore[attr-defined]

    try:
        for scenario in scenarios:
            obs_dict, info = env.reset(seed=int(scenario["seed"]), options={"scenario": scenario})
            policy.reset()
            chunk_buffer: deque[np.ndarray] = deque()

            priv = info["privileged"]
            ep_dr = priv.get("episode_randomization")
            ep_latency_ms = float(getattr(ep_dr, "latency_ms", 0.0))
            observed_max_latency_ms = max(observed_max_latency_ms, ep_latency_ms)

            prev_xy = (float(priv["robot_pos_xyz"][0]), float(priv["robot_pos_xyz"][1]))
            path_length_m = 0.0
            terminated = False
            truncated = False
            step_idx = 0
            conflict_steps = 0
            consecutive_conflict = 0
            max_consecutive_conflict = 0

            while not (terminated or truncated):
                obs = _observation_from_env_dict(obs_dict, step_idx / policy_hz)
                if hasattr(policy, "predict_step"):
                    action = np.asarray(policy.predict_step(obs), dtype=np.float32)  # type: ignore[attr-defined]
                else:
                    if not chunk_buffer:
                        chunk = policy.predict_chunk(obs)
                        chunk.validate(spec)
                        for row in chunk.actions:
                            chunk_buffer.append(row.copy())
                    action = chunk_buffer.popleft()

                action = np.clip(action, -1.0, 1.0).astype(np.float32, copy=False)
                obs_dict, _, terminated, truncated, info = env.step(action)
                step_idx += 1

                priv = info["privileged"]
                curr_xy = (float(priv["robot_pos_xyz"][0]), float(priv["robot_pos_xyz"][1]))
                path_length_m += math.hypot(curr_xy[0] - prev_xy[0], curr_xy[1] - prev_xy[1])
                prev_xy = curr_xy

                flags = ReflexFlags(int(priv.get("last_reflex_flags", 0)))
                if is_reflex_conflict_step(action, flags):
                    conflict_steps += 1
                    consecutive_conflict += 1
                    max_consecutive_conflict = max(max_consecutive_conflict, consecutive_conflict)
                else:
                    consecutive_conflict = 0

            success = bool(info["success"])
            failure_reason = _normalize_failure_reason(success, info.get("failure_reason"))
            robot_fell = not bool(priv.get("robot_on_table", True))
            object_dropped = not bool(info.get("object_on_table", True))
            reflex_triggers = int(priv.get("reflex_trigger_count", 0))
            duration_s = float(info.get("step_count", step_idx)) / policy_hz
            is_conflict_ep = max_consecutive_conflict >= min_consecutive_conflict_steps

            if success:
                successes += 1
            elif failure_reason is not None:
                failure_counts[failure_reason.value] += 1
            if robot_fell:
                robot_falls += 1
            if is_conflict_ep:
                conflict_episodes += 1
            total_reflex_triggers += reflex_triggers
            durations_s.append(duration_s)

            extra_metrics: dict[str, float] = {
                "path_length_m": round(path_length_m, 5),
                "robot_fell": 1.0 if robot_fell else 0.0,
                "object_dropped": 1.0 if object_dropped else 0.0,
                "reflex_conflict_steps": float(conflict_steps),
                "max_consecutive_conflict_steps": float(max_consecutive_conflict),
                "reflex_conflict_episode": 1.0 if is_conflict_ep else 0.0,
                "episode_latency_ms": round(ep_latency_ms, 3),
            }
            for key in ("distance_m", "heading_err_deg", "object_to_goal_m", "robot_to_object_m"):
                val = info.get(key)
                if isinstance(val, (int, float)) and math.isfinite(float(val)):
                    extra_metrics[key] = float(val)

            if logger is not None:
                r_start = scenario["robot_start"]
                logger.log(
                    EpisodeRecord(
                        episode_id=str(scenario["id"]),
                        task=task,
                        split=split,
                        seed=int(scenario["seed"]),
                        git_commit=git_commit,
                        config_hash=resolved_config_hash,
                        start_pose={
                            "x": float(r_start["x"]),
                            "y": float(r_start["y"]),
                            "yaw_deg": float(r_start["yaw_deg"]),
                        },
                        object_id=str(scenario["object_id"]),
                        lighting=str(scenario.get("lighting", randomization)),
                        success=success,
                        duration_s=duration_s,
                        reflex_triggers=reflex_triggers,
                        failure_reason=failure_reason,
                        extra_metrics=extra_metrics,
                    )
                )
    finally:
        env.close()

    total_episodes = len(scenarios)
    mean_inf_ms = float(getattr(policy, "mean_inference_ms", 0.0) or 0.0)
    return {
        "task": task,
        "split": split,
        "randomization": randomization,
        "episodes": total_episodes,
        "successes": successes,
        "success_rate": float(successes / total_episodes) if total_episodes > 0 else 0.0,
        "robot_falls": robot_falls,
        "reflex_conflict_episodes": conflict_episodes,
        "reflex_conflict_rate": (
            float(conflict_episodes / total_episodes) if total_episodes > 0 else 0.0
        ),
        "total_reflex_triggers": total_reflex_triggers,
        "mean_duration_s": float(sum(durations_s) / len(durations_s)) if durations_s else 0.0,
        "mean_inference_ms": round(mean_inf_ms, 3),
        "configured_max_latency_ms": configured_max_latency_ms,
        "observed_max_latency_ms": round(observed_max_latency_ms, 3),
        "failure_counts": dict(failure_counts),
        "git_commit": git_commit,
        "config_hash": resolved_config_hash,
        "log_path": str(output_jsonl) if output_jsonl is not None else None,
    }


def evaluate_phase3_and_gate(
    *,
    task: Literal["approach", "push_to"],
    policy: SkillPolicy,
    splits: tuple[Literal["test_seen", "test_unseen"], ...] = ("test_seen", "test_unseen"),
    randomization: str = "full",
    limit: int | None = None,
    render_camera: bool = True,
    log_dir: Path | str | None = None,
    run_tag: str | None = None,
    spec_path: Path = _DEFAULT_SPEC_PATH,
    config_hash: str | None = None,
    min_consecutive_conflict_steps: int = 3,
) -> dict[str, Any]:
    """Evaluate across requested splits, write JSONL logs, and run `evaluate_sim_to_real_gate`."""
    spec = load_robot_spec(spec_path)
    frozen_ok = verify_frozen_checksums()
    tag = (run_tag or f"phase3_{task}_{randomization}").strip()
    log_root = Path(log_dir) if log_dir is not None else None
    if log_root is not None:
        log_root.mkdir(parents=True, exist_ok=True)

    split_results: dict[str, dict[str, Any]] = {}
    has_all_logs = log_root is not None
    for split_name in splits:
        out_jsonl = (log_root / f"{tag}_{split_name}.jsonl") if log_root is not None else None
        res = evaluate_policy_on_split(
            task=task,
            split=split_name,
            policy=policy,
            randomization=randomization,
            limit=limit,
            render_camera=render_camera,
            output_jsonl=out_jsonl,
            spec_path=spec_path,
            config_hash=config_hash,
            min_consecutive_conflict_steps=min_consecutive_conflict_steps,
        )
        split_results[split_name] = res
        if out_jsonl is None or not out_jsonl.exists():
            has_all_logs = False

    seen = split_results.get("test_seen", {})
    unseen = split_results.get("test_unseen", {})
    ref = unseen or seen or {}
    configured_max_latency_ms = max(
        (float(r["configured_max_latency_ms"]) for r in split_results.values()),
        default=0.0,
    )
    total_falls = sum(int(r["robot_falls"]) for r in split_results.values())
    max_conflict_rate = max(
        (float(r["reflex_conflict_rate"]) for r in split_results.values()),
        default=0.0,
    )

    evidence = PolicyEvalEvidence(
        task=task,
        git_commit=str(ref.get("git_commit", _git_commit())),
        config_hash=str(ref.get("config_hash", "")),
        frozen_checksums_verified=frozen_ok,
        has_reproducible_logs=has_all_logs,
        seen_episodes=int(seen.get("episodes", 0)),
        seen_success_rate=float(seen.get("success_rate", 0.0)),
        unseen_episodes=int(unseen.get("episodes", 0)),
        unseen_success_rate=float(unseen.get("success_rate", 0.0)),
        robot_falls=total_falls,
        reflex_conflict_rate=max_conflict_rate,
        noise_and_latency_enabled=(randomization != "none" and configured_max_latency_ms > 0.0),
        reflex_enabled=True,
        tested_max_latency_ms=configured_max_latency_ms,
    )
    gate = evaluate_sim_to_real_gate(evidence, spec)

    return {
        "task": task,
        "randomization": randomization,
        "frozen_checksums_verified": frozen_ok,
        "gate_passed": gate.passed,
        "gate_reasons": list(gate.reasons),
        "evidence": {
            "task": evidence.task,
            "git_commit": evidence.git_commit,
            "config_hash": evidence.config_hash,
            "frozen_checksums_verified": evidence.frozen_checksums_verified,
            "has_reproducible_logs": evidence.has_reproducible_logs,
            "seen_episodes": evidence.seen_episodes,
            "seen_success_rate": evidence.seen_success_rate,
            "unseen_episodes": evidence.unseen_episodes,
            "unseen_success_rate": evidence.unseen_success_rate,
            "robot_falls": evidence.robot_falls,
            "reflex_conflict_rate": evidence.reflex_conflict_rate,
            "noise_and_latency_enabled": evidence.noise_and_latency_enabled,
            "reflex_enabled": evidence.reflex_enabled,
            "tested_max_latency_ms": evidence.tested_max_latency_ms,
        },
        "splits": split_results,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for Phase 3 policy evaluation and Sim-to-Real gate checks."""
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a trained ACT/Diffusion checkpoint on frozen splits with SafetyReflex."
        )
    )
    parser.add_argument("--task", choices=("approach", "push_to"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trained checkpoint dir.")
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=_SUPPORTED_SPLITS,
        default=list(_SUPPORTED_SPLITS),
    )
    parser.add_argument("--randomization", type=str, default="full")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--n-action-steps", type=int, default=None)
    parser.add_argument("--temporal-ensemble-coeff", type=float, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=_REPO_ROOT / "experiments" / "eval_logs",
    )
    parser.add_argument("--run-tag", type=str, default=None)
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--spec", type=Path, default=_DEFAULT_SPEC_PATH)
    parser.add_argument("--min-consecutive-conflict-steps", type=int, default=3)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Phase 3 policy evaluation."""
    args = build_arg_parser().parse_args(argv)
    spec = load_robot_spec(args.spec)
    adapter = ACTPolicyAdapter(
        checkpoint_dir=args.checkpoint,
        spec=spec,
        n_action_steps=args.n_action_steps,
        temporal_ensemble_coeff=args.temporal_ensemble_coeff,
        device=args.device,
    )
    report = evaluate_phase3_and_gate(
        task=args.task,
        policy=adapter,
        splits=tuple(args.splits),
        randomization=args.randomization,
        limit=args.limit,
        render_camera=not args.no_render,
        log_dir=args.log_dir,
        run_tag=args.run_tag,
        spec_path=args.spec,
        config_hash=adapter.config_hash or None,
        min_consecutive_conflict_steps=args.min_consecutive_conflict_steps,
    )

    for split_name, res in report["splits"].items():
        print(
            f"[{args.task}:{split_name}] success={res['successes']}/{res['episodes']} "
            f"({res['success_rate'] * 100:.1f}%), falls={res['robot_falls']}, "
            f"reflex_conflict={res['reflex_conflict_rate'] * 100:.1f}%, "
            f"inf_ms={res['mean_inference_ms']:.2f}, log={res['log_path']}"
        )
    verdict = "PASS" if report["gate_passed"] else "FAIL"
    print(f"SIM-TO-REAL GATE: {verdict}")
    for reason in report["gate_reasons"]:
        print(f"  - {reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
