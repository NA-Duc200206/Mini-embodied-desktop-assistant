"""Reproducible Phase 2 evaluation harness on frozen test_seen & test_unseen splits."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import subprocess
from pathlib import Path
from typing import Any, Literal

import yaml

from interface.experiment_log import EpisodeLogger, EpisodeRecord, FailureReason
from interface.spec import RobotSpec, load_robot_spec
from motion.expert.approach_expert import ApproachExpert
from motion.expert.push_to_expert import PushToExpert
from sim.envs.approach_env import ApproachEnv
from sim.envs.push_to_env import PushToEnv

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_SPEC_PATH = _REPO_ROOT / "robot_spec.yaml"
_DEFAULT_TASKS_PATH = _REPO_ROOT / "configs" / "tasks" / "tasks.yaml"
_TASKS_DIR = _REPO_ROOT / "configs" / "tasks"
_RAND_DIR = _REPO_ROOT / "configs" / "randomization"

SUPPORTED_AGENTS: tuple[str, ...] = (
    "approach_expert",
    "push_to_expert",
    "visual_servoing_approach",
    "look_at_pid",
)
_AGENT_ALIASES: dict[str, str] = {"visual_servoing": "visual_servoing_approach"}
_SUPPORTED_SPLITS: tuple[str, ...] = ("test_seen", "test_unseen")


def available_agents() -> tuple[str, ...]:
    """Return agents whose modules are present in the current workspace."""
    agents: list[str] = ["approach_expert", "push_to_expert"]
    if importlib.util.find_spec("motion.classic.detector") is not None:
        agents.extend(["visual_servoing_approach", "look_at_pid"])
    return tuple(agents)


def _resolve_agent_name(agent_name: str) -> str:
    canonical = _AGENT_ALIASES.get(agent_name, agent_name)
    if canonical not in SUPPORTED_AGENTS:
        raise ValueError(
            f"Unsupported agent '{agent_name}'; expected one of {SUPPORTED_AGENTS}"
        )
    return canonical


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


def _compute_config_hash(
    agent_name: str,
    split_name: str,
    randomization: str,
    spec_path: Path,
) -> str:
    digest = hashlib.sha256()
    digest.update(f"agent={agent_name};split={split_name};rand={randomization};".encode())
    paths = [spec_path, _DEFAULT_TASKS_PATH]
    rand_yaml = _RAND_DIR / f"{randomization}.yaml"
    if rand_yaml.exists():
        paths.append(rand_yaml)
    for path in paths:
        if path.exists():
            digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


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


def _load_look_at_timeout_s(tasks_config_path: Path = _DEFAULT_TASKS_PATH) -> float:
    raw = yaml.safe_load(tasks_config_path.read_text(encoding="utf-8"))
    return float(raw["tasks"]["look_at"]["timeout_s"])


def _import_classic_baselines() -> tuple[Any, Any, Any, Any]:
    try:
        detector_mod = importlib.import_module("motion.classic.detector")
        pid_mod = importlib.import_module("motion.classic.look_at_pid")
        vs_mod = importlib.import_module("motion.classic.visual_servoing")
    except ModuleNotFoundError as exc:
        raise ImportError(
            "Classic vision baselines require `motion.classic` modules, which are not "
            "available in this checkout."
        ) from exc
    return (
        detector_mod.ColorBlobDetector,
        pid_mod.LookAtPIDController,
        pid_mod.evaluate_look_at_episode,
        vs_mod.VisualServoingApproach,
    )


def _normalize_failure_reason(
    success: bool,
    raw_reason: Any,
) -> FailureReason | None:
    if success:
        return None
    if isinstance(raw_reason, FailureReason):
        return raw_reason
    if raw_reason is not None:
        return FailureReason(str(raw_reason))
    return FailureReason.OTHER


def _run_navigation_episode(
    env: ApproachEnv | PushToEnv,
    agent_name: str,
    controller: Any,
    scenario: dict[str, Any],
    policy_hz: float,
) -> dict[str, Any]:
    obs, info = env.reset(seed=int(scenario["seed"]), options={"scenario": scenario})
    controller.reset()

    priv = info["privileged"]
    prev_xy = (float(priv["robot_pos_xyz"][0]), float(priv["robot_pos_xyz"][1]))
    path_length_m = 0.0
    terminated = False
    truncated = False
    target_label = str(scenario["object_id"])

    while not (terminated or truncated):
        if agent_name in ("approach_expert", "push_to_expert"):
            action = controller.act(obs, info["privileged"])
        else:
            action = controller.act(obs, target_label=target_label)

        obs, _, terminated, truncated, info = env.step(action)
        priv = info["privileged"]
        cur_xy = (float(priv["robot_pos_xyz"][0]), float(priv["robot_pos_xyz"][1]))
        path_length_m += math.hypot(cur_xy[0] - prev_xy[0], cur_xy[1] - prev_xy[1])
        prev_xy = cur_xy

    success = bool(info["success"])
    failure_reason = _normalize_failure_reason(success, info.get("failure_reason"))
    duration_s = float(info.get("step_count", 0)) / policy_hz
    reflex_triggers = int(priv.get("reflex_trigger_count", 0))

    extra_metrics: dict[str, float] = {"path_length_m": float(path_length_m)}
    for key in ("distance_m", "heading_err_deg", "object_to_goal_m", "robot_to_object_m"):
        val = info.get(key)
        if isinstance(val, (int, float)) and math.isfinite(float(val)):
            extra_metrics[key] = float(val)
    if agent_name == "push_to_expert":
        extra_metrics["object_dropped"] = 0.0 if bool(info.get("object_on_table", True)) else 1.0

    return {
        "success": success,
        "failure_reason": failure_reason,
        "duration_s": duration_s,
        "reflex_triggers": reflex_triggers,
        "extra_metrics": extra_metrics,
    }


def _run_look_at_episode(
    env: ApproachEnv,
    controller: Any,
    detector: Any,
    evaluate_fn: Any,
    scenario: dict[str, Any],
    max_steps: int,
    policy_hz: float,
) -> dict[str, Any]:
    _, info = env.reset(seed=int(scenario["seed"]), options={"scenario": scenario})
    metrics = evaluate_fn(
        env,
        controller,
        detector,
        target_label=str(scenario["object_id"]),
        max_steps=max_steps,
    )
    pct = float(metrics["pct_time_centered"])
    latency_ms = float(metrics["tracking_latency_ms"])
    jitter_deg = float(metrics["angular_jitter_deg"])

    success = pct >= 80.0
    failure_reason = None if success else FailureReason.LOST_TARGET
    steps_taken = getattr(env, "_step_count", max_steps)
    backend = getattr(env, "_backend", None)
    reflex_triggers = int(getattr(backend, "_reflex_trigger_count", 0))

    return {
        "success": success,
        "failure_reason": failure_reason,
        "duration_s": float(steps_taken) / policy_hz,
        "reflex_triggers": reflex_triggers,
        "extra_metrics": {
            "pct_time_centered": pct,
            "tracking_latency_ms": latency_ms,
            "angular_jitter_deg": jitter_deg,
        },
    }


def _build_env_and_controller(
    agent_name: str,
    spec: RobotSpec,
    randomization: str,
) -> tuple[ApproachEnv | PushToEnv, Any, Any | None, Any | None]:
    if agent_name == "approach_expert":
        return (
            ApproachEnv(spec=spec, randomization=randomization, render_camera=False),
            ApproachExpert(spec),
            None,
            None,
        )
    if agent_name == "push_to_expert":
        return (
            PushToEnv(spec=spec, randomization=randomization, render_camera=False),
            PushToExpert(spec),
            None,
            None,
        )

    detector_cls, pid_cls, eval_look_at_fn, vs_cls = _import_classic_baselines()
    env = ApproachEnv(spec=spec, randomization=randomization, render_camera=True)
    detector = detector_cls()
    if agent_name == "visual_servoing_approach":
        return env, vs_cls(spec, detector=detector), None, None
    return env, pid_cls(spec), detector, eval_look_at_fn


def evaluate_policy_on_split(
    agent_name: str,
    split_name: Literal["test_seen", "test_unseen"],
    randomization: str = "none",
    limit: int | None = None,
    log_path: Path | None = None,
    *,
    spec_path: Path | str = _DEFAULT_SPEC_PATH,
) -> dict[str, Any]:
    """Evaluate one agent across a frozen split and record EpisodeRecord JSONL logs."""
    canonical_agent = _resolve_agent_name(agent_name)
    if split_name not in _SUPPORTED_SPLITS:
        raise ValueError(f"Unsupported split '{split_name}'; expected one of {_SUPPORTED_SPLITS}")

    resolved_spec_path = Path(spec_path)
    spec = load_robot_spec(resolved_spec_path)
    policy_hz = float(spec.control.policy_hz)

    if canonical_agent == "push_to_expert":
        record_task: Literal["approach", "push_to", "look_at"] = "push_to"
        scenario_task = "push_to"
    elif canonical_agent == "look_at_pid":
        record_task = "look_at"
        scenario_task = "approach"
    else:
        record_task = "approach"
        scenario_task = "approach"

    scenarios = _load_split_scenarios(split_name, task_filter=scenario_task, limit=limit)

    resolved_log_path = (
        Path(log_path)
        if log_path is not None
        else _REPO_ROOT / "experiments" / "eval_logs" / f"{canonical_agent}_{split_name}.jsonl"
    )
    if resolved_log_path.exists():
        resolved_log_path.unlink()
    logger = EpisodeLogger(resolved_log_path)

    git_commit = _git_commit()
    config_hash = _compute_config_hash(
        canonical_agent, split_name, randomization, resolved_spec_path
    )

    env, controller, detector, eval_look_at_fn = _build_env_and_controller(
        canonical_agent, spec, randomization
    )
    look_at_max_steps = int(round(_load_look_at_timeout_s() * policy_hz))

    successes = 0
    total_duration_s = 0.0
    success_durations: list[float] = []
    total_reflex_triggers = 0
    failure_counts: dict[str, int] = {reason.value: 0 for reason in FailureReason}
    look_at_pcts: list[float] = []
    look_at_latencies: list[float] = []
    look_at_jitters: list[float] = []

    try:
        for sc in scenarios:
            if canonical_agent == "look_at_pid":
                assert isinstance(env, ApproachEnv)
                ep = _run_look_at_episode(
                    env,
                    controller,
                    detector,
                    eval_look_at_fn,
                    scenario=sc,
                    max_steps=look_at_max_steps,
                    policy_hz=policy_hz,
                )
                look_at_pcts.append(ep["extra_metrics"]["pct_time_centered"])
                look_at_latencies.append(ep["extra_metrics"]["tracking_latency_ms"])
                look_at_jitters.append(ep["extra_metrics"]["angular_jitter_deg"])
            else:
                ep = _run_navigation_episode(
                    env,
                    canonical_agent,
                    controller,
                    scenario=sc,
                    policy_hz=policy_hz,
                )

            if ep["success"]:
                successes += 1
                success_durations.append(float(ep["duration_s"]))
            elif ep["failure_reason"] is not None:
                reason_val = ep["failure_reason"].value
                failure_counts[reason_val] = failure_counts.get(reason_val, 0) + 1

            total_duration_s += float(ep["duration_s"])
            total_reflex_triggers += int(ep["reflex_triggers"])

            r_start = sc["robot_start"]
            logger.log(
                EpisodeRecord(
                    episode_id=f"{canonical_agent}_{sc['id']}",
                    task=record_task,
                    split=split_name,
                    seed=int(sc["seed"]),
                    git_commit=git_commit,
                    config_hash=config_hash,
                    start_pose={
                        "x": float(r_start["x"]),
                        "y": float(r_start["y"]),
                        "yaw_deg": float(r_start["yaw_deg"]),
                    },
                    object_id=str(sc["object_id"]),
                    lighting=str(sc.get("lighting", "default")),
                    success=bool(ep["success"]),
                    duration_s=float(ep["duration_s"]),
                    reflex_triggers=int(ep["reflex_triggers"]),
                    failure_reason=ep["failure_reason"],
                    extra_metrics=ep["extra_metrics"],
                )
            )
    finally:
        env.close()

    total = len(scenarios)
    look_at_metrics: dict[str, float] | None = None
    if canonical_agent == "look_at_pid" and total > 0:
        look_at_metrics = {
            "mean_pct_time_centered": float(sum(look_at_pcts) / total),
            "mean_tracking_latency_ms": float(sum(look_at_latencies) / total),
            "mean_angular_jitter_deg": float(sum(look_at_jitters) / total),
        }

    return {
        "agent": canonical_agent,
        "task": record_task,
        "split": split_name,
        "randomization": randomization,
        "git_commit": git_commit,
        "config_hash": config_hash,
        "total": total,
        "successes": successes,
        "success_rate": float(successes / total) if total > 0 else 0.0,
        "mean_duration_s": float(total_duration_s / total) if total > 0 else 0.0,
        "mean_completion_time_s": (
            float(sum(success_durations) / len(success_durations)) if success_durations else None
        ),
        "total_reflex_triggers": total_reflex_triggers,
        "mean_reflex_triggers": float(total_reflex_triggers / total) if total > 0 else 0.0,
        "failure_counts": failure_counts,
        "look_at_metrics": look_at_metrics,
        "log_path": str(resolved_log_path),
    }


def format_eval_summary_markdown(
    results: list[dict[str, Any]],
    *,
    randomization: str,
    git_commit: str,
) -> str:
    """Format aggregated Phase 2 evaluation results into clean Markdown tables."""
    lines = [
        "# Phase 2 Evaluation Summary",
        "",
        f"- **Git commit:** `{git_commit}`",
        f"- **Randomization preset:** `{randomization}`",
        "",
        "## Primary & Secondary Metrics",
        "",
        "| Agent | Task | Split | Episodes | Success Rate | Mean Completion (s) | "
        "Reflex Triggers (Total / Mean) |",
        "|---|---|---|---:|---:|---:|---:|",
    ]

    for row in results:
        comp = (
            f"{row['mean_completion_time_s']:.2f}"
            if row["mean_completion_time_s"] is not None
            else "N/A"
        )
        lines.append(
            f"| `{row['agent']}` | `{row['task']}` | `{row['split']}` | "
            f"{row['successes']}/{row['total']} | {row['success_rate'] * 100:.1f}% | "
            f"{comp} | {row['total_reflex_triggers']} / {row['mean_reflex_triggers']:.2f} |"
        )

    look_at_rows = [row for row in results if row["look_at_metrics"] is not None]
    if look_at_rows:
        lines.extend(
            [
                "",
                "## Look-At PID Metrics",
                "",
                "| Agent | Split | Mean % Time Centered | Mean Tracking Latency (ms) | "
                "Mean Angular Jitter (deg) |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for row in look_at_rows:
            m = row["look_at_metrics"]
            lines.append(
                f"| `{row['agent']}` | `{row['split']}` | "
                f"{m['mean_pct_time_centered']:.1f}% | "
                f"{m['mean_tracking_latency_ms']:.1f} | "
                f"{m['mean_angular_jitter_deg']:.2f} |"
            )

    lines.extend(
        [
            "",
            "## Failure Breakdown (`FailureReason`)",
            "",
            "| Agent | Split | timeout | fell_off | lost_target | collision | other |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in results:
        fc = row["failure_counts"]
        lines.append(
            f"| `{row['agent']}` | `{row['split']}` | "
            f"{fc.get('timeout', 0)} | {fc.get('fell_off', 0)} | "
            f"{fc.get('lost_target', 0)} | {fc.get('collision', 0)} | {fc.get('other', 0)} |"
        )

    lines.append("")
    return "\n".join(lines)


def run_phase2_evaluation(
    splits: tuple[str, ...] = ("test_seen", "test_unseen"),
    randomization: str = "none",
    limit: int | None = None,
    output_dir: Path | str = Path("experiments/eval_logs"),
    summary_path: Path | str = Path("experiments/phase2_eval_summary.md"),
    *,
    agents: tuple[str, ...] | None = None,
    spec_path: Path | str = _DEFAULT_SPEC_PATH,
) -> dict[str, Any]:
    """Run evaluation across splits & selected agents and write JSONL + Markdown summary."""
    selected_agents = tuple(_resolve_agent_name(a) for a in (agents or available_agents()))
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_file = Path(summary_path)
    summary_file.parent.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for agent_name in selected_agents:
        for split_name in splits:
            if split_name not in _SUPPORTED_SPLITS:
                raise ValueError(
                    f"Unsupported split '{split_name}'; expected one of {_SUPPORTED_SPLITS}"
                )
            log_file = out_dir / f"{agent_name}_{split_name}.jsonl"
            res = evaluate_policy_on_split(
                agent_name=agent_name,
                split_name=split_name,  # type: ignore[arg-type]
                randomization=randomization,
                limit=limit,
                log_path=log_file,
                spec_path=spec_path,
            )
            results.append(res)

    git_commit = _git_commit()
    md = format_eval_summary_markdown(results, randomization=randomization, git_commit=git_commit)
    summary_file.write_text(md, encoding="utf-8")

    return {
        "git_commit": git_commit,
        "randomization": randomization,
        "agents": list(selected_agents),
        "splits": list(splits),
        "summary_path": str(summary_file),
        "results": results,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for Phase 2 frozen-split evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate Phase 2 experts/baselines on frozen test_seen and test_unseen."
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=_SUPPORTED_SPLITS,
        default=list(_SUPPORTED_SPLITS),
    )
    parser.add_argument(
        "--agents",
        nargs="+",
        choices=SUPPORTED_AGENTS,
        default=None,
    )
    parser.add_argument(
        "--randomization",
        choices=("none", "light", "full"),
        default="none",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/eval_logs"))
    parser.add_argument(
        "--summary-path",
        type=Path,
        default=Path("experiments/phase2_eval_summary.md"),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Phase 2 evaluation."""
    args = build_arg_parser().parse_args(argv)
    report = run_phase2_evaluation(
        splits=tuple(args.splits),
        randomization=args.randomization,
        limit=args.limit,
        output_dir=args.output_dir,
        summary_path=args.summary_path,
        agents=tuple(args.agents) if args.agents is not None else None,
    )
    for row in report["results"]:
        print(
            f"[{row['agent']} | {row['split']}] "
            f"{row['successes']}/{row['total']} ({row['success_rate'] * 100:.1f}%), "
            f"reflex={row['total_reflex_triggers']}"
        )
    print(f"Summary written to: {report['summary_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
