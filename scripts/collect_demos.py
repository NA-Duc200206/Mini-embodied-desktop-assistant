"""Expert demonstration collection pipeline writing LeRobot-compatible datasets."""

from __future__ import annotations

import argparse
import atexit
import contextlib
import hashlib
import math
import multiprocessing
import os
import platform
import subprocess
import tempfile
import time
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any, Literal

import numpy as np

from interface.experiment_log import EpisodeLogger, EpisodeRecord, FailureReason
from interface.spec import RobotSpec, load_robot_spec
from motion.expert.approach_expert import ApproachExpert
from motion.expert.push_to_expert import PushToExpert
from motion.learned.dataset_writer import LeRobotEpisodeWriter
from sim.envs.approach_env import ApproachEnv
from sim.envs.push_to_env import PushToEnv

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_SPEC_PATH = _REPO_ROOT / "robot_spec.yaml"
_DEFAULT_TASKS_PATH = _REPO_ROOT / "configs" / "tasks" / "tasks.yaml"
_RAND_DIR = _REPO_ROOT / "configs" / "randomization"

_WORKER_STATE: dict[str, Any] = {}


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


def _compute_config_hash(spec_path: Path, task: str, randomization: str) -> str:
    digest = hashlib.sha256()
    digest.update(f"task={task};rand={randomization};".encode())
    paths = [spec_path, _DEFAULT_TASKS_PATH]
    rand_yaml = _RAND_DIR / f"{randomization}.yaml"
    if rand_yaml.exists():
        paths.append(rand_yaml)
    for path in paths:
        if path.exists():
            digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def _collect_hardware_info() -> dict[str, Any]:
    cpu_model = platform.processor() or "unknown"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                _, _, val = line.partition(":")
                if val.strip():
                    cpu_model = val.strip()
                    break

    ram_gb: float | None = None
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    ram_gb = round(int(parts[1]) / (1024.0 * 1024.0), 2)
                break
    if ram_gb is None and hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                ram_gb = round((pages * page_size) / (1024.0**3), 2)
        except (ValueError, OSError):
            ram_gb = None

    return {
        "cpu_model": cpu_model,
        "cpu_count": os.cpu_count() or 1,
        "ram_gb": ram_gb,
        "platform": platform.platform(),
        "mujoco_gl": os.environ.get("MUJOCO_GL", "default"),
    }


def _make_env_and_expert(
    task: Literal["approach", "push_to"],
    spec: RobotSpec,
    randomization: str,
    render_camera: bool,
) -> tuple[ApproachEnv | PushToEnv, ApproachExpert | PushToExpert]:
    if task == "approach":
        return (
            ApproachEnv(spec=spec, randomization=randomization, render_camera=render_camera),
            ApproachExpert(spec),
        )
    if task == "push_to":
        return (
            PushToEnv(spec=spec, randomization=randomization, render_camera=render_camera),
            PushToExpert(spec),
        )
    raise ValueError(f"Unsupported task '{task}'; expected 'approach' or 'push_to'")


def _extract_lighting_label(priv: dict[str, Any], randomization: str) -> str:
    ep_dr = priv.get("episode_randomization")
    intensity = getattr(ep_dr, "light_intensity", None)
    if isinstance(intensity, (int, float)) and math.isfinite(float(intensity)):
        return f"{randomization}:intensity={float(intensity):.2f}"
    return randomization


def _run_single_attempt(
    env: ApproachEnv | PushToEnv,
    expert: ApproachExpert | PushToExpert,
    attempt_seed: int,
    policy_hz: float,
    randomization: str,
) -> dict[str, Any]:
    obs, info = env.reset(seed=attempt_seed)
    expert.reset()

    init_priv = info["privileged"]
    object_id = next(iter(init_priv["objects"].keys()))
    start_pose = {
        "x": float(init_priv["robot_pos_xyz"][0]),
        "y": float(init_priv["robot_pos_xyz"][1]),
        "yaw_deg": float(init_priv["robot_yaw_deg"]),
    }
    lighting = _extract_lighting_label(init_priv, randomization)

    frames: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
    step_idx = 0
    terminated = False
    truncated = False

    while not (terminated or truncated):
        action = expert.act(obs, info["privileged"])
        frames.append(
            (
                obs["image"].copy(),
                obs["state"].copy(),
                action.copy(),
                step_idx / policy_hz,
            )
        )
        obs, _, terminated, truncated, info = env.step(action)
        step_idx += 1

    success = bool(info["success"])
    raw_reason = info.get("failure_reason")
    failure_reason: FailureReason | None
    if success:
        failure_reason = None
    elif isinstance(raw_reason, FailureReason):
        failure_reason = raw_reason
    elif raw_reason is not None:
        failure_reason = FailureReason(str(raw_reason))
    else:
        failure_reason = FailureReason.OTHER

    extra_metrics: dict[str, float] = {}
    for key in ("distance_m", "heading_err_deg", "object_to_goal_m", "robot_to_object_m"):
        val = info.get(key)
        if isinstance(val, (int, float)) and math.isfinite(float(val)):
            extra_metrics[key] = float(val)

    priv_end = info["privileged"]
    return {
        "seed": attempt_seed,
        "success": success,
        "failure_reason": failure_reason,
        "object_id": object_id,
        "start_pose": start_pose,
        "lighting": lighting,
        "duration_s": float(info.get("step_count", step_idx)) / policy_hz,
        "reflex_triggers": int(priv_end.get("reflex_trigger_count", 0)),
        "extra_metrics": extra_metrics,
        "frames": frames if success else None,
    }


def _close_worker() -> None:
    env = _WORKER_STATE.pop("env", None)
    if env is not None:
        with contextlib.suppress(Exception):
            env.close()
    _WORKER_STATE.clear()


def _init_worker(
    task: Literal["approach", "push_to"],
    spec_path_str: str,
    randomization: str,
    render_camera: bool,
) -> None:
    spec = load_robot_spec(spec_path_str)
    env, expert = _make_env_and_expert(task, spec, randomization, render_camera)
    _WORKER_STATE["env"] = env
    _WORKER_STATE["expert"] = expert
    _WORKER_STATE["policy_hz"] = float(spec.control.policy_hz)
    _WORKER_STATE["randomization"] = randomization
    atexit.register(_close_worker)


def _worker_run_attempt(attempt_seed: int) -> dict[str, Any]:
    return _run_single_attempt(
        _WORKER_STATE["env"],
        _WORKER_STATE["expert"],
        attempt_seed=attempt_seed,
        policy_hz=_WORKER_STATE["policy_hz"],
        randomization=_WORKER_STATE["randomization"],
    )


def collect_demos(
    task: Literal["approach", "push_to"],
    num_demos: int,
    randomization: str = "full",
    output_dir: Path | str = Path("data/demos"),
    seed: int = 0,
    workers: int = 1,
    render_camera: bool = True,
    max_attempts: int | None = None,
    spec_path: Path | str = _DEFAULT_SPEC_PATH,
    compress: bool = True,
) -> dict[str, Any]:
    """Run privileged experts under DR and save successful episodes in LeRobot format."""
    if task not in ("approach", "push_to"):
        raise ValueError(f"Unsupported task '{task}'")
    if num_demos < 1:
        raise ValueError(f"num_demos must be >= 1, got {num_demos}")
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")

    resolved_spec_path = Path(spec_path)
    spec = load_robot_spec(resolved_spec_path)
    policy_hz = float(spec.control.policy_hz)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    attempt_limit = (
        max_attempts if max_attempts is not None else max(num_demos * 5, num_demos + 30)
    )
    if attempt_limit < num_demos:
        raise ValueError(f"max_attempts ({attempt_limit}) must be >= num_demos ({num_demos})")

    git_commit = _git_commit()
    config_hash = _compute_config_hash(resolved_spec_path, task, randomization)
    logger = EpisodeLogger(out_path / "attempts.jsonl")
    writer = LeRobotEpisodeWriter(
        out_path, spec=spec, task_name=task, fps=int(round(policy_hz)), compress=compress
    )

    attempted = 0
    saved = 0
    total_frames = 0
    t_start = time.perf_counter()

    def _record_result(res: dict[str, Any], attempt_idx: int) -> None:
        nonlocal saved, total_frames
        logger.log(
            EpisodeRecord(
                episode_id=f"{task}_attempt_{attempt_idx:06d}",
                task=task,
                split="train",
                seed=res["seed"],
                git_commit=git_commit,
                config_hash=config_hash,
                start_pose=res["start_pose"],
                object_id=res["object_id"],
                lighting=res["lighting"],
                success=res["success"],
                duration_s=res["duration_s"],
                reflex_triggers=res["reflex_triggers"],
                failure_reason=res["failure_reason"],
                extra_metrics=res["extra_metrics"],
            )
        )
        if not res["success"] or saved >= num_demos:
            return

        frames = res["frames"]
        assert frames is not None
        writer.start_episode()
        for img, state, action, ts in frames:
            writer.add_frame(img, state, action, ts)
        writer.commit_episode(
            {
                "success": True,
                "seed": res["seed"],
                "task": task,
                "randomization": randomization,
                "object_id": res["object_id"],
                "start_pose": res["start_pose"],
                "lighting": res["lighting"],
                "duration_s": res["duration_s"],
                "reflex_triggers": res["reflex_triggers"],
                "git_commit": git_commit,
                "config_hash": config_hash,
            }
        )
        saved += 1
        total_frames += len(frames)

    if workers == 1:
        env, expert = _make_env_and_expert(task, spec, randomization, render_camera)
        try:
            while saved < num_demos and attempted < attempt_limit:
                res = _run_single_attempt(
                    env,
                    expert,
                    attempt_seed=seed + attempted,
                    policy_hz=policy_hz,
                    randomization=randomization,
                )
                _record_result(res, attempted)
                attempted += 1
        finally:
            env.close()
    else:
        mp_ctx = multiprocessing.get_context("spawn")
        max_inflight = min(attempt_limit, workers * 2)
        next_submit = 0
        pending: dict[Future[dict[str, Any]], int] = {}

        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp_ctx,
            initializer=_init_worker,
            initargs=(task, str(resolved_spec_path), randomization, render_camera),
        ) as executor:
            while next_submit < max_inflight:
                fut = executor.submit(_worker_run_attempt, seed + next_submit)
                pending[fut] = next_submit
                next_submit += 1

            completed_buf: dict[int, dict[str, Any]] = {}
            next_consume = 0
            while pending:
                done_futs, _ = wait(pending.keys(), return_when=FIRST_COMPLETED)
                for fut in done_futs:
                    idx = pending.pop(fut)
                    completed_buf[idx] = fut.result()

                while next_consume in completed_buf:
                    res = completed_buf.pop(next_consume)
                    _record_result(res, next_consume)
                    attempted += 1
                    next_consume += 1

                if saved >= num_demos:
                    for fut in list(pending.keys()):
                        fut.cancel()
                    break

                while len(pending) < max_inflight and next_submit < attempt_limit:
                    fut = executor.submit(_worker_run_attempt, seed + next_submit)
                    pending[fut] = next_submit
                    next_submit += 1

    info_path = writer.finalize()
    elapsed_s = max(time.perf_counter() - t_start, 1e-6)
    demos_per_hour = (saved / elapsed_s) * 3600.0
    demos_per_day = demos_per_hour * 24.0

    return {
        "task": task,
        "randomization": randomization,
        "output_dir": str(out_path),
        "info_path": str(info_path),
        "saved_episodes": saved,
        "attempted_episodes": attempted,
        "success_rate": float(saved / attempted) if attempted > 0 else 0.0,
        "total_frames": total_frames,
        "workers": workers,
        "render_camera": render_camera,
        "elapsed_s": elapsed_s,
        "demos_per_hour": demos_per_hour,
        "demos_per_day": demos_per_day,
        "hardware": _collect_hardware_info(),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for demo collection."""
    parser = argparse.ArgumentParser(
        description="Collect LeRobot-compatible expert demonstrations in MuJoCo."
    )
    parser.add_argument("--task", choices=("approach", "push_to"), default="approach")
    parser.add_argument("--num-demos", type=int, default=20)
    parser.add_argument("--randomization", choices=("none", "light", "full"), default="full")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--no-compress", action="store_true")
    parser.add_argument("--benchmark-rate", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for collecting demonstrations or benchmarking collection rate."""
    args = build_arg_parser().parse_args(argv)

    def _run_to_dir(target_dir: Path) -> dict[str, Any]:
        return collect_demos(
            task=args.task,
            num_demos=args.num_demos,
            randomization=args.randomization,
            output_dir=target_dir,
            seed=args.seed,
            workers=args.workers,
            render_camera=not args.no_render,
            compress=not args.no_compress,
        )

    if args.benchmark_rate and args.output_dir is None:
        with tempfile.TemporaryDirectory(prefix="demo_bench_") as tmp_dir:
            res = _run_to_dir(Path(tmp_dir))
    else:
        out_dir = args.output_dir or Path("data/demos") / args.task
        res = _run_to_dir(out_dir)

    hw = res["hardware"]
    print(
        f"[{res['task']}] saved={res['saved_episodes']}/{res['attempted_episodes']} "
        f"({res['success_rate'] * 100:.1f}%), frames={res['total_frames']}, "
        f"workers={res['workers']}, render={res['render_camera']}, "
        f"elapsed={res['elapsed_s']:.2f}s"
    )
    print(
        f"Throughput: {res['demos_per_hour']:.1f} demos/hour | "
        f"{res['demos_per_day']:.0f} demos/day "
        f"({'PASS' if res['demos_per_day'] >= 1000 else 'BELOW_1000'} DoD >= 1000/day)"
    )
    print(
        f"Hardware: cpu={hw['cpu_model']} ({hw['cpu_count']} cores), "
        f"ram={hw['ram_gb']} GB, gl={hw['mujoco_gl']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
