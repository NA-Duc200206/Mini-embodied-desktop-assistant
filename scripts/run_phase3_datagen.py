"""Orchestrate Phase 3 demo generation, seed-disjoint checks, LeRobot scaling splits, and report."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from interface.experiment_log import compute_file_sha256
from interface.spec import load_robot_spec
from motion.learned.dataset_writer import DatasetReader, _atomic_write_text
from motion.learned.lerobot_bridge import SUPPORTED_IMAGE_SIZES, convert_npz_dataset_to_lerobot
from scripts.collect_demos import collect_demos

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_SPEC_PATH = _REPO_ROOT / "robot_spec.yaml"
_TASKS_DIR = _REPO_ROOT / "configs" / "tasks"
_FROZEN_SPLIT_FILES: tuple[str, ...] = ("test_seen.json", "test_unseen.json")

DEFAULT_TASK_SEEDS: dict[str, int] = {
    "approach": 100_000,
    "push_to": 200_000,
}
DEFAULT_SCALING_SPLITS: tuple[int, ...] = (1000, 3000, 10000)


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


def load_frozen_seeds(tasks_dir: Path | str = _TASKS_DIR) -> set[int]:
    """Load all scenario seeds from frozen `test_seen.json` and `test_unseen.json`."""
    root = Path(tasks_dir)
    seeds: set[int] = set()
    for filename in _FROZEN_SPLIT_FILES:
        split_path = root / filename
        data = json.loads(split_path.read_text(encoding="utf-8"))
        for scenario in data.get("scenarios", []):
            seeds.add(int(scenario["seed"]))
    return seeds


def assert_seed_range_disjoint(
    start_seed: int,
    max_attempts: int,
    frozen_seeds: set[int],
) -> None:
    """Raise ValueError if `[start_seed, start_seed + max_attempts)` overlaps frozen test seeds."""
    if max_attempts < 1:
        raise ValueError(f"max_attempts must be >= 1, got {max_attempts}")
    end_seed = start_seed + max_attempts
    overlap = sorted(s for s in frozen_seeds if start_seed <= s < end_seed)
    if overlap:
        sample = overlap[:5]
        raise ValueError(
            f"Training seed range [{start_seed}, {end_seed}) overlaps frozen test seeds: {sample}"
        )


def assert_dataset_seeds_disjoint(
    dataset_dir: Path | str,
    frozen_seeds: set[int],
) -> dict[str, Any]:
    """Verify every recorded seed in `meta/episodes.jsonl` and `attempts.jsonl` is disjoint."""
    root = Path(dataset_dir)
    seen_seeds: list[int] = []
    overlaps: set[int] = set()

    ep_jsonl = root / "meta" / "episodes.jsonl"
    if ep_jsonl.exists():
        for line in ep_jsonl.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            rec = json.loads(stripped)
            meta = rec.get("metadata", {})
            if "seed" in meta:
                s = int(meta["seed"])
                seen_seeds.append(s)
                if s in frozen_seeds:
                    overlaps.add(s)

    attempts_jsonl = root / "attempts.jsonl"
    if attempts_jsonl.exists():
        for line in attempts_jsonl.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            rec = json.loads(stripped)
            if "seed" in rec:
                s = int(rec["seed"])
                seen_seeds.append(s)
                if s in frozen_seeds:
                    overlaps.add(s)

    if overlaps:
        raise ValueError(
            f"Dataset {root} contains seeds overlapping frozen test sets: {sorted(overlaps)[:5]}"
        )

    return {
        "num_checked_episodes": len(seen_seeds),
        "min_seed": min(seen_seeds) if seen_seeds else None,
        "max_seed": max(seen_seeds) if seen_seeds else None,
        "disjoint_from_frozen": True,
    }


def directory_size_mb(path: Path | str) -> float:
    """Compute recursive size of a directory in MiB."""
    root = Path(path)
    if not root.exists():
        return 0.0
    total_bytes = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    return round(total_bytes / (1024.0 * 1024.0), 2)


def _format_split_label(split_k: int) -> str:
    if split_k >= 1000 and split_k % 1000 == 0:
        return f"{split_k // 1000}k"
    return str(split_k)


def render_datasets_markdown(report: dict[str, Any]) -> str:
    """Render a reproducible Markdown summary report for generated Phase 3 datasets."""
    hw = report.get("hardware") or {}
    lines: list[str] = [
        "# Phase 3 — Generated Simulation Datasets",
        "",
        "## Run Metadata",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Git commit:** `{report['git_commit']}`",
        f"- **Spec hash (SHA-256):** `{report['spec_hash']}`",
        f"- **Randomization preset:** `{report['randomization']}`",
        f"- **Target demos per task:** `{report['num_demos']}`",
        f"- **Scaling splits:** `{report['scaling_splits']}`",
        f"- **Hardware:** cpu=`{hw.get('cpu_model', 'unknown')}` "
        f"({hw.get('cpu_count', '?')} cores), ram=`{hw.get('ram_gb', '?')} GB`, "
        f"gl=`{hw.get('mujoco_gl', 'default')}`",
        "",
        "## Raw `.npz` Datasets",
        "",
        "| Task | Seed Start | Saved / Attempted | Success Rate | Frames | Size (MB) | "
        "Elapsed (s) | Demos/Day | Validated | Disjoint Frozen | Cleaned Up |",
        "|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|",
    ]
    for item in report.get("raw_datasets", []):
        lines.append(
            f"| `{item['task']}` | {item['seed_start']} | "
            f"{item['saved_episodes']} / {item['attempted_episodes']} | "
            f"{item['success_rate'] * 100:.1f}% | {item['total_frames']} | "
            f"{item['size_mb']:.2f} | {item['elapsed_s']:.2f} | {item['demos_per_day']:.0f} | "
            f"{'PASS' if item['validated'] else 'FAIL'} | "
            f"{'PASS' if item['disjoint_from_frozen'] else 'FAIL'} | "
            f"{'yes' if item['cleaned_up'] else 'no'} |"
        )

    lines.extend(
        [
            "",
            "## Converted LeRobot Scaling Splits",
            "",
        ]
    )
    converted = report.get("converted_splits", [])
    if converted:
        lines.extend(
            [
                "| Repo ID | Task | Split | Episodes | Frames | Size (MB) | "
                "Videos | Image Size | Target Dir |",
                "|---|---|---:|---:|---:|---:|:---:|---:|---|",
            ]
        )
        for sp in converted:
            lines.append(
                f"| `{sp['repo_id']}` | `{sp['task']}` | {sp['split_label']} | "
                f"{sp['num_episodes']} | {sp['total_frames']} | {sp['size_mb']:.2f} | "
                f"{'yes' if sp['use_videos'] else 'no'} | {sp['image_size']} | "
                f"`{sp['target_dir']}` |"
            )
    else:
        lines.append("_No LeRobot conversions were executed in this run (`--skip-convert`)._")

    lines.extend(
        [
            "",
            "## Reproduction Notes",
            "",
            "- Use `--cleanup-npz` after converting to MP4 video (`use_videos=True`) to avoid "
            "keeping large raw `.npz` dumps on disk.",
            "- Staged workflow for limited laptop disk: collect `1k` fail-fast first, convert "
            "to LeRobot MP4, validate `approach 1k` on Colab, then scale up to `3k` / `10k`.",
            "",
            "```bash",
            "# Fail-fast 1k approach",
            "MUJOCO_GL=egl uv run --no-sync python scripts/run_phase3_datagen.py \\",
            "  --tasks approach --num-demos 1000 --scaling-splits 1000 \\",
            "  --randomization full --workers 8 --cleanup-npz",
            "",
            "# Full 1k / 3k / 10k collection (requires sufficient free disk)",
            "MUJOCO_GL=egl uv run --no-sync python scripts/run_phase3_datagen.py \\",
            "  --tasks approach push_to --num-demos 10000 --scaling-splits 1000 3000 10000 \\",
            "  --randomization full --workers 8 --cleanup-npz",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def run_phase3_datagen(
    *,
    tasks: tuple[Literal["approach", "push_to"], ...] = ("approach", "push_to"),
    num_demos: int = 10_000,
    scaling_splits: tuple[int, ...] = DEFAULT_SCALING_SPLITS,
    randomization: str = "full",
    output_root: Path | str = Path("data/demos"),
    lerobot_root: Path | str = Path("data/lerobot"),
    repo_prefix: str = "local",
    workers: int = 4,
    render_camera: bool = True,
    task_seeds: dict[str, int] | None = None,
    convert: bool = True,
    use_videos: bool = True,
    image_size: int | None = None,
    cleanup_npz_after_convert: bool = False,
    overwrite: bool = False,
    report_path: Path | str | None = Path("experiments/phase3_datasets.md"),
    spec_path: Path | str = _DEFAULT_SPEC_PATH,
    tasks_dir: Path | str = _TASKS_DIR,
    dataset_cls: type[Any] | None = None,
) -> dict[str, Any]:
    """Collect disjoint-seed demos, validate them, export LeRobot scaling splits, and report."""
    if num_demos < 1:
        raise ValueError(f"num_demos must be >= 1, got {num_demos}")
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    if not tasks:
        raise ValueError("tasks must be non-empty")

    resolved_spec_path = Path(spec_path)
    spec = load_robot_spec(resolved_spec_path)
    spec_hash = compute_file_sha256(resolved_spec_path)
    frozen_seeds = load_frozen_seeds(tasks_dir)

    seeds_map = dict(DEFAULT_TASK_SEEDS)
    if task_seeds:
        seeds_map.update(task_seeds)

    out_root = Path(output_root)
    lr_root = Path(lerobot_root)
    sorted_splits = sorted({int(k) for k in scaling_splits if int(k) >= 1})

    attempt_limit = max(num_demos * 5, num_demos + 30)
    for task in tasks:
        if task not in ("approach", "push_to"):
            raise ValueError(f"Unsupported task '{task}'; expected 'approach' or 'push_to'")
        assert_seed_range_disjoint(int(seeds_map[task]), attempt_limit, frozen_seeds)

    raw_summaries: list[dict[str, Any]] = []
    converted_summaries: list[dict[str, Any]] = []
    hardware_info: dict[str, Any] | None = None

    for task in tasks:
        start_seed = int(seeds_map[task])
        raw_dir = out_root / f"{task}_{num_demos}"
        if raw_dir.exists() and any(raw_dir.iterdir()):
            if not overwrite:
                raise FileExistsError(
                    f"Output directory already exists and is non-empty: {raw_dir}. "
                    "Pass --overwrite to regenerate cleanly."
                )
            shutil.rmtree(raw_dir)

        res = collect_demos(
            task=task,
            num_demos=num_demos,
            randomization=randomization,
            output_dir=raw_dir,
            seed=start_seed,
            workers=workers,
            render_camera=render_camera,
            max_attempts=attempt_limit,
            spec_path=resolved_spec_path,
        )
        hardware_info = res.get("hardware")

        val_summary = DatasetReader().validate(raw_dir, spec)
        disjoint_info = assert_dataset_seeds_disjoint(raw_dir, frozen_seeds)
        raw_size_mb = directory_size_mb(raw_dir)

        task_splits_ok = True
        if convert:
            saved_eps = int(res["saved_episodes"])
            for split_k in sorted_splits:
                if split_k > saved_eps:
                    continue
                split_label = _format_split_label(split_k)
                target_dir = lr_root / f"{task}_{split_label}"
                if target_dir.exists() and any(target_dir.iterdir()):
                    if not overwrite:
                        raise FileExistsError(
                            f"LeRobot target directory already exists and is non-empty: "
                            f"{target_dir}. Pass --overwrite to regenerate cleanly."
                        )
                    shutil.rmtree(target_dir)

                repo_id = f"{repo_prefix}/{task}_{split_label}"
                manifest = convert_npz_dataset_to_lerobot(
                    source_dir=raw_dir,
                    target_dir=target_dir,
                    repo_id=repo_id,
                    max_episodes=split_k,
                    spec_path=resolved_spec_path,
                    image_size=image_size,
                    use_videos=use_videos,
                    dataset_cls=dataset_cls,
                )
                converted_summaries.append(
                    {
                        "repo_id": repo_id,
                        "task": task,
                        "split_k": split_k,
                        "split_label": split_label,
                        "num_episodes": int(manifest["num_episodes"]),
                        "total_frames": int(manifest["total_frames"]),
                        "size_mb": directory_size_mb(target_dir),
                        "use_videos": use_videos,
                        "image_size": manifest["image_size"],
                        "target_dir": str(target_dir),
                    }
                )
        else:
            task_splits_ok = False

        cleaned_up = False
        if cleanup_npz_after_convert and convert and task_splits_ok:
            shutil.rmtree(raw_dir)
            cleaned_up = True

        raw_summaries.append(
            {
                "task": task,
                "seed_start": start_seed,
                "saved_episodes": int(res["saved_episodes"]),
                "attempted_episodes": int(res["attempted_episodes"]),
                "success_rate": float(res["success_rate"]),
                "total_frames": int(val_summary["total_frames"]),
                "size_mb": raw_size_mb,
                "elapsed_s": float(res["elapsed_s"]),
                "demos_per_day": float(res["demos_per_day"]),
                "validated": True,
                "disjoint_from_frozen": bool(disjoint_info["disjoint_from_frozen"]),
                "cleaned_up": cleaned_up,
                "output_dir": str(raw_dir),
            }
        )

    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": _git_commit(),
        "spec_hash": spec_hash,
        "randomization": randomization,
        "num_demos": num_demos,
        "scaling_splits": sorted_splits,
        "hardware": hardware_info,
        "raw_datasets": raw_summaries,
        "converted_splits": converted_summaries,
    }
    if report_path is not None:
        _atomic_write_text(Path(report_path), render_datasets_markdown(report))
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for Phase 3 dataset generation."""
    parser = argparse.ArgumentParser(
        description=(
            "Generate seed-disjoint Phase 3 demo datasets, validate them, "
            "export LeRobot scaling splits, and write a dataset report."
        )
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=("approach", "push_to"),
        default=["approach", "push_to"],
    )
    parser.add_argument("--num-demos", type=int, default=10_000)
    parser.add_argument(
        "--scaling-splits",
        nargs="+",
        type=int,
        default=list(DEFAULT_SCALING_SPLITS),
    )
    parser.add_argument("--randomization", type=str, default="full")
    parser.add_argument("--output-root", type=Path, default=Path("data/demos"))
    parser.add_argument("--lerobot-root", type=Path, default=Path("data/lerobot"))
    parser.add_argument("--repo-prefix", type=str, default="local")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--approach-seed", type=int, default=DEFAULT_TASK_SEEDS["approach"])
    parser.add_argument("--push-to-seed", type=int, default=DEFAULT_TASK_SEEDS["push_to"])
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument(
        "--skip-convert",
        action="store_true",
        help="Only collect and validate .npz datasets (skip LeRobot conversion).",
    )
    parser.add_argument("--no-videos", action="store_true")
    parser.add_argument(
        "--image-size",
        type=int,
        choices=SUPPORTED_IMAGE_SIZES,
        default=None,
    )
    parser.add_argument(
        "--cleanup-npz",
        action="store_true",
        help="Delete raw .npz dir after validation and all LeRobot conversions succeed.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--report-path", type=Path, default=Path("experiments/phase3_datasets.md"))
    parser.add_argument("--spec", type=Path, default=_DEFAULT_SPEC_PATH)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Phase 3 dataset generation."""
    args = build_arg_parser().parse_args(argv)
    report = run_phase3_datagen(
        tasks=tuple(args.tasks),
        num_demos=args.num_demos,
        scaling_splits=tuple(args.scaling_splits),
        randomization=args.randomization,
        output_root=args.output_root,
        lerobot_root=args.lerobot_root,
        repo_prefix=args.repo_prefix,
        workers=args.workers,
        render_camera=not args.no_render,
        task_seeds={
            "approach": args.approach_seed,
            "push_to": args.push_to_seed,
        },
        convert=not args.skip_convert,
        use_videos=not args.no_videos,
        image_size=args.image_size,
        cleanup_npz_after_convert=args.cleanup_npz,
        overwrite=args.overwrite,
        report_path=args.report_path,
        spec_path=args.spec,
    )
    for item in report["raw_datasets"]:
        print(
            f"[{item['task']}] saved={item['saved_episodes']}/{item['attempted_episodes']} "
            f"({item['success_rate'] * 100:.1f}%), frames={item['total_frames']}, "
            f"size_mb={item['size_mb']:.2f}, disjoint={item['disjoint_from_frozen']}, "
            f"cleaned_up={item['cleaned_up']}"
        )
    print(f"Report written to: {args.report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
