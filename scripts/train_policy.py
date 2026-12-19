"""CLI entrypoint for training ACT / Diffusion policies with reproducible manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from interface.experiment_log import compute_file_sha256
from motion.learned.trainer import (
    apply_config_overrides,
    compute_train_config_hash,
    load_train_config,
    train_policy,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_SPEC_PATH = _REPO_ROOT / "robot_spec.yaml"


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for policy training and ablation overrides."""
    parser = argparse.ArgumentParser(
        description="Train ACT or Diffusion policy on a converted LeRobot dataset."
    )
    parser.add_argument("--config", type=Path, required=True, help="Path to train YAML config.")
    parser.add_argument("--dataset-dir", type=Path, default=None, help="Converted LeRobot dir.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Checkpoint output dir.")
    parser.add_argument("--repo-id", type=str, default=None, help="Optional dataset repo_id.")
    parser.add_argument("--spec", type=Path, default=_DEFAULT_SPEC_PATH, help="robot_spec.yaml.")
    parser.add_argument("--device", type=str, default="auto", help="auto, cuda, or cpu.")
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Checkpoint directory to resume from, or 'auto' for checkpoints/latest.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config + overrides and print config_hash without importing torch/lerobot.",
    )

    # Ablation and compute overrides
    parser.add_argument("--image-size", type=int, choices=(96, 128, 224), default=None)
    parser.add_argument("--chunk-len", type=int, choices=(5, 10, 20), default=None)
    parser.add_argument("--n-action-steps", type=int, default=None)
    parser.add_argument("--no-proprio", action="store_true")
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--save-every-steps", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--no-amp", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for training or dry-run validation of ACT / Diffusion configs."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    base_cfg = load_train_config(args.config)
    effective_cfg = apply_config_overrides(
        base_cfg,
        image_size=args.image_size,
        chunk_len=args.chunk_len,
        n_action_steps=args.n_action_steps,
        use_proprio=False if args.no_proprio else None,
        vision_backbone=args.backbone,
        max_episodes=args.max_episodes,
        seed=args.seed,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        save_every_steps=args.save_every_steps,
        num_workers=args.num_workers,
        amp=False if args.no_amp else None,
    )

    if args.dry_run:
        spec_hash = compute_file_sha256(args.spec)
        config_hash = compute_train_config_hash(effective_cfg, spec_hash=spec_hash)
        payload = {
            "spec_hash": spec_hash,
            "config_hash": config_hash,
            "config": effective_cfg.model_dump(mode="json"),
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    missing = [
        flag
        for flag, val in (("--dataset-dir", args.dataset_dir), ("--output-dir", args.output_dir))
        if val is None
    ]
    if missing:
        parser.error(f"Missing required arguments: {', '.join(missing)}")

    manifest = train_policy(
        config=effective_cfg,
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        repo_id=args.repo_id,
        spec_path=args.spec,
        device=args.device,
        resume_from=args.resume,
    )
    manifest_path = Path(args.output_dir) / "train_manifest.json"
    print(
        f"[{manifest['policy_type']}:{manifest['task']}] "
        f"steps={manifest['completed_steps']}, loss={manifest['final_loss']:.6f}, "
        f"wall_time_s={manifest['wall_time_s']:.2f}, peak_vram_mb={manifest['peak_vram_mb']:.1f}, "
        f"manifest={manifest_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
