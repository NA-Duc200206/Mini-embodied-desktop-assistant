"""CLI to verify LeRobot API signatures and convert `.npz`/JSONL demo datasets."""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

from motion.learned.lerobot_bridge import (
    SUPPORTED_CHANNEL_DIM_NAMES,
    SUPPORTED_IMAGE_SIZES,
    convert_npz_dataset_to_lerobot,
    detect_lerobot_api,
    load_lerobot_dataset_class,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_SPEC_PATH = _REPO_ROOT / "robot_spec.yaml"


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for LeRobot dataset conversion."""
    parser = argparse.ArgumentParser(
        description="Convert validated .npz/JSONL demo datasets to LeRobotDataset format."
    )
    parser.add_argument("--source", type=Path, default=None, help="Source .npz/JSONL dataset dir.")
    parser.add_argument("--target", type=Path, default=None, help="Target LeRobot output dir.")
    parser.add_argument("--repo-id", type=str, default=None, help="Dataset repo_id metadata.")
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="Optional prefix limit (e.g., 1000 or 3000 for scaling curves).",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        choices=SUPPORTED_IMAGE_SIZES,
        default=None,
        help="Optional square image size override (96, 128, or 224).",
    )
    parser.add_argument(
        "--no-proprio",
        action="store_true",
        help="Exclude observation.state from converted dataset.",
    )
    parser.add_argument(
        "--no-videos",
        action="store_true",
        help="Store frames as image features instead of encoded videos.",
    )
    parser.add_argument(
        "--channel-dim-name",
        choices=SUPPORTED_CHANNEL_DIM_NAMES,
        default="channel",
        help="Name for the RGB channel axis in dataset metadata.",
    )
    parser.add_argument(
        "--spec",
        type=Path,
        default=_DEFAULT_SPEC_PATH,
        help="Path to robot_spec.yaml.",
    )
    parser.add_argument(
        "--check-api",
        action="store_true",
        help="Inspect installed LeRobotDataset API signatures and exit.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for inspecting `lerobot` API or converting demo datasets."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.check_api:
        dataset_cls, version = load_lerobot_dataset_class()
        caps = detect_lerobot_api(dataset_cls, lerobot_version=version)
        print(json.dumps(dataclasses.asdict(caps), indent=2, ensure_ascii=False))
        return 0

    missing = [
        flag
        for flag, val in (
            ("--source", args.source),
            ("--target", args.target),
            ("--repo-id", args.repo_id),
        )
        if val is None
    ]
    if missing:
        parser.error(f"Missing required arguments: {', '.join(missing)}")

    manifest = convert_npz_dataset_to_lerobot(
        source_dir=args.source,
        target_dir=args.target,
        repo_id=args.repo_id,
        max_episodes=args.max_episodes,
        spec_path=args.spec,
        image_size=args.image_size,
        include_proprio=not args.no_proprio,
        use_videos=not args.no_videos,
        channel_dim_name=args.channel_dim_name,
    )
    manifest_path = Path(args.target) / "meta" / "conversion_manifest.json"
    print(
        f"[{manifest['repo_id']}] episodes={manifest['num_episodes']}, "
        f"frames={manifest['total_frames']}, image_size={manifest['image_size']}, "
        f"include_proprio={manifest['include_proprio']}, use_videos={manifest['use_videos']}, "
        f"manifest={manifest_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
