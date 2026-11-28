"""Generate or verify frozen Phase 0 test suites (`test_seen.json`, `test_unseen.json`)."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from interface.experiment_log import compute_file_sha256

ROOT = Path(__file__).resolve().parent.parent
TASKS_DIR = ROOT / "configs" / "tasks"
REQUIRED_FROZEN_FILES = ("test_seen.json", "test_unseen.json")

MIN_ROBOT_OBJECT_DIST_M = 0.14
MIN_OBJECT_GOAL_DIST_M = 0.12
MIN_ROBOT_GOAL_DIST_M = 0.14

SEEN_OBJECTS = ["mug_red", "block_blue", "sticky_note_yellow", "pen_black"]
UNSEEN_OBJECTS = ["bottle_green", "cube_orange", "eraser_white", "can_silver"]

SEEN_TEXTURES = ["wood_oak", "matte_white", "desk_gray"]
UNSEEN_TEXTURES = ["wood_walnut_dark", "slate_blue", "patterned_grid"]

SEEN_LIGHTING = ["neutral_5000k", "warm_4200k", "cool_6200k"]
UNSEEN_LIGHTING = ["dim_warm_3500k", "bright_cool_7400k", "side_shadow_40deg"]


def _generate_split(
    split_name: str,
    master_seed: int,
    seed_offset: int,
    count: int,
    objects: list[str],
    textures: list[str],
    lighting_pool: list[str],
    rx_bounds: tuple[float, float],
    ry_bounds: tuple[float, float],
    yaw_bounds_deg: tuple[float, float],
    ox_bounds: tuple[float, float],
    oy_bounds: tuple[float, float],
) -> dict[str, object]:
    rng = np.random.default_rng(master_seed)
    scenarios: list[dict[str, object]] = []
    for idx in range(count):
        task = "approach" if idx < count // 2 else "push_to"
        while True:
            rx = round(float(rng.uniform(*rx_bounds)), 4)
            ry = round(float(rng.uniform(*ry_bounds)), 4)
            ryaw = round(float(rng.uniform(*yaw_bounds_deg)), 2)
            ox = round(float(rng.uniform(*ox_bounds)), 4)
            oy = round(float(rng.uniform(*oy_bounds)), 4)
            if math.hypot(ox - rx, oy - ry) < MIN_ROBOT_OBJECT_DIST_M:
                continue
            goal_zone: dict[str, float] | None = None
            if task == "push_to":
                gx = round(float(rng.uniform(0.14, 0.28)), 4)
                gy = round(float(rng.uniform(-0.18, 0.18)), 4)
                if (
                    math.hypot(gx - ox, gy - oy) < MIN_OBJECT_GOAL_DIST_M
                    or math.hypot(gx - rx, gy - ry) < MIN_ROBOT_GOAL_DIST_M
                ):
                    continue
                goal_zone = {"x": gx, "y": gy, "radius_m": 0.04}
            break

        entry: dict[str, object] = {
            "id": f"{split_name}_{idx + 1:03d}",
            "seed": seed_offset + idx,
            "task": task,
            "robot_start": {"x": rx, "y": ry, "yaw_deg": ryaw},
            "object_id": objects[int(rng.integers(0, len(objects)))],
            "object_pos": {"x": ox, "y": oy},
            "table_texture": textures[int(rng.integers(0, len(textures)))],
            "lighting": lighting_pool[int(rng.integers(0, len(lighting_pool)))],
        }
        if goal_zone is not None:
            entry["goal_zone"] = goal_zone
        scenarios.append(entry)

    return {
        "split": split_name,
        "master_seed": master_seed,
        "count": count,
        "scenarios": scenarios,
    }


def generate() -> None:
    TASKS_DIR.mkdir(parents=True, exist_ok=True)
    seen = _generate_split(
        split_name="test_seen",
        master_seed=20260001,
        seed_offset=10000,
        count=200,
        objects=SEEN_OBJECTS,
        textures=SEEN_TEXTURES,
        lighting_pool=SEEN_LIGHTING,
        rx_bounds=(-0.24, -0.08),
        ry_bounds=(-0.14, 0.14),
        yaw_bounds_deg=(-45.0, 45.0),
        ox_bounds=(0.02, 0.18),
        oy_bounds=(-0.14, 0.14),
    )
    unseen = _generate_split(
        split_name="test_unseen",
        master_seed=20260002,
        seed_offset=20000,
        count=200,
        objects=UNSEEN_OBJECTS,
        textures=UNSEEN_TEXTURES,
        lighting_pool=UNSEEN_LIGHTING,
        rx_bounds=(-0.30, -0.05),
        ry_bounds=(-0.20, 0.20),
        yaw_bounds_deg=(-90.0, 90.0),
        ox_bounds=(0.00, 0.24),
        oy_bounds=(-0.20, 0.20),
    )

    seen_path = TASKS_DIR / "test_seen.json"
    unseen_path = TASKS_DIR / "test_unseen.json"
    seen_path.write_text(json.dumps(seen, indent=2) + "\n", encoding="utf-8")
    unseen_path.write_text(json.dumps(unseen, indent=2) + "\n", encoding="utf-8")

    checksums = {
        "test_seen.json": compute_file_sha256(seen_path),
        "test_unseen.json": compute_file_sha256(unseen_path),
    }
    (TASKS_DIR / "checksums.json").write_text(
        json.dumps(checksums, indent=2) + "\n", encoding="utf-8"
    )
    print("Generated frozen test sets and checksums.json:")
    for fname, digest in checksums.items():
        print(f"  {fname}: {digest}")


def verify() -> int:
    checksums_path = TASKS_DIR / "checksums.json"
    if not checksums_path.exists():
        print("ERROR: checksums.json not found", file=sys.stderr)
        return 1
    expected = json.loads(checksums_path.read_text(encoding="utf-8"))
    if not isinstance(expected, dict):
        print("ERROR: checksums.json must contain a JSON object", file=sys.stderr)
        return 1
    missing_keys = set(REQUIRED_FROZEN_FILES) - set(expected.keys())
    if missing_keys:
        print(
            f"ERROR: checksums.json missing required entries: {sorted(missing_keys)}",
            file=sys.stderr,
        )
        return 1
    ok = True
    for fname in REQUIRED_FROZEN_FILES:
        expected_hash = expected[fname]
        fpath = TASKS_DIR / fname
        if not fpath.exists():
            print(f"ERROR: missing frozen file {fpath}", file=sys.stderr)
            ok = False
            continue
        actual_hash = compute_file_sha256(fpath)
        if actual_hash != expected_hash:
            print(
                f"ERROR: checksum mismatch for {fname}: {actual_hash} != {expected_hash}",
                file=sys.stderr,
            )
            ok = False
    if ok:
        print("OK: frozen test sets match checksums.json")
        return 0
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate or verify frozen test sets.")
    parser.add_argument(
        "--verify", action="store_true", help="Verify existing frozen files against checksums.json"
    )
    args = parser.parse_args()
    if args.verify:
        return verify()
    generate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
