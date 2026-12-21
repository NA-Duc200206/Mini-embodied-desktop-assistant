# Phase 3 — Generated Simulation Datasets

## Run Metadata

- **Generated (UTC):** `2026-12-20T12:44:42Z`
- **Git commit:** `7f8d3b4`
- **Spec hash (SHA-256):** `af24980caf8617f62cb69080a37f16fb60a7a82ce2ad1a1958d094ec01f63881`
- **Randomization preset:** `full`
- **Target demos per task:** `1000`
- **Scaling splits:** `[1000]`
- **Hardware:** cpu=`Intel(R) Core(TM) Ultra 7 155H` (22 cores), ram=`15.13 GB`, gl=`egl`

## Raw `.npz` Datasets

| Task | Seed Start | Saved / Attempted | Success Rate | Frames | Size (MB) | Elapsed (s) | Demos/Day | Validated | Disjoint Frozen | Cleaned Up |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|
| `approach` | 100000 | 1000 / 1027 | 97.4% | 62085 | 5462.59 | 1105.70 | 78141 | PASS | PASS | no |

## Converted LeRobot Scaling Splits

_No LeRobot conversions were executed in this run (`--skip-convert`)._

## Reproduction Notes

- Use `--cleanup-npz` after converting to MP4 video (`use_videos=True`) to avoid keeping large raw `.npz` dumps on disk.
- Staged workflow for limited laptop disk: collect `1k` fail-fast first, convert to LeRobot MP4, validate `approach 1k` on Colab, then scale up to `3k` / `10k`.

```bash
# Fail-fast 1k approach
MUJOCO_GL=egl uv run --no-sync python scripts/run_phase3_datagen.py \
  --tasks approach --num-demos 1000 --scaling-splits 1000 \
  --randomization full --workers 8 --cleanup-npz

# Full 1k / 3k / 10k collection (requires sufficient free disk)
MUJOCO_GL=egl uv run --no-sync python scripts/run_phase3_datagen.py \
  --tasks approach push_to --num-demos 10000 --scaling-splits 1000 3000 10000 \
  --randomization full --workers 8 --cleanup-npz
```
