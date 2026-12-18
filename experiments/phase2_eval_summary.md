# Phase 2 Evaluation Summary

- **Git base commit:** `22c2f14`
- **Randomization preset:** `none` (frozen `test_seen` and `test_unseen` scenarios from Phase 0)
- **Evaluation command:** `MUJOCO_GL=egl uv run --no-sync python scripts/evaluate_phase2.py --agents visual_servoing_approach look_at_pid --splits test_seen test_unseen`
- **Evaluated source fingerprint:** `53ab49adbd50ebae822cf8f507ddfe9d8bc46610d0c89df2a58148477afa1394` (aggregate hash over `motion/classic/__init__.py`, `motion/classic/detector.py`, `motion/classic/look_at_pid.py`, `motion/classic/visual_servoing.py`, and `scripts/evaluate_phase2.py`).
- **Raw episode logs:** [`experiments/eval_logs/`](eval_logs/)
- **Provenance:** the baseline implementation was evaluated in a modified working tree based on `22c2f14`; the evaluator's `git_commit` field records that base commit. The source fingerprint identifies the implementation used for these results.

## Primary and Secondary Metrics

| Agent | Task | Split | Episodes | Success Rate | Mean Completion (s) | Reflex Triggers (Total / Mean) |
|---|---|---|---:|---:|---:|---:|
| `approach_expert` | `approach` | `test_seen` | 100/100 | 100.0% | 2.32 | 1125 / 11.25 |
| `approach_expert` | `approach` | `test_unseen` | 100/100 | 100.0% | 2.69 | 1706 / 17.06 |
| `push_to_expert` | `push_to` | `test_seen` | 97/100 | 97.0% | 6.62 | 30900 / 309.00 |
| `push_to_expert` | `push_to` | `test_unseen` | 99/100 | 99.0% | 7.26 | 30755 / 307.55 |
| `visual_servoing_approach` | `approach` | `test_seen` | 68/100 | 68.0% | 5.39 | 20850 / 208.50 |
| `visual_servoing_approach` | `approach` | `test_unseen` | 23/100 | 23.0% | 8.10 | 56212 / 562.12 |
| `look_at_pid` | `look_at` | `test_seen` | 61/100 | 61.0% | 15.00 | 17822 / 178.22 |
| `look_at_pid` | `look_at` | `test_unseen` | 15/100 | 15.0% | 15.00 | 43784 / 437.84 |

For `look_at_pid`, an episode counts as successful when the target stays within the configured center tolerance for at least 80% of the episode. Each tracking episode runs for the full 15-second task timeout.

## Look-At Tracking Metrics

| Agent | Split | Mean % Time Centered | Mean Tracking Latency (ms) | Mean Angular Jitter (deg) |
|---|---|---:|---:|---:|
| `look_at_pid` | `test_seen` | 62.3% | 565.3 | 1.21 |
| `look_at_pid` | `test_unseen` | 17.3% | 1750.7 | 1.82 |

## Failure Breakdown (`FailureReason`)

| Agent | Split | timeout | fell_off | lost_target | collision | other |
|---|---|---:|---:|---:|---:|---:|
| `approach_expert` | `test_seen` | 0 | 0 | 0 | 0 | 0 |
| `approach_expert` | `test_unseen` | 0 | 0 | 0 | 0 | 0 |
| `push_to_expert` | `test_seen` | 2 | 1 | 0 | 0 | 0 |
| `push_to_expert` | `test_unseen` | 1 | 0 | 0 | 0 | 0 |
| `visual_servoing_approach` | `test_seen` | 32 | 0 | 0 | 0 | 0 |
| `visual_servoing_approach` | `test_unseen` | 77 | 0 | 0 | 0 | 0 |
| `look_at_pid` | `test_seen` | 0 | 0 | 39 | 0 | 0 |
| `look_at_pid` | `test_unseen` | 0 | 0 | 85 | 0 | 0 |

The four expert failures are detailed in [`phase2_report.md`](phase2_report.md). No robot fell from the desk in any of the 400 expert episodes or 400 classical-baseline episodes.

## Demo Collection Throughput (`full` DR, 4 workers, `render=True`)

- **Measured hardware:** Intel Core Ultra 7 155H (22 cores), 15.13 GB RAM, Linux, `MUJOCO_GL=egl`, 224×224 RGB images (`compress=True`).

| Task | Successful / Attempts | Frames | Time (s) | Demos/hour | Estimate (demos/day) | Result (`>= 1,000/day`) |
|---|---:|---:|---:|---:|---:|---|
| `approach` | 30/35 (85.7%) | 1639 | 25.87 | 4174.8 | 100194 | **PASS** |
| `push_to` | 30/43 (69.8%) | 9210 | 124.96 | 864.3 | 20743 | **PASS** |
