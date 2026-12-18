# Phase 2 Evaluation Summary

- **Git commit:** `be408a0`
- **Randomization preset:** `none` (tập kịch bản đóng băng `test_seen` và `test_unseen` từ Giai đoạn 0)
- **Lệnh đánh giá:** `uv run --no-sync python scripts/evaluate_phase2.py --splits test_seen test_unseen --randomization none`
- **Ghi chú trạng thái nhánh:** `visual_servoing` (`visual_servoing_approach`) và `look_at_pid` thuộc PR #20 (`feat/classic-vision-beaslines`, hiện đang ở trạng thái `CLOSED` / chưa merge vào `dev`), nên chưa có số liệu đánh giá chính thức trên `be408a0`.

## Primary & Secondary Metrics

| Agent | Task | Split | Episodes | Success Rate | Mean Completion (s) | Reflex Triggers (Total / Mean) |
|---|---|---|---:|---:|---:|---:|
| `approach_expert` | `approach` | `test_seen` | 100/100 | 100.0% | 2.32 | 1125 / 11.25 |
| `approach_expert` | `approach` | `test_unseen` | 100/100 | 100.0% | 2.69 | 1706 / 17.06 |
| `push_to_expert` | `push_to` | `test_seen` | 97/100 | 97.0% | 6.62 | 30900 / 309.00 |
| `push_to_expert` | `push_to` | `test_unseen` | 99/100 | 99.0% | 7.26 | 30755 / 307.55 |
| `visual_servoing` (`visual_servoing_approach`) | `approach` | `test_seen` / `test_unseen` | N/A | N/A (PR #20 chưa merge vào `dev`) | N/A | N/A |
| `look_at_pid` | `look_at` | `test_seen` / `test_unseen` | N/A | N/A (PR #20 chưa merge vào `dev`) | N/A | N/A |

## Failure Breakdown (`FailureReason`)

| Agent | Split | timeout | fell_off | lost_target | collision | other |
|---|---|---:|---:|---:|---:|---:|
| `approach_expert` | `test_seen` | 0 | 0 | 0 | 0 | 0 |
| `approach_expert` | `test_unseen` | 0 | 0 | 0 | 0 | 0 |
| `push_to_expert` | `test_seen` | 2 | 1 | 0 | 0 | 0 |
| `push_to_expert` | `test_unseen` | 1 | 0 | 0 | 0 | 0 |

Chi tiết 4 tập thất bại (0 lần robot rơi khỏi bàn trên toàn bộ 400 tập):
- `push_to_expert_test_seen_115` (`pen_black`): `timeout` (`object_to_goal_m=0.1285 m`, `robot_to_object_m=0.0968 m`, `path_length_m=3.905 m`, `object_dropped=0.0`).
- `push_to_expert_test_seen_142` (`pen_black`): `timeout` (`object_to_goal_m=0.4375 m`, `robot_to_object_m=0.0992 m`, `path_length_m=3.584 m`, `object_dropped=0.0`).
- `push_to_expert_test_seen_199` (`pen_black`): `fell_off` (`object_to_goal_m=0.1640 m`, `robot_to_object_m=0.0975 m`, `path_length_m=2.723 m`, `object_dropped=1.0` — bút lăn khỏi bàn).
- `push_to_expert_test_unseen_101` (`can_silver`): `timeout` (`object_to_goal_m=0.0864 m`, `robot_to_object_m=0.1144 m`, `path_length_m=3.916 m`, `object_dropped=0.0`).

## Demo Collection Throughput (`full` DR, 4 workers, `render=True`)

- **Phần cứng đo:** CPU `Intel(R) Core(TM) Ultra 7 155H (22 cores)`, RAM `15.13 GB`, Linux, `MUJOCO_GL=egl`, ảnh `224×224` RGB (`compress=True`).

| Task | Lệnh benchmark | Tập đạt / Lượt thử | Tổng frame | Thời gian (s) | Tốc độ (demos/hour) | Ước lượng (demos/day) | Trạng thái (`>= 1000/day`) |
|---|---|---:|---:|---:|---:|---:|---|
| `approach` | `scripts/collect_demos.py --task approach --num-demos 30 --randomization full --workers 4 --benchmark-rate` | 30/35 (85.7%) | 1639 | 25.87 | 4174.8 | 100194 | **PASS** |
| `push_to` | `scripts/collect_demos.py --task push_to --num-demos 30 --randomization full --workers 4 --benchmark-rate` | 30/43 (69.8%) | 9210 | 124.96 | 864.3 | 20743 | **PASS** |
