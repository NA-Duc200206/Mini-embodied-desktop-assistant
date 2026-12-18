# Báo cáo kết thúc Giai đoạn 2 — Expert tự động và Baseline cổ điển (`experiments/phase2_report.md`)

> Báo cáo cổng DoD theo Mục 7 của [`docs/PROJECT_PLAN.md`](../docs/PROJECT_PLAN.md).

## 1. Việc đã làm (đối chiếu checklist GĐ2)

- [x] **2.1 Expert `approach` dùng trạng thái đặc quyền:** Triển khai `ApproachExpert` (`motion/expert/approach_expert.py`) điều khiển hướng và khoảng cách tới mục tiêu bằng trạng thái đặc quyền, tích hợp lùi/né mép bàn tương thích `SafetyReflex` và khóa góc cổ `target_neck_tilt_deg = 18°` (`PushToExpert` dùng `25°`).
- [x] **2.2 Expert `push_to` dùng trạng thái đặc quyền:** Triển khai `PushToExpert` (`motion/expert/push_to_expert.py`) theo máy trạng thái 4 pha (`move_to_staging` → `align_behind` → `push` → `recover`) đi vòng tránh đẩy ngược, tự xoay hướng gạt khi vật gần mép bàn, kết hợp thanh đẩy thấp `front_pusher_geom` trong `sim/mjcf/builder.py` và ma sát lăn `condim="6"` (`0.015`) cho `pen` trong `sim/scenes/desk.py`.
- [ ] **2.3 Baseline cổ điển dựa trên ảnh:** Đã cài đặt ở nhánh PR #20 (`feat/classic-vision-beaslines`: `ColorBlobDetector`, `LookAtPIDController`, `VisualServoingApproach`), nhưng PR #20 hiện ở trạng thái `CLOSED` / chưa merge vào `dev` (`be408a0`), nên chưa hợp nhất trên nhánh chính để đánh giá chính thức.
- [x] **2.4 Pipeline thu demo định dạng LeRobot:** Triển khai `LeRobotEpisodeWriter` & `DatasetReader` (`motion/learned/dataset_writer.py`) thuần NumPy/JSONL theo contract `build_lerobot_features(spec)` (không phụ thuộc `torch`/`lerobot` trên laptop, chặn hoàn toàn dữ liệu `privileged`, chỉ lưu tập `success=True`) và CLI đa tiến trình `scripts/collect_demos.py` ghi log toàn bộ lượt thử qua `EpisodeLogger`.
- [x] **2.5 Đánh giá chuẩn hóa trên `test_seen` & `test_unseen`:** Triển khai `scripts/evaluate_phase2.py` nạp tập kịch bản đóng băng GĐ0 (`test_seen.json`, `test_unseen.json`), gắn `git_commit` + `config_hash` SHA-256, hỗ trợ lazy-load `motion.classic`, và chạy đủ 200/200 tập cho cả hai expert (chờ merge PR #20 để chạy bổ sung cho baseline cổ điển).

## 2. Kết quả đo (so với DoD GĐ2)

Số liệu đo trực tiếp trên commit `be408a0` (`scripts/evaluate_phase2.py --splits test_seen test_unseen --randomization none` và `scripts/collect_demos.py --num-demos 30 --randomization full --workers 4 --benchmark-rate`, chi tiết tại [`experiments/phase2_eval_summary.md`](./phase2_eval_summary.md)):

> **Lưu ý về tính tái hiện:** Bảng dưới ghi nhận kết quả chạy trên commit `be408a0` (`dev`). Các file log thô `experiments/eval_logs/*.jsonl` không được track trong Git, nên để kiểm chứng độc lập cần chạy lại `uv run --no-sync python scripts/evaluate_phase2.py --splits test_seen test_unseen --randomization none`.

| Hạng mục DoD | Yêu cầu | Kết quả đo thực tế | Trạng thái |
|---|---|---|---|
| Expert `approach` trên `test_seen` / `test_unseen` | `≥ 95%` thành công | `100/100` (`100.0%`, `2.32 s`) / `100/100` (`100.0%`, `2.69 s`), `0` lỗi | **Đạt** |
| Expert `push_to` trên `test_seen` / `test_unseen` | `≥ 95%` thành công | `97/100` (`97.0%`, `6.62 s`) / `99/100` (`99.0%`, `7.26 s`), `0` lần robot rơi | **Đạt** |
| Baseline cổ điển (`visual_servoing_approach`, `look_at_pid`) | Có số liệu đầy đủ trên `test_seen` & `test_unseen` | `N/A` trên `be408a0` do PR #20 (`feat/classic-vision-beaslines`) đang `CLOSED`, chưa merge vào `dev` | **Chưa hoàn tất trên `dev`** |
| Tốc độ pipeline thu demo (`full` DR, `render=True`) | `≥ 1.000 demo/ngày` | `approach`: `4.174,8 demos/hour` (`100.194 demos/day`); `push_to`: `864,3 demos/hour` (`20.743 demos/day`) | **Đạt** |

Thông số máy đo tốc độ sinh demo: CPU `Intel(R) Core(TM) Ultra 7 155H (22 cores)`, RAM `15.13 GB`, Linux, `MUJOCO_GL=egl`, ảnh `224×224` RGB (`compress=True`).

Phân bố lỗi trên 400 tập đánh giá (`test_seen` + `test_unseen`):
- `approach_expert`: `0` lỗi (`0 timeout`, `0 fell_off`, `0 lost_target`, `0 collision`, `0 other`).
- `push_to_expert`: `3 timeout` (`test_seen_115` `pen_black`, `test_seen_142` `pen_black`, `test_unseen_101` `can_silver`) và `1 fell_off` do vật rơi khỏi bàn (`test_seen_199` `pen_black`, `object_dropped=1.0`); `0` lần robot rơi khỏi bàn.

## 3. Vấn đề gặp phải và cách xử lý

1. **Va chạm hình học giữa kích thước vật mẫu và ngưỡng thành công đóng băng GĐ0 (`ADR-007`):** Bán kính `mug` cũ (`0.028 m`) cộng nửa chiều dài thân robot (`0.0575 m`) cho khoảng cách tiếp xúc `0.0855 m > 0.0800 m`, làm `approach` bất khả thi về hình học trên `mug_red`/`bottle_green`/`can_silver`. Đã thu nhỏ `mug` xuống bán kính `0.018 m` và đồng bộ mesh trong `studio/web/app.js` theo **ADR-007** (`docs/decisions.md`).
2. **Tương tác chéo giữa `front_pusher_geom` (PR #19) và `sticky_note` (PR #18) làm fail CI trên `dev`:** Thanh đẩy `front_pusher_geom` (`x_front = 0.0526 m`, hở sàn `1.5 mm`) chạm góc chéo 45° của `sticky_note` cỡ `0.025 m` tại `0.0880 m > 0.0800 m` khiến `ApproachExpert` đẩy vật rơi bàn ở `seed=0, 7` (`18/20`), đồng thời làm `seed=18` của `PushToExpert` bị timeout. Đã sửa trong PR #21 (`fix/sticky-note-pusher-geometry`) bằng cách chỉnh `sticky_note` về `(0.019, 0.019, 0.003)` (khoảng cách góc chéo tối đa `0.0795 m < 0.0800 m`, giữ độ dày `6 mm`) và bổ sung hysteresis góc `20°` cho `_wall_sign` trong `_effective_push_dir_and_offset`.
3. **Bút `pen_black` lăn trôi ở `condim="3"` mặc định của MuJoCo:** Khi đẩy, hình trụ `capsule` lăn dài khỏi bàn. Đã bật `condim="6"` với ma sát lăn `0.015` trên `pen` trong `sim/scenes/desk.py`.
4. **PR #20 (`feat/classic-vision-beaslines`) bị đóng trước khi merge:** Do PR #20 đóng ở trạng thái `CLOSED` nên `motion/classic/` chưa có trên `origin/dev`. Đã thiết kế `scripts/evaluate_phase2.py` nạp lười `motion.classic` (qua `available_agents()` và `_import_classic_baselines()`) để bộ đánh giá chạy ổn định trên `dev` hiện tại và tự kích hoạt baseline cổ điển ngay khi PR #20 được merge lại.

## 4. Quyết định đã đưa ra

- **ADR-007 (`docs/decisions.md`):** Giữ nguyên toàn bộ metric đóng băng ở GĐ0 (`max_distance_m: 0.08 m`, `goal_radius_m: 0.04 m`) và kích thước thân robot (`ADR-005`), chỉ hiệu chỉnh kích thước vật mẫu (`mug`, `sticky_note`) trong `sim/scenes/desk.py` và đồng bộ `studio/web/app.js`.
- **Tách nhẹ định dạng thu demo trên laptop:** `LeRobotEpisodeWriter` lưu thuần NumPy `.npz` + JSONL theo đúng feature contract `build_lerobot_features(spec)` để không kéo `torch`/`lerobot` vào môi trường laptop, đồng thời thực thi kiểm tra loại bỏ hoàn toàn key `privileged`.
- **Báo cáo trung thực theo Quy tắc 7:** Không lấy số liệu từ nhánh ngoài chưa merge; ghi nhận rõ trạng thái `N/A` của baseline cổ điển trên `be408a0` trong bảng tổng hợp.

## 5. Rủi ro mới / thay đổi kế hoạch

- **Khoảng trống số liệu baseline cổ điển trước GĐ3:** Để có đối chứng công bằng với policy ACT ở GĐ3 (DoD GĐ2 yêu cầu số liệu đầy đủ baseline cổ điển), cần mở lại/merge PR #20 vào `dev` rồi chạy lại `uv run --no-sync python scripts/evaluate_phase2.py --splits test_seen test_unseen --randomization none` để điền số liệu `visual_servoing_approach` và `look_at_pid` vào [`experiments/phase2_eval_summary.md`](./phase2_eval_summary.md).
- **Hành vi `pen_black` và tỉ lệ thành công dưới `full` DR ở `push_to`:** `3/4` ca thất bại của `push_to_expert` trên `test_seen`/`test_unseen` là `pen_black` (dạng thanh mảnh dễ trượt xoay quanh mũi đẩy phẳng), và tỉ lệ thu thành công dưới `full` DR đạt `69.8%` (`30/43`) — nghĩa là sinh `1.000` / `3.000` / `10.000` demo `push_to` ở GĐ3 sẽ cần ngân sách ~`1.43×` lượt thử (vẫn hoàn toàn khả thi ở tốc độ `~20.743 demos/day`).
- **Thông báo `EGL_NOT_INITIALIZED` khi thoát worker MuJoCo:** Khi đóng `ProcessPoolExecutor` với `MUJOCO_GL=egl`, destructor `Renderer.__del__`/`GLContext.__del__` của MuJoCo in warning vô hại ra stderr sau khi quá trình thu dữ liệu đã xong (`exit code 0`, dữ liệu đã flush an toàn trước khi thoát).

## 6. Xác nhận DoD

- **Trạng thái:** **ĐẠT MỘT PHẦN (PARTIAL)** trên `be408a0`:
  - **Expert `≥ 95%`:** **ĐẠT** (`approach_expert`: `100.0%` trên `test_seen` và `100.0%` trên `test_unseen`; `push_to_expert`: `97.0%` trên `test_seen` và `99.0%` trên `test_unseen`; `0` lần robot rơi bàn).
  - **Pipeline thu demo `≥ 1.000 demo/ngày`:** **ĐẠT** (`100.194 demos/day` cho `approach` và `20.743 demos/day` cho `push_to` dưới `full` DR, `render=True`, `4` worker).
  - **Số liệu đầy đủ baseline cổ điển:** **CHỜ MERGE PR #20** (`feat/classic-vision-beaslines`) vào `dev` rồi chạy bổ sung `scripts/evaluate_phase2.py`.
