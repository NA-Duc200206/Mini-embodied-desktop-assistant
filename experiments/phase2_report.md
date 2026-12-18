# Báo cáo kết thúc Giai đoạn 2 — Expert tự động và baseline cổ điển

> Báo cáo cổng DoD theo [`docs/PROJECT_PLAN.md`](../docs/PROJECT_PLAN.md).

## 1. Việc đã làm

- [x] **2.1 Expert `approach` dùng trạng thái đặc quyền:** `ApproachExpert` điều khiển hướng và khoảng cách tới mục tiêu, có lùi tránh mép bàn và điều khiển cổ.
- [x] **2.2 Expert `push_to` dùng trạng thái đặc quyền:** `PushToExpert` dùng máy trạng thái 4 pha (`move_to_staging` → `align_behind` → `push` → `recover`), có hiệu chỉnh đường đẩy và tránh mép.
- [x] **2.3 Baseline cổ điển dựa trên ảnh:** Thêm `ColorBlobDetector`, `VisualServoingApproach` cho `approach`, và `LookAtPIDController` cho `look_at` trong `motion/classic/`. Bộ dò màu dùng hue và độ sáng/bão hòa để phân vùng vật mô phỏng mà không cần OpenCV. Khi mất mục tiêu, bộ điều khiển quét cổ; chúng xoay thân chậm để tìm vật nằm ngoài góc camera, và dừng xoay khi đã nhận diện được mục tiêu.
- [x] **2.4 Pipeline thu demo định dạng LeRobot:** `LeRobotEpisodeWriter` và `DatasetReader` lưu dữ liệu tương thích feature contract, loại bỏ trạng thái privileged khỏi dataset, và chỉ giữ episode thành công cho huấn luyện. CLI `scripts/collect_demos.py` ghi log mọi lượt thử.
- [x] **2.5 Đánh giá trên test set đóng băng:** `scripts/evaluate_phase2.py` chạy expert và baseline trên 100 episode mỗi split cho từng agent, tạo JSONL có seed, cấu hình, kết quả và metric phụ.

## 2. Kết quả đo

Đánh giá chạy với preset `none`, ảnh 224×224, trên `test_seen` và `test_unseen`. Kết quả đầy đủ nằm trong [`phase2_eval_summary.md`](phase2_eval_summary.md); log episode của hai baseline ở [`experiments/eval_logs/`](eval_logs/).

| Agent | Task | `test_seen` | `test_unseen` | Mean completion (s), seen / unseen |
|---|---|---:|---:|---:|
| `approach_expert` | `approach` | 100/100 (100%) | 100/100 (100%) | 2.32 / 2.69 |
| `push_to_expert` | `push_to` | 97/100 (97%) | 99/100 (99%) | 6.62 / 7.26 |
| `visual_servoing_approach` | `approach` | 68/100 (68%) | 23/100 (23%) | 5.39 / 8.10 |
| `look_at_pid` | `look_at` | 61/100 (61%) | 15/100 (15%) | 15.00 / 15.00 |

Với `look_at_pid`, episode được tính thành công khi mục tiêu nằm trong vùng ±10% quanh tâm ảnh ít nhất 80% thời lượng. Metric chính là phần trăm thời gian giữ được mục tiêu ở tâm: 62.3% trên `test_seen`, 17.3% trên `test_unseen`. Độ trễ bám trung bình là 565 ms / 1,751 ms; jitter góc trung bình là 1.21° / 1.82°.

| Hạng mục DoD | Yêu cầu | Kết quả đo | Trạng thái |
|---|---|---|---|
| Expert `approach` và `push_to` | ≥95% thành công trên hai split | `approach`: 100% / 100%; `push_to`: 97% / 99%; 0 lần robot rơi | **Đạt** |
| Baseline cổ điển | Số liệu trên `test_seen` và `test_unseen` | Đủ 100 episode mỗi split cho cả `visual_servoing_approach` và `look_at_pid` | **Đạt** |
| Thu demo | ≥1.000 demo/ngày | `approach`: 100.194/ngày; `push_to`: 20.743/ngày dưới `full` DR | **Đạt** |

Tốc độ thu demo được đo trên Intel Core Ultra 7 155H (22 cores), RAM 15.13 GB, Linux, `MUJOCO_GL=egl`, render 224×224 RGB. Tốc độ cụ thể và lệnh benchmark được ghi ở [`phase2_eval_summary.md`](phase2_eval_summary.md).

Các baseline cổ điển yếu hơn rõ rệt trên `test_unseen`, nhất là bộ dò màu với vật và ánh sáng ngoài phân phối đã thấy. Đây là kết quả đối chứng hữu ích cho policy học máy, không phải điều kiện đạt sim-to-real. Không có lần robot nào rơi khỏi bàn trong 400 episode của hai baseline cổ điển.

## 3. Vấn đề gặp phải và cách xử lý

1. **Va chạm hình học giữa vật mẫu và ngưỡng đóng băng GĐ0 (`ADR-007`):** Kích thước mug cũ khiến `approach` không thể đạt khoảng cách thành công. Đã thu nhỏ mug và sticky note trong `sim/scenes/desk.py`, đồng bộ mesh Studio trong `studio/web/app.js`, giữ nguyên metric task.
2. **Tương tác giữa thanh đẩy và sticky note:** Cấu hình hình học cũ gây rơi vật hoặc timeout. Đã sửa kích thước sticky note và thêm hysteresis cho hướng đẩy, giữ độ dày để thanh đẩy có thể tiếp xúc ổn định.
3. **Bút mô phỏng lăn khỏi vùng đẩy:** Đã bật ma sát lăn trong MuJoCo (`condim="6"`) cho `pen`.
4. **Tìm vật ngoài góc nhìn ban đầu:** Quét cổ liên tục khiến camera không kịp bắt vật; đổi sang các vị trí pan có thời gian dừng. Khi mục tiêu nằm ngoài pan range, baseline xoay thân chậm để tìm. Các episode timeout vẫn được giữ nguyên trong thống kê.

## 4. Quyết định đã đưa ra

- Giữ nguyên task metric và frozen scenarios từ GĐ0; baseline không sửa tình huống kiểm thử.
- Dùng color segmentation thuần NumPy làm baseline cổ điển cho MuJoCo để không thêm dependency ảnh nặng. Kết quả `test_unseen` thấp được giữ làm số liệu đối chứng.
- `look_at_pid` đo phần trăm thời gian mục tiêu nằm trong vùng ±10% tâm ảnh; bảng cũng dùng ngưỡng 80% thời lượng để phân loại episode thành công.
- Dataset huấn luyện chỉ chứa episode thành công và không chứa trạng thái privileged.

## 5. Rủi ro mới / tính tái lập

- Bốn log JSONL của baseline được lưu trong `experiments/eval_logs/`; summary có trong [`phase2_eval_summary.md`](phase2_eval_summary.md).
- Baseline được chạy trong working tree dựa trên commit `22c2f14`. Trường `git_commit` trong log là commit nền; fingerprint `53ab49adbd50ebae822cf8f507ddfe9d8bc46610d0c89df2a58148477afa1394` trong summary xác định năm file mã nguồn đánh giá đã dùng.
- Reflex count trong log đếm mọi cờ từ `SafetyReflex`, bao gồm giới hạn tốc độ/góc cổ, không chỉ sự kiện chạm mép.
- Visual servo và PID còn giảm hiệu năng mạnh trên `test_unseen`; policy học máy ở GĐ3 cần được so sánh với các baseline này trên cùng tập và cùng lớp phản xạ.
- Expert `push_to` còn timeout với vật mảnh như bút; success rate thu demo dưới `full` DR là 69.8%, vì vậy cần dự trù thêm lượt thử khi sinh dataset.

## 6. Xác nhận DoD

- **Trạng thái:** **ĐẠT (PASS)** cho GĐ2. Expert đạt ngưỡng success, hai baseline cổ điển đã có số liệu đủ 100 episode trên mỗi frozen split, và throughput thu demo vượt 1.000 demo/ngày.
- **Đủ điều kiện bắt đầu:** Giai đoạn 3 — sinh dataset và huấn luyện policy trong mô phỏng. Giai đoạn 3 hiện chưa được đánh dấu là đã bắt đầu hoặc hoàn thành.
