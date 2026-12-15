# Báo cáo kết thúc Giai đoạn 1 — Môi trường mô phỏng (`experiments/phase1_report.md`)

> Báo cáo cổng DoD theo Mục 7 của [`docs/PROJECT_PLAN.md`](../docs/PROJECT_PLAN.md).

## 1. Việc đã làm (đối chiếu checklist GĐ1)

- [x] **1.1 Sinh MJCF từ `robot_spec.yaml`:** Triển khai `sim/mjcf/builder.py` sinh tự động toàn bộ thân, 4 bánh có ma sát, cổ 2 DOF, đầu gắn camera `head_camera`, 4 `<rangefinder>` đáy hướng xuống (`zaxis="0 0 -1"`), và tay mini 2 DOF từ `RobotSpec` (hỗ trợ `scale`, tổng khối lượng các link cộng lại đúng `spec.body.mass_kg`, dùng `integrator="implicitfast"` và `armature="1e-4"`).
- [x] **1.2 Scene bàn làm việc & đồ vật tham số hóa:** Triển khai `sim/scenes/desk.py` với `DeskConfig` (bàn nâng cao `height_m = 0.72 m` có mép rơi thật), `TableObjectSpec` (`block`, `mug`, `pen`, `sticky_note`), `GoalZoneSpec`, và `parse_tof_readings()` chuẩn hóa `-1.0`/non-finite của MuJoCo sang `range_m[1]` và bão hòa bề mặt gần về `range_m[0]`.
- [x] **1.3 `SimRobotBackend` chạy MuJoCo thật:** Nâng cấp `interface/sim_backend.py` nội suy `ActionChunk` ở `50 Hz` (`spec.control.mcu_loop_hz`), giữ tương thích 100% `RobotInterface` và bổ sung `get_privileged_state()`, `set_arm_gesture_deg()`, cùng chế độ `render_camera=False` cho tốc độ cao.
- [x] **1.4 Mô hình động cơ, trễ & nhiễu cảm biến:** Triển khai `sim/models/actuation.py` (gain bánh, backlash deadband, giới hạn tốc độ servo), `sim/models/latency.py` (`LatencyQueue` FIFO), và `sim/models/sensors.py` (`SensorNoiseModel` pure NumPy cho ToF & camera RGB); mỗi mô hình đều có cờ `enabled` bật/tắt độc lập.
- [x] **1.5 Bộ nạp domain randomization từ YAML:** Triển khai `sim/models/randomization.py` khớp schema `configs/randomization/{none,light,full}.yaml`, nạp qua `load_randomization_config()` và lấy mẫu tái lập qua `DomainRandomizer.sample(rng)` khi `reset()`.
- [x] **1.6 Gymnasium envs & vector hóa:** Triển khai `sim/envs/base_env.py`, `sim/envs/approach_env.py`, `sim/envs/push_to_env.py` với `ApproachEnv`, `PushToEnv` và `make_vec_env()` (`SyncVectorEnv` / `AsyncVectorEnv`); đọc ngưỡng/timeout từ `configs/tasks/tasks.yaml`, nạp được `test_seen.json`/`test_unseen.json`, tách biệt `info["privileged"]`.
- [x] **1.7 Lớp phản xạ an toàn Python:** Triển khai `motion/reflex/safety_reflex.py` (`SafetyReflex`, `ReflexFlags`) với thứ tự ưu tiên cứng `ESTOP` → `COMM_TIMEOUT` (`300 ms`) → `SENSOR_FAULT` → `FRONT_EDGE`/`REAR_EDGE` (chặn cả tiến/lùi lẫn xoay tại chỗ quanh mép bàn) → kẹp góc/slew-rate cổ và giới hạn tốc độ bánh.
- [x] **1.8 Three.js Web Studio:** Triển khai `studio/server.py` (HTTP static + WebSocket 15 Hz, mã hóa PNG thuần `zlib`) và `studio/web/{index.html,styles.css,app.js}` hiển thị robot 3D tỷ lệ thực theo `robot_spec`, camera đầu, khuôn mặt ảo animation theo `emotion`, 4 thanh đo ToF, và điều khiển bàn phím/nút `teleop`, `E-STOP`, `Reset`.
- [x] **1.9 Kiểm thử vật lý & bảng mô-men khớp:** Hoàn thành `scripts/verify_simulation.py` kiểm tra chống lật, tầm nhìn camera đầu (thấy vật gần và mép bàn khi cúi cổ), và xuất [`experiments/joint_torques.md`](./joint_torques.md).
- [x] **1.10 Đo throughput & kiểm thử ổn định:** Đo đầy đủ tốc độ không render (1 env & 4 env song song) và có render, chạy `300.3 s` mô phỏng bền, `50` lần thử tiếp cận mép bàn ngẫu nhiên, và `1.000` reset ngẫu nhiên liên tiếp.

## 2. Kết quả đo (so với DoD GĐ1)

Đo trực tiếp bằng `uv run --no-sync python scripts/verify_simulation.py --full`:

| Hạng mục DoD | Yêu cầu | Kết quả đo thực tế | Trạng thái |
|--------------|---------|--------------------|------------|
| Bền 5 phút trên bàn | `300 s` không rơi, không lật | `300.3 s` mô phỏng (`8.097 s` thực), `falls = 0`, `tips = 0`, `nan_count = 0`, `10.226` lần kích hoạt phản xạ | **Đạt** |
| Phản xạ mép bàn | `100%` trong 50 lần thử ngẫu nhiên | `50 / 50` lần thử yaw ngẫu nhiên an toàn trên bàn (`100%`) | **Đạt** |
| Chống lật & tầm nhìn camera | `\|roll\|, \|pitch\| < 20°`; thấy vật gần & mép bàn | `max_tilt_deg = 5.184°`; thấy vật gần (`1.496` px đỏ ở `0°`, `17.573` px ở góc cúi, `19.403` px mặt bàn gỗ) | **Đạt** |
| Throughput không render | `≥ 30 Hz/env` & chạy song song nhiều env | `506.21 Hz` (1 env); `SyncVectorEnv` 4 env: `112.01 Hz/env` (`448.04 Hz` tổng); `AsyncVectorEnv` 4 env: `205.29 Hz/env` (`821.15 Hz` tổng) | **Đạt** |
| Throughput có render (`224×224`) | `≥ 30 Hz` cho 1 env (EGL offscreen) | `214.72 Hz` (1 env) | **Đạt** |
| Stress test reset ngẫu nhiên | `1.000` reset liên tiếp không lỗi/`NaN` | `1.000 / 1.000` reset (`full.yaml`), `errors = 0`, `nan_count = 0` (`7.053 s`, `141.79 reset/s`) | **Đạt** |
| Bảng mô-men khớp | Xuất bảng khuyến nghị chọn servo | [`experiments/joint_torques.md`](./joint_torques.md): mọi khớp đạt dự phòng `>= 3.6×` (`neck_tilt` đỉnh `0.0503 N·m` vs MG90S `0.18 N·m`) | **Đạt** |

## 3. Vấn đề gặp phải và cách xử lý

1. **Dao động số nổ bánh xe ở bước tích phân Euler mặc định:** Quán tính bánh N20 rất nhỏ (`7.056e-7 kg·m²`) kết hợp actuator `<velocity kv="0.05">` tại `dt = 0.002 s` vượt ngưỡng ổn định Euler tường minh (`kv·dt/I = 141.7 >> 2`), gây bật tung robot ngay khi đứng yên. Đã chuyển sang `integrator="implicitfast"` và bổ sung `armature="1e-4"` (quán tính hộp số phản xạ) trong `sim/mjcf/builder.py` và `sim/scenes/desk.py`.
2. **Render offscreen headless trên Linux Wayland và GitHub Actions CPU:** Trên môi trường Linux có `WAYLAND_DISPLAY` nhưng thiếu `XDG_RUNTIME_DIR` hoặc không có `DISPLAY`, GLFW mặc định cố kết nối Wayland và sập; đồng thời runner CI `ubuntu-latest` không có GPU EGL. Đã cấu hình tự động `MUJOCO_GL=egl` trong `interface/sim_backend.py` + `tests/conftest.py`, và cài `libosmesa6-dev` + `MUJOCO_GL=osmesa` trong `.github/workflows/ci.yml`.
3. **Rơi góc bàn ở giây `170.94` trong bản chạy bền 5 phút đầu tiên:** Khi `wheel_y` (`0.0395 m`) nhô rộng hơn chu vi 4 cảm biến ToF (`half_y = 0.0285 m`), ở góc lệch xiên bánh sau tụt mép trước khi ToF báo, làm nghiêng thân khiến ToF đối diện đọc `0.0097 m` (`< range_m[0] = 0.010 m`) và kích hoạt nhầm `SENSOR_FAULT` khóa cứng bánh trên mép. Đã thu hẹp vệt bánh vào trong chu vi 4 ToF (`wheel_x = 0.30·L`, `wheel_y = 0.38·W`, `chassis_width = 0.60·W`), đồng thời cho `parse_tof_readings()` bão hòa số đọc cận bề mặt (`0 < d < range_m[0]`) về `range_m[0]` (giống cảm biến VL53L0X thật).
4. **Đỉnh mô-men servo cổ vượt hệ số an toàn 2× ở bản đo đầu:** Với `kp = 2.0`, sai số từng bước `3.6°` tạo xung lực `0.1258 N·m` (`2× = 0.2516 N·m > 0.18 N·m` MG90S). Giảm `kp` của `act_neck_pan`/`act_neck_tilt` xuống `0.8` đưa đỉnh đo xuống `0.0475` / `0.0503 N·m` (dự phòng `3.8×` / `3.6×`).

## 4. Quyết định đã đưa ra

- Tiếp tục tuân thủ **ADR-001** (headless EGL trên máy/server GPU, tách gọn không phụ thuộc Pillow/OpenCV cho Web Studio), **ADR-005** (duy trì `scale: 1.0`, `mass_kg: 0.48` trong mọi mô hình MJCF), và **ADR-006** (4-dim action, 8-dim proprioception, tách riêng `get_privileged_state()` / `info["privileged"]`) tại [`docs/decisions.md`](../docs/decisions.md).
- Thu hẹp vệt bánh vào trong chu vi 4 cảm biến ToF đáy (`wheel_y < half_y`) để đảm bảo nguyên tắc vật lý: cảm biến mép luôn chạm biên trước bánh xe ở mọi góc tiếp cận (`0°–360°`).

## 5. Rủi ro mới / thay đổi kế hoạch

- **Rủi ro cơ khí khi bố trí GĐ5 (`wheel_y = 0.38·W` ở `scale: 1.0`):** Để nhét bánh xe vào trong chu vi ToF trên thân rộng `67 mm`, bề rộng khoang thân chịu lực giảm còn `~40 mm` nếu dùng motor đối trục dài. Cần kiểm chứng trực tiếp không gian lắp motor N20 + pin ở CAD GĐ5 (vẫn có sẵn đường lui `scale: 1.3` theo ADR-005 hoặc đẩy vị trí ToF ra sát mép vỏ hơn).
- **Khác biệt tốc độ render trên máy không GPU:** Throughput `214.72 Hz` đạt được qua `MUJOCO_GL=egl`; trên máy/CI chỉ dùng `osmesa` CPU tốc độ render sẽ thấp hơn, nên việc sinh dataset lớn ở GĐ2–3 vẫn cần giữ `MUJOCO_GL=egl` trên server GPU.

## 6. Xác nhận DoD

- **Trạng thái:** **ĐẠT (PASS)** — toàn bộ 10 hạng mục `1.1–1.10` và 100% tiêu chí DoD GĐ1 đều đạt vượt ngưỡng đo thực tế (`300.3 s` chạy bền 0 rơi/0 lật, `50/50` phản xạ mép bàn, `1.000/1.000` reset 0 lỗi/`NaN`, `506.21 Hz` không render, `821.15 Hz` trên 4 `AsyncVectorEnv`, `214.72 Hz` có render, bảng mô-men khớp đầy đủ).
- **Đủ điều kiện mở khóa:** Giai đoạn 2 (Expert tự động dùng trạng thái đặc quyền & baseline cổ điển) và tiếp tục Giai đoạn 4 song song (Bộ não trợ lý).
