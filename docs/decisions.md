# Nhật ký Quyết định Kiến trúc (`docs/decisions.md`)

Ghi lại mọi quyết định thiết kế quan trọng của dự án theo Quy tắc 9 (`Ngày`, `Quyết định`, `Lý do`, `Phương án đã bỏ`).

---

## ADR-001: Môi trường Python 3.12 (`uv`) và tách tính toán Máy cá nhân ↔ Server GPU

- **Ngày:** 2026-11-28
- **Quyết định:** Cố định Python `3.12` (`.python-version`, `requires-python = ">=3.11,<3.13"`) quản lý bằng `uv` và khóa toàn bộ phụ thuộc trong `uv.lock`. Tách dependency thành lõi nhẹ + `[dev]` cài trên máy cá nhân (`mujoco==3.17.0`, `gymnasium==1.4.0`, `pydantic==2.14.4`, `numpy==2.2.6`, `pytest`, `ruff`) và nhóm `[train]` (`torch==2.15.0`, `lerobot==0.7.0`) cài trên server GPU từ xa chạy headless (`MUJOCO_GL=egl`).
- **Lý do:** Python hệ thống là `3.14.10` chưa có đủ wheel cho `torch`/`lerobot`, trong khi `uv` có sẵn `3.12.15`. Người dùng có kế hoạch train trên server GPU thay vì laptop, nên tách nhóm `[train]` giúp máy cá nhân cài nhanh, gọn nhẹ, đồng thời vẫn khóa cứng phiên bản huấn luyện trên server trong cùng `uv.lock` để đảm bảo tái lập (Quy tắc 5 & 11).
- **Phương án đã bỏ:**
  - Cài toàn bộ `torch` + CUDA + `lerobot` trực tiếp lên laptop (nặng, không cần thiết khi train trên server).
  - Dùng `pip`/`conda` không lockfile (khó tái lập giữa máy cá nhân và server).

---

## ADR-002: Lựa chọn Camera đầu (Mục 0.7)

- **Ngày:** 2026-11-28
- **Quyết định:** Chọn **OV2640 (2 MP, góc nhìn ~78°, xuất MJPEG 15–25 fps)** kết nối trực tiếp vào **ESP32-S3** cho bản v1; huấn luyện policy ở độ phân giải đầu vào thấp (`224×224`, thử ablation `128×128` và `96×96`) kết hợp domain randomization mạnh về nhiễu/mờ/phơi sáng (`configs/randomization/full.yaml`).
- **Lý do:** Giữ thể tích đầu gọn (`27 × 27 × 14 mm`, `6 g`), chi phí thấp (~$4), ăn dòng thấp (~140 mA), không cần thêm SBC phụ hay thời gian boot Linux. Vì policy v1 chỉ cần nhận diện vật bàn cỡ vài cm ở khoảng cách gần (< 50 cm), chất lượng ảnh OV2640 ở độ phân giải resize `96–224 px` là đủ để kiểm chứng câu hỏi Q1–Q3.
- **Phương án đã bỏ:**
  - **Raspberry Pi Zero 2W + Pi Camera:** Ảnh sắc nét hơn và độ trễ mã hóa tốt hơn, nhưng tăng kích thước thân, tăng tiêu thụ điện (rủi ro giảm pin < 45 phút), kéo dài thời gian khởi động và lệch trọng tâm sang phần cứng/Linux nhúng. *(Giữ làm phương án dự phòng nếu đo thực tế ở GĐ5 thấy ảnh OV2640 quá nhiễu không phục hồi được bằng DR/fine-tune.)*
  - **OV5640:** Nóng hơn và tốn dòng/băng thông hơn OV2640 trên ESP32-S3 ở khung hình nhỏ; chỉ cân nhắc nâng cấp pin-compatible nếu cần autofocus.

---

## ADR-003: Phân chia tính toán 3 tầng (ESP32-S3 ↔ PC cục bộ ↔ Server GPU)

- **Ngày:** 2026-11-28
- **Quyết định:**
  1. **ESP32-S3 (onboard):** Vòng điều khiển `50` Hz, nội suy action chunk cục bộ, phản xạ cứng mép bàn C++ từ 4× VL53L0X (ưu tiên cao nhất), watchdog dừng an toàn `300` ms, stream ảnh MJPEG & telemetry.
  2. **PC cục bộ (RTX 4050 6 GB):** Inference policy ACT `15` Hz (< 1 GB VRAM), Bộ não trợ lý (VAD + `faster-whisper` nhẹ + VLM API/nhẹ + TTS), Three.js Web Studio, và teleop thu demo thật ở GĐ6.
  3. **Server GPU từ xa:** Sinh 1k–10k demo headless MuJoCo (`MUJOCO_GL=egl`), huấn luyện ACT/ablation (GĐ3) và fine-tune dữ liệu thật (GĐ6).
- **Lý do:** Tránh phụ thuộc jitter Wi-Fi cho vòng an toàn (phản xạ nằm ở MCU), tận dụng GPU server mạnh cho training nặng, đồng thời giữ thời gian suy luận tại chỗ thấp trên laptop khi điều khiển robot thật.
- **Phương án đã bỏ:**
  - Chạy policy trực tiếp trên ESP32-S3 (không đủ RAM/tính toán cho ACT Transformer + vision backbone).
  - Chạy toàn bộ training trên laptop RTX 4050 6 GB (hạn chế tốc độ thử nghiệm ablation 1k–10k demo).

---

## ADR-004: Giao thức truyền thông PC ↔ MCU (Mục 0.5)

- **Ngày:** 2026-11-28
- **Quyết định:** Dùng **khung nhị phân little-endian có CRC32** (`interface/protocol.py`, `docs/protocol.md`) truyền qua **WebSocket nhị phân (TCP)** cho kênh lệnh `ActionChunk` (182 byte @ `T=10`), `EmergencyStop` và `Telemetry` (51 byte @ 50 Hz), tách riêng luồng ảnh **MJPEG**; kèm `CommWatchdog` ngưỡng `300` ms.
- **Lý do:** Đảm bảo gói `EmergencyStop` và `ActionChunk` không bị rớt âm thầm; kích thước nhị phân nhỏ gọn khớp 1-1 với struct C++ đóng gói trên ESP32-S3; tách luồng MJPEG tránh nghẽn đầu hàng (*head-of-line blocking*) lên gói lệnh.
- **Phương án đã bỏ:**
  - JSON text cho mọi gói 50 Hz (tốn CPU phân tích trên MCU và băng thông gấp 4–5 lần).
  - Gửi lệnh `EmergencyStop` qua UDP thuần (nguy cơ rớt gói dừng khẩn cấp).

---

## ADR-005: Chốt Scale thiết kế & Khối lượng từ Ngân sách Thể tích/BOM (Mục 0.3)

- **Ngày:** 2026-11-28
- **Quyết định:** Giữ `scale: 1.0` (`115 × 67 × 94 mm`) làm thông số chuẩn trong `robot_spec.yaml` cho GĐ1–4, cập nhật `body.mass_kg` (tổng khối lượng lắp hoàn chỉnh) từ ước lượng `0.35 kg` lên **`0.48 kg`** theo tổng khối lượng thực tế BOM + vỏ PLA (`476.2 g`). Ghi nhận dự phòng `scale: 1.3` (`149.5 × 87.1 × 122.2 mm`, tỉ lệ lấp đầy `21.9%`, khối lượng `619.5 g`) cho bước CAD chi tiết ở GĐ5 nếu bố trí 1D theo chiều ngang `62 mm` (2× N20 đối trục = `48 mm` + dây) quá chật khi đi dây nguồn 4 nhánh tách biệt (motor 6V, servo 5V, logic/audio 5V, 3.3V).
- **Lý do:** Kết quả tính toán `cad/budget.py` cho thấy ở `scale: 1.0`, thể tích linh kiện kèm 25% hệ số dây dẫn là `183.1 cm³` trên `364.2 cm³` khoang khả dụng (**`50.3%` ≤ ngưỡng `75%`**). Tuy đạt ngân sách thể tích 3D, khe chiều ngang cho 4 motor N20 + 4 mạch buck + 3 tụ 1000 µF khá sát nên cần kiểm chứng trực tiếp bằng lắp ráp CAD ở đầu GĐ5 (mọi thông số vẫn đọc động từ `scale` trong `robot_spec.yaml`).
- **Phương án đã bỏ:**
  - Ép bỏ bớt còn 2 motor + bánh đa hướng ngay ở GĐ0 (chưa cần thiết vì thể tích 3D đạt 48.3%, chỉ cân nhắc nếu CAD 1D ở GĐ5 không vừa cả ở scale 1.3).

---

## ADR-006: Hợp đồng `RobotInterface` và Schema Dataset LeRobot dùng chung (Mục 0.4)

- **Ngày:** 2026-11-28
- **Quyết định:** Khóa hợp đồng `RobotInterface` 4 chiều hành động chuẩn hóa `[-1, 1]` (`[wheel_left, wheel_right, neck_pan, neck_tilt]`), 8 chiều proprioception (`neck[2]`, `wheels[2]`, `edge_tof[4]`) + ảnh đầu `(H, W, 3)` `uint8`, loại bỏ hoàn toàn khớp tay mini khỏi policy v1 (Quy tắc 10), và khóa quy ước vật lý ToF hướng xuống: `edge_distances_m[i] > edge_threshold_m (0.04 m)` nghĩa là phát hiện mép bàn/hẫng. Thực thi Quy tắc 3 bằng kiểm thử AST tự động trong CI.
- **Lý do:** Đảm bảo 100% dataset sinh ở GĐ2 (sim) và GĐ6 (teleop thật) có cùng tensor shape/feature name với LeRobot, và policy không bao giờ phụ thuộc ngầm vào trạng thái đặc quyền hay API MuJoCo/socket.
- **Phương án đã bỏ:**
  - Đưa khớp tay vào không gian hành động policy (làm tăng chiều tìm kiếm và không cần cho `approach`/`push_to` ở v1).

---

## ADR-007: Điều chỉnh tỷ lệ kích thước vật thể trên bàn (`mug`, `sticky_note`) cho tương thích hình học `approach`/`push_to`

- **Ngày:** 2026-12-17
- **Quyết định:** Giữ nguyên các ngưỡng đóng băng trong `configs/tasks/tasks.yaml` (`max_distance_m: 0.08 m`, `goal_radius_m: 0.04 m`) và kích thước thân robot `scale: 1.0` (`length_m: 0.115 m`, nửa chiều dài `0.0575 m`), đồng thời thu nhỏ kích thước vật mẫu trên bàn trong `sim/scenes/desk.py` và đồng bộ mesh trong `studio/web/app.js`:
  - `mug` (`mug_red`, `bottle_green`, `can_silver`): bán kính `0.028 m → 0.018 m` (đường kính `3.6 cm`, giữ nguyên chiều cao `7.0 cm`).
  - `sticky_note` (`sticky_note_yellow`, `eraser_white`): nửa kích thước `(0.038, 0.038, 0.003) → (0.019, 0.019, 0.003)` (`3.8 × 3.8 × 0.6 cm`).
- **Lý do:** Với bán kính `mug` cũ `0.028 m`, khoảng cách tiếp xúc va chạm cứng tối thiểu từ tâm thân robot (`half_x = 0.0575 m`) tới tâm vật là `0.0575 + 0.028 = 0.0855 m > 0.0800 m`, khiến nhiệm vụ `approach` bất khả thi về mặt hình học (`0/64` trên `mug_red`/`bottle_green`/`can_silver`). Tương tự, `sticky_note` cũ rộng `7.6 × 7.6 cm` gây kẹt mũi hoặc vượt quá bán kính vùng đích `0.04 m` của `push_to`, còn cỡ `5.0 × 5.0 × 0.4 cm` khi kết hợp thanh đẩy `front_pusher_geom` (`x_front = 0.0526 m`, `clearance = 1.5 mm`) cho khoảng cách tiếp xúc ở góc chéo 45° là `0.0526 + 0.025 × √2 = 0.0880 m > 0.0800 m` làm đẩy trượt vật khỏi bàn khi tiếp cận chéo và giảm diện tích tiếp xúc đẩy. Với `(0.019, 0.019, 0.003)`, khoảng cách tiếp xúc tối thiểu đạt `0.0755 m` (`mug`) và tối đa ở góc chéo 45° chỉ `0.0526 + 0.019 × √2 = 0.0795 m < 0.0800 m` (`sticky_note`) trong khi giữ nguyên bề dày `6 mm` để thanh đẩy gạt ổn định trong `push_to` mà không làm thay đổi ngưỡng đóng băng từ Giai đoạn 0.
- **Phương án đã bỏ:**
  - Nới lỏng `max_distance_m` hoặc `goal_radius_m` trong `configs/tasks/tasks.yaml` (vi phạm Quy tắc 6 về đóng băng metric GĐ0).
  - Rút ngắn chiều dài thân robot trong `robot_spec.yaml` (phá vỡ ngân sách thể tích CAD/BOM đã chốt ở ADR-005).
