# PROJECT_PLAN.md — Mini Embodied Desktop Assistant (ML-first, hardware-reproducible)

> Tài liệu này là lộ trình làm việc dành cho **agent**. Đọc toàn bộ mục 0–3 trước khi viết bất kỳ dòng code nào.

---

## 0. Tóm tắt dự án

**Mục tiêu:** Xây dựng một trợ lý AI để bàn có thân xác (robot mini 4 bánh + cổ pan/tilt + màn hình mặt + camera đầu + mic/loa + tay mini), trong đó **học máy là trọng tâm**, còn phần cứng là **reference build** để chứng minh kết quả có thể tái hiện ngoài đời.

**Kích thước mục tiêu (bản thu nhỏ):** ~11.5 × 6.7 × 9.4 cm. Kích thước là **tham số** trong `robot_spec.yaml`; reference build có thể lớn hơn ~1.3×.

**Phạm vi học máy (v1):**
- 2 kỹ năng học được: `approach(object)` và `push_to(object, zone)`.
- Các phần còn lại làm cổ điển: `look_at` (PID), cử chỉ (kịch bản nội suy), lớp phản xạ an toàn (cứng).
- Tầng ngôn ngữ (VLM) không huấn luyện, chỉ prompt + schema validation.

**Câu hỏi nghiên cứu cần trả lời bằng số liệu:**

| ID | Câu hỏi |
|----|---------|
| Q1 | Demo tự sinh trong sim (expert dùng trạng thái đặc quyền) có đủ để huấn luyện policy thị giác cho robot để bàn không? |
| Q2 | Loại domain randomization nào (ánh sáng, texture, nhiễu camera, ma sát, độ trễ) giảm khoảng cách sim-to-real nhiều nhất? |
| Q3 | Cần bao nhiêu dữ liệu thật để fine-tune? (thử 0 / 20 / 50 / 100 demo) |
| Q4 | Policy riêng từng kỹ năng (ACT/Diffusion) + VLM chọn kỹ năng, hay một policy điều kiện ngôn ngữ (SmolVLA)? *(Q4 là mục mở rộng, chỉ làm nếu còn thời gian.)* |

---

## 1. Quy tắc bắt buộc cho agent

1. **Gate theo DoD.** Mỗi giai đoạn có tiêu chí hoàn thành (DoD) đo được. Chưa đạt thì không sang giai đoạn kế tiếp (trừ các giai đoạn được đánh dấu chạy song song).
2. **Một nguồn sự thật:** mọi kích thước, khớp, cảm biến, giới hạn nằm trong `robot_spec.yaml`. Sim, CAD, firmware, và policy đều đọc từ file này. Không hard-code số liệu vật lý ở chỗ khác.
3. **Mọi truy cập phần cứng đi qua `RobotInterface`.** Bộ não và policy không được import MuJoCo hay serial/socket trực tiếp.
4. **Lớp phản xạ luôn có quyền ưu tiên** hơn mọi lệnh từ policy hoặc VLM, cả trong sim lẫn thật.
5. **Seed và tái lập:** mọi thí nghiệm lưu seed, commit hash, config. Kết quả không có config đi kèm thì coi như không tồn tại.
6. **Đo trước khi tối ưu.** Mọi so sánh dùng chung bộ metric và bộ tình huống kiểm thử đã đóng băng ở Giai đoạn 0.
7. **Kết quả âm là kết quả hợp lệ.** Nếu sim-to-real thất bại, ghi lại nguyên nhân thay vì che giấu.
8. **Có test tự động** cho từng module (pytest), và log có cấu trúc (JSON lines) cho mọi episode.
9. **Ghi nhật ký quyết định** vào `docs/decisions.md` (ngày, quyết định, lý do, phương án đã bỏ).
10. **Không đưa tay mini vào policy ở v1.** Tay chỉ dùng cho cử chỉ kịch bản.
11. Khi một giả định không chắc chắn (ví dụ API LeRobot đổi, giá linh kiện), **kiểm tra tài liệu/phiên bản hiện tại** thay vì đoán.

---

## 2. Cấu trúc repo

```
embodied-ai-playground/
├── robot_spec.yaml              # nguồn sự thật: kích thước, khớp, cảm biến, giới hạn
├── configs/
│   ├── randomization/           # YAML cho domain randomization (none/light/full)
│   ├── tasks/                   # định nghĩa task + metric + bộ tình huống kiểm thử
│   └── train/                   # config huấn luyện ACT / Diffusion
├── interface/
│   ├── robot_interface.py       # abstract RobotInterface
│   ├── sim_backend.py           # SimRobotBackend (MuJoCo)
│   └── real_backend.py          # RealRobotBackend (Wi-Fi -> MCU)
├── sim/
│   ├── mjcf/                    # sinh MJCF từ robot_spec.yaml
│   ├── scenes/                  # bàn làm việc, mép bàn, đồ vật
│   ├── models/                  # mô hình động cơ/servo, trễ, nhiễu cảm biến
│   └── envs/                    # Gymnasium envs
├── motion/
│   ├── reflex/                  # khóa mép bàn, giới hạn servo (Python + bản firmware)
│   ├── classic/                 # PID look_at, visual servoing, cử chỉ
│   ├── expert/                  # expert dùng trạng thái đặc quyền (sinh demo)
│   └── learned/                 # dataset LeRobot, train, eval
├── brain/
│   ├── audio/                   # Silero VAD, faster-whisper, TTS
│   ├── vlm/                     # prompt, schema JSON, retry
│   ├── dialog/                  # lịch sử, ngữ cảnh bàn, nhắc việc, Pomodoro
│   └── planner/                 # JSON action -> lệnh cấp cao qua RobotInterface
├── studio/                      # Three.js Web Studio (khuôn mặt ảo, camera, cảm biến)
├── firmware/                    # ESP32-S3: motor, servo, ToF, stream, hàng đợi chunk
├── cad/                         # STEP/STL, BOM
├── experiments/                 # kết quả, bảng ablation, báo cáo
├── tests/
└── docs/                        # PROJECT_PLAN.md, decisions.md, hướng dẫn
```

---

## 3. Đặc tả nền tảng (chốt ở Giai đoạn 0)

### 3.1 `robot_spec.yaml` (mẫu khởi đầu — agent tinh chỉnh ở GĐ0)

```yaml
robot:
  name: mini_desk_assistant
  scale: 1.0                      # 1.0 = bản thu nhỏ; 1.3 = reference build lớn hơn
  body:
    length_m: 0.115
    width_m: 0.067
    height_m: 0.094
    mass_kg: 0.35                 # ước lượng ban đầu; đã cập nhật lên 0.48 kg trong robot_spec.yaml theo ADR-005
    com_offset_m: [0.0, 0.0, -0.01]   # trọng tâm thấp (pin sát đáy)
  base:
    wheels: 4
    wheel_diameter_m: 0.028
    wheel_friction: 1.0
    motor: n20
    max_wheel_speed_rad_s: 20.0
    drive: differential_4wd       # trái/phải, mỗi bên 2 bánh cùng lệnh
  neck:
    joints:
      - {name: neck_pan,  range_deg: [-90, 90], max_speed_deg_s: 180}
      - {name: neck_tilt, range_deg: [-30, 45], max_speed_deg_s: 180}
  arm:
    joints:                       # chỉ dùng cho cử chỉ ở v1
      - {name: arm_shoulder, range_deg: [-20, 120], max_speed_deg_s: 200}
      - {name: arm_elbow,    range_deg: [0, 120],   max_speed_deg_s: 200}
  sensors:
    head_camera:
      resolution: [224, 224]      # thử thêm 96x96 trong ablation
      fov_deg: 78
      fps: 15
      mount: head                 # quay theo khớp cổ
    edge_tof:                     # 4 góc đáy, hướng xuống
      count: 4
      range_m: [0.01, 0.20]
      edge_threshold_m: 0.04
      noise_std_m: 0.003
      dropout_prob: 0.01
    imu: optional
  compute:
    mcu: esp32-s3
    inference: pc_gpu             # policy chạy trên PC, gửi action chunk
  control:
    policy_hz: 15
    chunk_len: 10                 # số bước mỗi action chunk
    mcu_loop_hz: 50
    comm_timeout_ms: 300          # mất kết nối quá ngưỡng -> dừng an toàn
  latency_ms: {min: 50, max: 150} # sẽ cập nhật bằng số đo thật ở GĐ5
```

### 3.2 `RobotInterface`

```python
class RobotInterface(ABC):
    def get_observation(self) -> Observation: ...
        # image (HxWx3 uint8), neck_angles, arm_angles, wheel_velocities,
        # edge_distances[4], imu (optional), timestamp
    def send_action_chunk(self, chunk: ActionChunk) -> None: ...
        # chunk: mảng [T, A], kèm hz; A = [wheel_left, wheel_right, neck_pan, neck_tilt]
        # (arm_* chỉ cho cử chỉ kịch bản)
    def emergency_stop(self) -> None: ...
    def reset(self, seed: int | None = None) -> Observation: ...
    def spec(self) -> RobotSpec: ...
```

**Không gian hành động policy (v1):** `[wheel_left, wheel_right, neck_pan, neck_tilt]`, chuẩn hóa về [-1, 1], ánh xạ theo giới hạn trong spec.
**Quan sát policy:** ảnh đầu + trạng thái bản thể (góc cổ, vận tốc bánh, 4 khoảng cách mép). Trạng thái đặc quyền (vị trí vật, mép bàn) **chỉ dành cho expert**, không đưa vào student.

### 3.3 Task và metric (đóng băng ở GĐ0)

| Kỹ năng | Định nghĩa thành công | Metric chính | Metric phụ |
|---------|----------------------|--------------|------------|
| `approach(object)` | Khoảng cách tâm robot–vật ≤ 8 cm và đầu hướng về vật (±20°) trong ≤ 20 s | Tỉ lệ thành công | Thời gian hoàn thành, độ dài quỹ đạo, số lần kích hoạt phản xạ mép |
| `push_to(object, zone)` | Vật nằm trọn trong vùng đích (bán kính 4 cm) trong ≤ 40 s, không rơi khỏi bàn | Tỉ lệ thành công | Thời gian, số lần chạm mép, vật bị rơi |
| `look_at(target)` *(baseline cổ điển)* | Mục tiêu nằm trong ±10% tâm khung hình | % thời gian giữ trong khung | Độ trễ bám, độ rung |

- **Mọi episode** cần ghi: seed, vị trí khởi đầu, vật, ánh sáng, kết quả, thời gian, số lần phản xạ, nguyên nhân thất bại (phân loại sẵn: `timeout`, `fell_off`, `lost_target`, `collision`, `other`).
- **Bộ tình huống kiểm thử (frozen test sets):**
  - `test_seen`: 200 tình huống trong phân phối huấn luyện.
  - `test_unseen`: 200 tình huống có vị trí/ánh sáng/texture/vật lạ ngoài phân phối.
  - `test_real`: 30 tình huống thật có thể tái lập (đánh dấu vị trí bằng băng dính).

### 3.4 Cấu hình randomization (mức bật/tắt)

```yaml
# configs/randomization/full.yaml
camera:
  noise_std: [0.0, 0.05]
  blur_kernel: [0, 5]
  color_jitter: {brightness: 0.3, contrast: 0.3, saturation: 0.3, hue: 0.05}
  exposure_shift: [-0.5, 0.5]
  distortion: [0.0, 0.1]
lighting:
  intensity: [0.4, 1.6]
  direction_jitter_deg: 40
  color_temp_k: [3500, 7500]
textures:
  table: random_pool       # tập texture mặt bàn
  objects: random_pool
physics:
  wheel_friction: [0.6, 1.4]
  object_friction: [0.3, 1.2]
  object_mass_scale: [0.5, 2.0]
  robot_mass_scale: [0.9, 1.1]
actuation:
  servo_backlash_deg: [0.0, 2.0]
  servo_speed_scale: [0.8, 1.0]
  wheel_motor_gain: [0.8, 1.1]
latency_ms: [50, 150]
sensors:
  tof_noise_std_m: [0.001, 0.008]
  tof_dropout_prob: [0.0, 0.03]
```

Cung cấp thêm `none.yaml` (tắt hết) và `light.yaml` để chạy ablation.

---

## 4. Lộ trình theo giai đoạn

Ký hiệu: `[x]` = đã hoàn tất & kiểm chứng; `[ ]` = việc cần làm / chưa hợp nhất; **DoD** = điều kiện để qua giai đoạn.

### Tổng quan trạng thái hiện tại & Cổng chuyển Sim-to-Real

| Giai đoạn | Trạng thái | Ghi chú thực tế (đối chiếu mã & báo cáo) |
|---|---|---|
| 0. Nền móng | **Đạt (PASS)** | Xác nhận tại [`experiments/phase0_report.md`](../experiments/phase0_report.md) (`0.1`–`0.7`). |
| 1. Mô phỏng MuJoCo | **Đạt (PASS)** | Xác nhận tại [`experiments/phase1_report.md`](../experiments/phase1_report.md) (`1.1`–`1.10`). |
| 2. Expert & Baseline | **Đạt một phần (PARTIAL)** | Đạt `2.1`, `2.2`, `2.4`, `2.5` trên `dev`; mục `2.3` nằm ở nhánh `feat/classic-vision-beaslines` (PR #20 đóng, chưa merge). Xem [`experiments/phase2_report.md`](../experiments/phase2_report.md). |
| 3. Huấn luyện sim | **Chưa bắt đầu** | Đã có `dataset_writer.py`, `collect_demos.py` và khung `motion/learned/policy_runner.py`; chưa sinh dataset 1k–10k và chưa train ACT. |
| 4. Bộ não trợ lý | **Khung tích hợp tối thiểu** | Đã có pipeline kiểm chứng được trên sim (`brain/{audio,vlm,dialog,planner}` + `PolicySkillRunner`); chưa tích hợp model thật (`Silero VAD`, `faster-whisper`, `Piper`/`edge-tts`, VLM GPU/API) và chưa chạy DoD 20 hội thoại. |
| 5. Reference build phần cứng | **Kế hoạch / Skeleton** | `interface/real_backend.py` mới là stub `NotImplementedError`; `firmware/` mới có `.gitkeep`. |
| 6. Thu hẹp khoảng cách sim-to-real | **Kế hoạch** | Chờ GĐ3 và GĐ5; chỉ fine-tune dữ liệu thật khi kết quả đo zero-shot trên `test_real` cho thấy cần thiết. |
| 7. Đóng gói tái hiện | **Kế hoạch** | Chờ hoàn tất GĐ3–6. |

**Cổng chuyển Sim-to-Real (Sim-to-Real Promotion Gate):** Một policy chỉ đủ điều kiện triển khai từ mô phỏng lên robot thật khi vượt qua kiểm tra đo được trong `evaluate_sim_to_real_gate(...)` ([`motion/learned/policy_runner.py`](../motion/learned/policy_runner.py); chi tiết tại [`docs/integration_architecture.md`](./integration_architecture.md)):
- **Bằng chứng tái hiện được:** có file log JSONL đầy đủ kèm `git_commit` hợp lệ (không phải `"nogit"`), `config_hash` SHA-256, và `scripts/generate_frozen_tests.py --verify` trả về `OK` (không chấp nhận chỉ dựa vào bảng ghi trong báo cáo markdown khi thiếu log tái hiện).
- **Độ phủ đánh giá tối thiểu:** `>= 100` tập trên mỗi bộ đóng băng `test_seen` và `test_unseen` (đủ `200` kịch bản đóng băng ở GĐ0 càng tốt).
- **Ngưỡng thành công khi bật nhiễu + độ trễ + phản xạ:** `approach` đạt `>= 80%` trên `test_unseen`, `push_to` đạt `>= 60%` trên `test_unseen`, với `noise_and_latency_enabled = True`, `reflex_enabled = True`, và `tested_max_latency_ms >= spec.latency_ms.max` (`150 ms`).
- **An toàn & tương thích phản xạ:** `0` lần robot rơi khỏi bàn (`robot_falls == 0`) và tỉ lệ xung đột/dao động với `SafetyReflex` nằm trong ngưỡng (`<= 5%`).

### Giai đoạn 0 — Nền móng (1 tuần)

- [x] **0.1** Khởi tạo repo theo cấu trúc mục 2; thiết lập môi trường (Python, MuJoCo, Gymnasium, LeRobot, PyTorch), `pyproject.toml` / lockfile, CI chạy pytest + lint.
- [x] **0.2** Hoàn thiện `robot_spec.yaml` (mục 3.1): khối lượng từng khối, trọng tâm, giới hạn khớp, danh sách cảm biến.
- [x] **0.3** Lập BOM sơ bộ **kèm kích thước thật** từng linh kiện (4 motor N20, pin LiPo, driver, ESP32-S3, camera, 4 ToF, màn hình 1.5"–2.0", loa, mic, servo cổ/tay). Làm bảng tính **ngân sách thể tích** (≤ ~75% thể tích trong thân ở bản thu nhỏ) và khối lượng. Nếu không đủ chỗ ở scale 1.0, ghi nhận và dùng scale 1.3 cho reference build.
- [x] **0.4** Viết `RobotInterface` (mục 3.2) và tài liệu `docs/robot_interface.md`; định nghĩa schema quan sát/hành động và định dạng dataset LeRobot dùng chung cho sim và thật.
- [x] **0.5** Chọn giao thức PC ↔ MCU: UDP/WebSocket cho quan sát/ảnh, TCP/WebSocket cho lệnh; định nghĩa gói action chunk và cơ chế timeout.
- [x] **0.6** Viết định nghĩa task, metric, bộ tình huống kiểm thử (mục 3.3) vào `configs/tasks/`; đóng băng seed của `test_seen` và `test_unseen`.
- [x] **0.7** Chọn camera (OV2640 qua ESP32-S3 hay Pi Camera) và ghi quyết định vào `docs/decisions.md`. Gợi ý: OV2640 ảnh yếu (~640×480, 15–25 fps qua MJPEG); nếu muốn ảnh tốt hơn thì cân nhắc phương án tính toán khác và chấp nhận thân lớn hơn.

**DoD:** có `robot_spec.yaml`, BOM + bảng thể tích, sơ đồ khối, `RobotInterface` được review, task/metric/test set được đóng băng, CI xanh. *(Đã xác nhận ĐẠT tại [`experiments/phase0_report.md`](../experiments/phase0_report.md).)*

---

### Giai đoạn 1 — Môi trường mô phỏng (2 tuần)

- [x] **1.1** Script sinh MJCF từ `robot_spec.yaml` (thân, 4 bánh có ma sát, cổ 2 DOF, tay mini 2 DOF, camera đầu gắn theo khớp cổ, 4 rangefinder hướng xuống).
- [x] **1.2** Scene bàn có mép thật, kích thước bàn tham số hóa; đồ vật (bút, cốc, khối nhỏ, giấy note) với khối lượng/ma sát tham số hóa.
- [x] **1.3** `SimRobotBackend` tuân thủ `RobotInterface`; hỗ trợ chunk thực thi theo `mcu_loop_hz` (mô phỏng MCU nội suy cục bộ).
- [x] **1.4** Mô hình động cơ/servo (giới hạn tốc độ, mô-men, backlash), mô hình độ trễ (hàng đợi trễ ngẫu nhiên), mô hình nhiễu cảm biến (ToF, camera). Mỗi cái bật/tắt được bằng config.
- [x] **1.5** Bộ nạp randomization từ YAML (mục 3.4), áp dụng khi `reset()`.
- [x] **1.6** Gymnasium env cho từng task (`ApproachEnv`, `PushToEnv`) có reward/metric/điều kiện kết thúc theo mục 3.3; hỗ trợ vector hóa nhiều môi trường song song.
- [x] **1.7** Lớp phản xạ (Python) tích hợp sẵn trong backend: khóa lệnh tiến khi ToF dưới ngưỡng, giới hạn tốc độ/góc servo, dừng khi timeout.
- [x] **1.8** Kết nối `studio/` hiển thị: ảnh camera đầu, khuôn mặt ảo, trạng thái cảm biến, trạng thái phản xạ.
- [x] **1.9** Kiểm thử vật lý: chống lật khi tăng/giảm tốc và khi tay chuyển động; tầm nhìn camera thấy được mép bàn và đồ vật gần; **xuất bảng mô-men khớp yêu cầu** để chọn servo thật.
- [x] **1.10** Đo throughput: số bước/giây không render và có render.

**DoD:**
- Robot chạy 5 phút trên bàn không rơi, không lật; phản xạ mép bàn hoạt động 100% trong 50 lần thử ngẫu nhiên.
- Mô phỏng không render ≥ 30 Hz mỗi môi trường (và có chạy song song nhiều môi trường); có render ≥ 30 Hz cho một môi trường.
- Reset ngẫu nhiên ổn định (1000 reset liên tiếp không lỗi).
- Có bảng mô-men khớp.
*(Đã xác nhận ĐẠT tại [`experiments/phase1_report.md`](../experiments/phase1_report.md).)*

---

### Giai đoạn 2 — Expert tự động và baseline cổ điển (2 tuần)

- [x] **2.1** Expert `approach` dùng trạng thái đặc quyền (điều khiển hướng + khoảng cách, tránh mép).
- [x] **2.2** Expert `push_to`: tính điểm tiếp cận phía sau vật theo hướng vùng đích, đẩy theo đường thẳng có hiệu chỉnh, tránh đẩy vật ra khỏi mép. Bắt đầu với vật nhẹ, đơn giản.
- [ ] **2.3** Baseline cổ điển dựa trên ảnh: detector (YOLO-World/OWL-ViT hoặc phân vùng màu ở sim) + visual servoing cho `approach`; PID pan/tilt cho `look_at`. Đây là **baseline công bằng** để so sánh với policy học được. *(Đã cài đặt ở nhánh `feat/classic-vision-beaslines`, PR #20 đóng chưa merge vào `dev`.)*
- [x] **2.4** Pipeline thu demo: chạy expert dưới randomization, ghi theo định dạng LeRobot (ảnh + trạng thái + hành động + metadata). Mỗi demo lưu cờ thành công; chỉ giữ demo thành công cho huấn luyện.
- [x] **2.5** Đánh giá expert và baseline trên `test_seen` và `test_unseen`; lưu bảng kết quả vào `experiments/`. *(Đã chạy đủ cho expert trên `dev`; baseline cổ điển chờ merge PR #20.)*

**DoD:** expert ≥ 95% thành công trên cả hai task; baseline cổ điển có số liệu đầy đủ; pipeline sinh được ≥ 1000 demo/ngày trên máy phát triển (ghi lại thông số máy).

---

### Giai đoạn 3 — Huấn luyện policy trong sim (3–4 tuần)

- [ ] **3.1** Sinh dataset: 1k, 3k, 10k demo cho mỗi kỹ năng (để vẽ đường cong dữ liệu–hiệu năng, trả lời Q1).
- [ ] **3.2** Huấn luyện **ACT** trước (LeRobot), ghi lại hyperparameter, thời gian, tài nguyên. Chỉ thử **Diffusion Policy** nếu ACT không đạt DoD.
- [ ] **3.3** **Ablation (trả lời Q2):** mỗi lần bật/tắt một nhóm randomization — camera, ánh sáng, texture, vật lý, actuation, độ trễ, nhiễu ToF — cùng cố định số demo và seed; ghi vào bảng.
- [ ] **3.4** Ablation thiết kế: độ phân giải ảnh (96 / 128 / 224), độ dài action chunk (5 / 10 / 20), có/không trạng thái bản thể trong quan sát, backbone ảnh.
- [ ] **3.5** Đánh giá trên `test_seen` và `test_unseen`, kể cả với nhiễu và trễ bật. Phân loại thất bại theo nhóm nguyên nhân.
- [ ] **3.6** Chạy policy **với lớp phản xạ bật** để đảm bảo hai lớp không xung đột (policy không "học cách chống" phản xạ gây dao động).
- [ ] **3.7** Báo cáo trung gian `experiments/phase3_report.md` (bảng, đường cong, ví dụ thất bại có video).

**DoD:** policy thị giác ≥ 80% thành công trên `test_unseen` ở sim với nhiễu và trễ bật cho `approach` (và ≥ 60% cho `push_to` nếu kỹ năng này khó hơn — ghi rõ lý do nếu hạ ngưỡng); có đầy đủ bảng ablation và đường cong dữ liệu.

---

### Giai đoạn 4 — Bộ não trợ lý (3 tuần, **song song** với Giai đoạn 2–3)

> **Trạng thái hiện tại:** Đã hoàn thiện khung tích hợp end-to-end tối thiểu có thể kiểm chứng trên sim (`brain/audio`, `brain/vlm`, `brain/dialog`, `brain/planner` + `motion/learned/policy_runner.py`, xem [`docs/integration_architecture.md`](./integration_architecture.md)). Phần tích hợp model thật (`Silero VAD`, `faster-whisper`, `Piper`/`edge-tts`, VLM GPU/API) và đánh giá DoD 20 hội thoại (< 2.5 s) vẫn ở trạng thái `[ ]`.

- [ ] **4.1** Pipeline âm thanh: Silero VAD → faster-whisper (tiếng Việt/Anh) → TTS (edge-tts hoặc Piper offline). Đo WER trên bộ mẫu riêng (≥ 30 câu mỗi ngôn ngữ).
- [ ] **4.2** VLM: chọn model chạy trên GPU PC hoặc qua API; prompt hệ thống ép JSON `{speech, emotion, skill, target}`; schema validation + retry khi lỗi; liệt kê kỹ năng và mục tiêu hợp lệ trong prompt.
- [ ] **4.3** Streaming: bắt đầu TTS ngay khi có câu đầu của LLM; hỗ trợ ngắt lời (barge-in).
- [ ] **4.4** Dialog manager: lịch sử hội thoại, ngữ cảnh bàn (danh sách vật thể phát hiện), nhắc việc, Pomodoro.
- [ ] **4.5** Planner: ánh xạ JSON → `look_at`, `approach`, `push_to`, `emote`, `gesture`; mọi lệnh đi qua `RobotInterface`; từ chối lệnh không hợp lệ.
- [ ] **4.6** Hệ thống cảm xúc: `emotion` → animation mắt trên màn hình mặt (ảo trong Studio).
- [ ] **4.7** Tích hợp end-to-end với robot ảo: hỏi "bạn đang thấy gì?" bằng ảnh camera sim; ra lệnh bằng lời để gọi kỹ năng.
- [ ] **4.8** Log độ trễ từng bước.

**Ngân sách độ trễ (mục tiêu đến lúc có âm thanh đầu tiên):**

| Bước | Mục tiêu |
|------|----------|
| VAD kết thúc câu | ~300 ms |
| STT | ~300–500 ms |
| VLM token đầu | ~600–900 ms |
| TTS âm đầu | ~300 ms |
| Mạng + overhead | ~100–200 ms |
| **Tổng** | **< 2.5 s** |

**DoD:** 20 hội thoại mẫu, ≥ 90% có độ trễ < 2.5 s; ≥ 95% JSON hợp lệ; lệnh bằng lời thực thi đúng kỹ năng ≥ 85% trong sim.

---

### Giai đoạn 5 — Reference build phần cứng (4 tuần)

**Điều kiện bắt đầu:** Giai đoạn 3 đạt DoD (có thể đặt mua linh kiện sớm, từ cuối Giai đoạn 1, vì thời gian giao hàng).

- [ ] **5.1** Mua linh kiện theo BOM; chọn scale (1.0 hoặc ~1.3) theo ngân sách thể tích. Chốt scale vào `robot_spec.yaml`.
- [ ] **5.2** CAD + in 3D; bắt buộc có: tụ nguồn lớn, mạch buck riêng cho servo, tách nguồn motor/logic, công tắc nguồn, đầu sạc.
- [ ] **5.3** Firmware ESP32-S3: điều khiển motor/servo, đọc 4 ToF (XSHUT hoặc I2C multiplexer), nhận action chunk vào hàng đợi và nội suy ở `mcu_loop_hz`, **phản xạ cứng bằng C/C++** (ưu tiên cao nhất), watchdog, dừng an toàn khi mất kết nối > 300 ms, stream ảnh và quan sát.
- [ ] **5.4** `RealRobotBackend` tuân thủ đúng `RobotInterface`; chạy lại các test giao diện của sim trên robot thật.
- [ ] **5.5** Calibration: offset servo, hệ số bánh xe, camera intrinsics, độ trễ thực.
- [ ] **5.6** **System identification:** đo độ trễ, tốc độ bánh thực, backlash, khối lượng, ma sát; cập nhật khoảng giá trị trong `robot_spec.yaml` và config randomization của sim.
- [ ] **5.7** Chạy lại bộ test phản xạ và `look_at`/cử chỉ cổ điển trên robot thật.
- [ ] **5.8** Chạy **zero-shot** policy từ sim trên `test_real` (30 thử mỗi kỹ năng); ghi video và phân loại thất bại.
- [ ] **5.9** Đo: thời gian pin, nhiệt, tỉ lệ rớt gói Wi-Fi.

**DoD:** robot thật ổn định; 0 lần rơi bàn trong 100 lần thử phản xạ; không brownout trong 30 phút hoạt động; pin ≥ 45 phút; có số liệu zero-shot và baseline cổ điển trên `test_real`.

---

### Giai đoạn 6 — Thu hẹp khoảng cách sim-to-real (3 tuần)

- [ ] **6.1** Cập nhật sim theo số đo thật (5.6), randomize lại, huấn luyện lại; đánh giá lại zero-shot (so sánh trước/sau — đo tác dụng của system identification).
- [ ] **6.2** Thu demo thật bằng teleop (gamepad hoặc giao diện điều khiển), ghi theo định dạng LeRobot, tổng 100 demo mỗi kỹ năng ưu tiên (chia thành tập 20 / 50 / 100).
- [ ] **6.3** Fine-tune từ checkpoint sim với 20 / 50 / 100 demo thật; đối chứng: huấn luyện chỉ bằng dữ liệu thật (không pre-train sim) với cùng số demo — trả lời **Q3** và kiểm tra **pre-train sim có thực sự giúp**.
- [ ] **6.4** Đánh giá trên `test_real` (≥ 30 thử mỗi cấu hình); so sánh với baseline cổ điển.
- [ ] **6.5** Phân tích khoảng cách: nguyên nhân thất bại nào còn lại (ảnh, động lực học, tiếp xúc, độ trễ)? Ghi vào `experiments/sim2real_analysis.md`.
- [ ] **6.6** *(Mở rộng, tùy thời gian)* Q4: thử SmolVLA điều kiện ngôn ngữ cho nhiều kỹ năng và so sánh với "VLM chọn kỹ năng + policy riêng".

**DoD:** ít nhất một kỹ năng đạt ≥ 60–70% thành công trên 30 thử nghiệm thật; có đường cong dữ liệu thật–thành công; có báo cáo rõ phần nào sim giúp được, phần nào không. Nếu không đạt, vẫn hoàn thành giai đoạn bằng báo cáo phân tích nguyên nhân và giữ baseline cổ điển làm kết quả chính thức.

---

### Giai đoạn 7 — Đóng gói tái hiện (2 tuần)

- [ ] **7.1** Dọn repo: README, hướng dẫn cài đặt một lệnh, script chạy lại thí nghiệm chính.
- [ ] **7.2** BOM chốt (kèm nguồn mua và giá đã kiểm tra tại thời điểm viết), CAD/STL, hướng dẫn lắp có ảnh, sơ đồ đấu dây, hướng dẫn nạp firmware và calibration.
- [ ] **7.3** Hướng dẫn thu dữ liệu, huấn luyện, đánh giá; checkpoint đã huấn luyện; dataset mẫu.
- [ ] **7.4** Báo cáo kết quả cuối (`experiments/final_report.md`): trả lời Q1–Q3 (và Q4 nếu làm), bảng ablation, đường cong, tỉ lệ thành công sim vs thật, video demo.
- [ ] **7.5** Kiểm tra tái hiện: một người/agent khác chạy lại từ đầu theo tài liệu trên máy sạch; ghi các điểm vướng và sửa.
- [ ] **7.6** *(Tùy chọn)* OTA firmware, reconnect Wi-Fi tự động, giao diện trợ lý thật (Pomodoro, trạng thái nghe/nghĩ).

**DoD:** người khác tái hiện được pipeline sim (huấn luyện + đánh giá) theo tài liệu; tài liệu phần cứng đủ để lắp lại; báo cáo cuối hoàn chỉnh.

---

## 5. Lịch tổng quan

| Giai đoạn | Thời lượng | Ghi chú |
|-----------|-----------|---------|
| 0 Nền móng | 1 tuần | |
| 1 Sim | 2 tuần | Đặt mua linh kiện cuối giai đoạn này |
| 2 Expert + baseline | 2 tuần | |
| 3 Huấn luyện sim | 3–4 tuần | |
| 4 Bộ não trợ lý | 3 tuần | Song song với 2–3 |
| 5 Reference build | 4 tuần | Có thể bắt đầu lắp khi GĐ3 gần xong |
| 6 Sim-to-real | 3 tuần | |
| 7 Đóng gói | 2 tuần | |
| **Tổng** | **~18–22 tuần** bán thời gian | Giai đoạn 3 và 6 là chỗ dễ trễ nhất |

---

## 6. Rủi ro và cách giảm thiểu

| Rủi ro | Mức | Giảm thiểu |
|--------|-----|-----------|
| Policy thị giác không chuyển sang thật | Cao | Teacher-student, randomization mạnh, ảnh độ phân giải thấp, system identification, fine-tune thật; coi kết quả âm là phát hiện hợp lệ |
| Mô phỏng tiếp xúc (`push_to`) lệch thực tế | Cao | Bắt đầu bằng `approach`; chọn vật nhẹ, đo ma sát thật; randomize ma sát/khối lượng rộng |
| Không đủ chỗ trong thân 6.7 cm | Cao | Ngân sách thể tích ở GĐ0; reference build scale ~1.3; giảm còn 2 motor + bánh đa hướng nếu cần |
| Brownout do servo/motor | Cao | Tách nguồn, tụ lớn, buck riêng; test tải ở GĐ5 |
| Jitter/độ trễ Wi-Fi | Trung bình | Action chunk thực thi cục bộ ở MCU; phản xạ ở firmware; đưa độ trễ đo thật vào sim |
| Camera chất lượng thấp | Trung bình | Chọn camera ở GĐ0; randomize nhiễu/mờ/màu; huấn luyện ở độ phân giải thấp |
| Phần cứng ngốn thời gian, lệch trọng tâm ML | Trung bình | Giới hạn phần cứng ở GĐ5–6; không tối ưu cơ khí; bỏ tay mini khỏi policy |
| Hai lớp (policy và phản xạ) xung đột | Trung bình | Huấn luyện/đánh giá có phản xạ bật (3.6); log số lần kích hoạt |
| VLM chậm hoặc JSON lỗi | Trung bình | Streaming, schema validation, retry, model nhỏ hơn cho phản hồi nhanh |
| Số liệu khó so sánh | Trung bình | Đóng băng metric và test set ở GĐ0; mọi thí nghiệm lưu config + seed |
| API LeRobot/thư viện thay đổi | Thấp–TB | Pin phiên bản; đọc tài liệu hiện hành trước khi viết code tích hợp |

---

## 7. Định dạng báo cáo cho mỗi giai đoạn

Khi kết thúc mỗi giai đoạn, agent tạo `experiments/phaseN_report.md` gồm:

1. **Việc đã làm** (đối chiếu checklist).
2. **Kết quả đo** (bảng số liệu so với DoD).
3. **Vấn đề gặp phải** và cách xử lý.
4. **Quyết định đã đưa ra** (liên kết tới `docs/decisions.md`).
5. **Rủi ro mới / thay đổi kế hoạch** (nếu có).
6. **Xác nhận DoD:** đạt / không đạt, và lý do.

Chỉ sau khi báo cáo xác nhận DoD đạt thì mới bắt đầu giai đoạn kế tiếp (ngoại trừ các giai đoạn chạy song song).

---

## 8. Việc đầu tiên agent nên làm ngay

1. Thực hiện 0.1 (khởi tạo repo + môi trường) và 0.2 (hoàn thiện `robot_spec.yaml`).
2. Viết `RobotInterface` và skeleton `SimRobotBackend` trả về dữ liệu giả (stub) để Studio, brain và test có thể phát triển song song.
3. Lập bảng thể tích/khối lượng (0.3) và báo cáo ngay nếu thân 11.5 × 6.7 × 9.4 cm không đủ chỗ, để chốt scale sớm.
4. Mở `docs/decisions.md` và ghi các quyết định đầu tiên: camera, MCU, giao thức, scale reference build.