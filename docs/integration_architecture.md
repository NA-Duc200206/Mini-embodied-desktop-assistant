# Kiến trúc tích hợp đầu-cuối & Cổng Sim-to-Real (`docs/integration_architecture.md`)

Tài liệu này mô tả luồng tích hợp thống nhất từ giọng nói người dùng tới hành động robot qua `RobotInterface` và tiêu chí đo được để chuyển policy từ mô phỏng sang robot thật.

## 1. Luồng xử lý đầu-cuối (End-to-End Integration Flow)

```mermaid
flowchart LR
    U["Người dùng nói\n(AudioSegment)"] --> AUD["brain/audio\nAudioPipeline (VAD -> STT)"]
    AUD --> DLG["brain/dialog\nDialogManager (Lịch sử + Ngữ cảnh bàn)"]
    CAM["RobotInterface.get_observation()\n(image + proprioception)"] --> VLM
    DLG --> VLM["brain/vlm\nStructuredVLMInterpreter\nJSON + Schema Retry + Safe Fallback"]
    VLM --> PLN["brain/planner\nSkillPlanner (Kiểm tra mục tiêu/kỹ năng/an toàn)"]
    PLN -->|"stop"| ESTOP["RobotInterface.emergency_stop()"]
    PLN -->|"approach / push_to / look_at"| RUN["motion/learned\nPolicySkillRunner (ActionChunk 15 Hz)"]
    RUN --> IFACE["RobotInterface\n(SimRobotBackend | RealRobotBackend)"]
    ESTOP --> IFACE
    IFACE --> REFLEX["SafetyReflex (Python sim / C++ MCU)\nƯu tiên cao nhất: ToF mép bàn, timeout 300ms, E-stop"]
    PLN -->|"Kết quả thực tế + cảm xúc"| TTS["brain/audio\nTTSEngine (Phản hồi giọng nói + barge-in)"]
    PLN -.->|"emotion"| FACE["Studio / Màn hình mặt ảo"]
```

## 2. Hợp đồng các module tích hợp

### 2.1 `brain/audio` (`brain/audio/pipeline.py`)
- **Hợp đồng:** `VADEngine`, `STTEngine`, `TTSEngine` và `AudioPipeline`.
- **Khung tối thiểu hiện có:** `EnergyVAD`, `StubSTTEngine` (dùng `transcript_hint` để kiểm thử xác định trong sim/CI không cần trọng số ASR), `SyntheticTTSEngine` (hỗ trợ `cancel()` cho barge-in).
- **Cắm model thật ở GĐ4:** Thay `VADEngine` bằng `Silero VAD`, `STTEngine` bằng `faster-whisper`, và `TTSEngine` bằng `Piper` / `edge-tts` mà không thay đổi `AssistantOrchestrator`.

### 2.2 `brain/vlm` (`brain/vlm/schema.py`)
- **Schema bắt buộc:** `AssistantActionResponse` (`{speech, emotion, skill, target, zone}`), cấm trường lạ (`extra="forbid"`), kiểm tra ràng buộc mục tiêu:
  - `approach` / `look_at`: bắt buộc có `target`.
  - `push_to`: bắt buộc có cả `target` và `zone`.
- **Retry & Fallback an toàn:** `StructuredVLMInterpreter` gọi `VLMClient.generate_json(...)`, thử lại tối đa `max_retries` lần kèm thông báo lỗi schema; nếu thất bại hết, trả về phương án an toàn `skill="none"`, `emotion="alert"` và không gửi lệnh chuyển động tới robot.
- **Client kiểm thử cục bộ:** `RuleBasedVLMClient` hỗ trợ tiếng Việt & tiếng Anh cho kiểm thử end-to-end trong mô phỏng.

### 2.3 `brain/dialog` (`brain/dialog/manager.py`)
- `DialogManager` quản lý lịch sử hội thoại giới hạn (`max_turns`), ngữ cảnh bàn (`DeskContext`: `visible_objects`, `goal_zones`, `last_robot_status`), danh sách nhắc việc (`reminders`), và trạng thái Pomodoro (`pomodoro_minutes`).

### 2.4 `brain/planner` (`brain/planner/planner.py`, `brain/planner/orchestrator.py`)
- **`SkillPlanner.validate(...)`:** Từ chối ngay mọi lệnh `approach`/`look_at` có `target` không nằm trong `DeskContext.visible_objects`, mọi lệnh `push_to` thiếu `target`/`zone` hợp lệ, hoặc kỹ năng chưa có policy đăng ký — không gửi bất kỳ `ActionChunk` nào xuống robot.
- **`SkillPlanner.execute(...)`:**
  - `skill == "stop"` gọi ngay `RobotInterface.emergency_stop()`.
  - `skill in ("approach", "push_to", "look_at")` chạy qua `PolicySkillRunner`.
- **`AssistantOrchestrator`:** Nối trọn luồng `handle_audio` / `handle_text`, ghi log độ trễ từng bước (`vad_ms`, `stt_ms`, `vlm_ms`, `plan_and_exec_ms`, `tts_ms`, `total_ms`), và tạo câu trả lời TTS phản ánh đúng kết quả thực thi thực tế (thành công, bị từ chối, timeout, hay bị phản xạ an toàn chặn).

### 2.5 `motion/learned/policy_runner.py`
- **`SkillPolicy` & `CallablePolicyAdapter`:** Hợp đồng chung cho mọi policy điều khiển 4 chiều chuẩn hóa `[-1, 1]` chỉ dùng `Observation` (không dùng dữ liệu đặc quyền, không import `mujoco`/`serial`/`socket`).
- **`PolicySkillRunner`:** Vòng lặp chạy policy qua `RobotInterface` (`get_observation` → `predict_chunk` → `send_action_chunk`), đếm sự kiện chạm ngưỡng ToF và hỗ trợ dừng khẩn cấp khi cần.

## 3. Cổng chuyển Sim-to-Real đo được (`evaluate_sim_to_real_gate`)

Không giả định policy đạt chuẩn chỉ từ số liệu tóm tắt trong báo cáo markdown. Hàm `evaluate_sim_to_real_gate(evidence, spec, thresholds)` kiểm tra tự động toàn bộ tiêu chí sau trước khi đưa policy lên `RealRobotBackend`:

| Tiêu chí | Ngưỡng bắt buộc | Mục đích |
|---|---|---|
| Tái lập mã nguồn & cấu hình | `git_commit` hợp lệ (không `"nogit"`), `config_hash` không rỗng | Truy vết chính xác checkpoint và config |
| Tính toàn vẹn bộ test | `frozen_checksums_verified == True` | Bảo đảm bộ `test_seen`/`test_unseen` không bị sửa |
| Bằng chứng chạy thực tế | `has_reproducible_logs == True` | Phân biệt kết quả tái hiện từ JSONL với ghi chép báo cáo |
| Số lượng tập kiểm thử | `seen_episodes >= 100` và `unseen_episodes >= 100` | Đủ cỡ mẫu thống kê trên cả hai tập |
| Tỉ lệ thành công `test_unseen` | `>= 0.80` (`approach`), `>= 0.60` (`push_to`) | Đáp ứng DoD GĐ3 ngoài phân phối huấn luyện |
| Điều kiện mô phỏng thực tế | `noise_and_latency_enabled == True`, `reflex_enabled == True`, `tested_max_latency_ms >= spec.latency_ms.max` | Tránh lạc quan giả tạo khi tắt nhiễu/trễ/phản xạ |
| An toàn & không xung đột | `robot_falls == 0`, `reflex_conflict_rate <= 0.05` | Không rơi bàn và policy không chống lại `SafetyReflex` |
