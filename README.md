# Mini Embodied Desktop Assistant (`embodied-ai-playground`)

Trợ lý AI để bàn có thân xác (robot mini 4 bánh + cổ pan/tilt + màn hình mặt + camera đầu + mic/loa + tay mini) theo hướng **ML-first, hardware-reproducible**: học và kiểm chứng kỹ năng robot trong mô phỏng trước, phát triển song song tầng âm thanh/hội thoại qua `RobotInterface`, sau đó mới triển khai lên phần cứng thật dưới lớp phản xạ an toàn.

Xem lộ trình đầy đủ tại [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md) và kiến trúc tích hợp đầu-cuối tại [`docs/integration_architecture.md`](docs/integration_architecture.md).

## Trạng thái hiện tại của dự án

| Thành phần / Giai đoạn | Trạng thái | Ghi chú |
|---|---|---|
| **GĐ0 — Nền móng** (`robot_spec.yaml`, `RobotInterface`, giao thức MCU, BOM, frozen tests) | **Đạt (PASS)** | [`experiments/phase0_report.md`](experiments/phase0_report.md) |
| **GĐ1 — Mô phỏng MuJoCo** (MJCF, bàn có mép thật, DR, `ApproachEnv`, `PushToEnv`, `SafetyReflex`, Web Studio) | **Đạt (PASS)** | [`experiments/phase1_report.md`](experiments/phase1_report.md) |
| **GĐ2 — Expert & Baseline** (`ApproachExpert`, `PushToExpert`, `LeRobotEpisodeWriter`, eval harness) | **Đạt một phần (PARTIAL)** | Đạt expert & pipeline thu demo ([`experiments/phase2_report.md`](experiments/phase2_report.md)); mục `2.3` (baseline cổ điển) nằm ở nhánh `feat/classic-vision-beaslines` (PR #20 đóng chưa merge vào `dev`). |
| **GĐ3 — Huấn luyện Policy** (`PolicySkillRunner`, cổng chuyển Sim-to-Real) | **Khung thực thi / Chưa train** | Đã có runner & gate đo được (`motion/learned/policy_runner.py`); chưa sinh 1k–10k demo và chưa train ACT. |
| **GĐ4 — Bộ não trợ lý** (`brain/{audio,vlm,dialog,planner}`) | **Khung tích hợp tối thiểu** | Đã chạy được luồng `giọng nói -> STT -> VLM JSON -> Planner -> RobotInterface -> TTS` trong mô phỏng; chưa gắn model thật (`Silero VAD`, `faster-whisper`, `Piper`/`edge-tts`, VLM GPU/API) và chưa chạy DoD 20 hội thoại. |
| **GĐ5–7 — Phần cứng, Sim-to-Real, Đóng gói** | **Skeleton / Kế hoạch** | `interface/real_backend.py` là stub `NotImplementedError`; `firmware/` mới có `.gitkeep`. |

## Cài đặt môi trường

Dự án cố định **Python 3.12** qua [`uv`](https://docs.astral.sh/uv/) để đồng nhất giữa máy cá nhân và server huấn luyện.

### 1. Máy cá nhân (phát triển, mô phỏng, inference & kiểm thử)

```bash
uv sync --extra dev
uv run ruff check .
uv run python scripts/generate_frozen_tests.py --verify
uv run pytest -v
```

### 2. Server GPU từ xa (sinh dataset headless & huấn luyện LeRobot/ACT)

```bash
uv sync --extra train
export MUJOCO_GL=egl
```

## Lệnh kiểm chứng và mô phỏng thường dùng

```bash
# Kiểm tra ổn định vật lý, phản xạ mép bàn, throughput & bảng mô-men khớp
uv run --no-sync python scripts/verify_simulation.py --full

# Thu thập demo từ expert ở định dạng tương thích LeRobot
uv run --no-sync python scripts/collect_demos.py --task approach --num-demos 20 --randomization full --workers 4

# Đánh giá trên bộ kịch bản đóng băng (tạo log JSONL có thể tái hiện)
uv run --no-sync python scripts/evaluate_phase2.py --splits test_seen test_unseen --randomization none

# Khởi chạy Three.js Web Studio (camera đầu, mặt ảo, ToF, teleop)
uv run --no-sync python -m studio.server
```

## Cấu trúc chính

- `robot_spec.yaml` — Nguồn sự thật vật lý duy nhất cho sim, CAD, firmware và policy.
- `interface/` — `RobotInterface`, schema quan sát/hành động (`Observation`, `ActionChunk`), codec giao thức PC↔MCU, `SimRobotBackend` (MuJoCo), `RealRobotBackend` (stub GĐ5), logger JSONL.
- `sim/` — Bộ sinh MJCF (`mjcf/`), scene bàn và đồ vật (`scenes/`), mô hình động cơ/trễ/nhiễu/DR (`models/`), Gymnasium `ApproachEnv`/`PushToEnv` (`envs/`).
- `motion/` — `SafetyReflex` (`reflex/`), `ApproachExpert`/`PushToExpert` (`expert/`), `LeRobotEpisodeWriter`/`PolicySkillRunner`/cổng Sim-to-Real (`learned/`), và vị trí baseline cổ điển (`classic/`).
- `brain/` — Bộ não trợ lý: pipeline âm thanh (`audio/`), VLM JSON schema & retry (`vlm/`), quản lý hội thoại & ngữ cảnh bàn (`dialog/`), planner & orchestrator (`planner/`).
- `studio/` — Three.js Web Studio (HTTP + WebSocket 15 Hz).
- `scripts/` — Kiểm chứng sim, sinh/kiểm tra frozen tests, thu demo, đánh giá GĐ2.
- `configs/` — Preset randomization (`none`/`light`/`full`), định nghĩa task, bộ test đóng băng (`test_seen`, `test_unseen`, `test_real`), cấu hình train (`train/`).
- `cad/` — BOM sơ bộ (`bom.yaml`) và công cụ tính ngân sách thể tích/khối lượng (`budget.py`).
- `firmware/` — Vị trí firmware ESP32-S3 (GĐ5).
- `docs/` — Đặc tả dự án, hợp đồng giao diện, kiến trúc tích hợp, giao thức PC↔MCU, sơ đồ khối, nhật ký quyết định (`decisions.md`).
- `experiments/` — Báo cáo cổng DoD theo từng giai đoạn và kết quả thí nghiệm.
- `tests/` — Bộ test tự động `pytest` (bao gồm kiểm tra AST ranh giới kiến trúc).
