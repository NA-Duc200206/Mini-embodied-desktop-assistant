# Mini Embodied Desktop Assistant (`embodied-ai-playground`)

Trợ lý AI để bàn có thân xác (robot mini 4 bánh + cổ pan/tilt + màn hình mặt + camera đầu + mic/loa + tay mini) theo hướng **ML-first, hardware-reproducible**.

Xem lộ trình đầy đủ tại [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md).

## Cài đặt môi trường

Dự án cố định **Python 3.12** qua [`uv`](https://docs.astral.sh/uv/) để đồng nhất giữa máy cá nhân và server huấn luyện.

### 1. Máy cá nhân (phát triển, mô phỏng, inference & kiểm thử)

```bash
uv sync --extra dev
uv run ruff check .
uv run pytest -v
```

### 2. Server GPU từ xa (sinh dataset headless & huấn luyện LeRobot/ACT)

```bash
uv sync --extra train
export MUJOCO_GL=egl
```

## Cấu trúc chính

- `robot_spec.yaml` — Nguồn sự thật vật lý duy nhất cho sim, CAD, firmware và policy.
- `interface/` — `RobotInterface`, schema quan sát/hành động, codec giao thức PC↔MCU, logger JSONL.
- `configs/` — Preset randomization (`none`/`light`/`full`), định nghĩa task, bộ test đóng băng (`test_seen`, `test_unseen`, `test_real`).
- `cad/` — BOM sơ bộ (`bom.yaml`) và công cụ tính ngân sách thể tích/khối lượng (`budget.py`).
- `docs/` — Đặc tả dự án, hợp đồng giao diện, giao thức PC↔MCU, sơ đồ khối, nhật ký quyết định (`decisions.md`).
- `experiments/` — Báo cáo cổng DoD theo từng giai đoạn và kết quả thí nghiệm.
