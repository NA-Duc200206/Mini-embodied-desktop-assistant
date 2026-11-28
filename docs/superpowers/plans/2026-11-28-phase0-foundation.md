# Mini Embodied Desktop Assistant — Kế hoạch triển khai (Tổng thể & Chi tiết Giai đoạn 0)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Xây dựng hoàn chỉnh nền móng kỹ thuật của Giai đoạn 0 (`robot_spec.yaml`, `RobotInterface`, stub `SimRobotBackend`, giao thức PC↔MCU, bộ task/metric/test set đóng băng, BOM kèm ngân sách thể tích/khối lượng, nhật ký quyết định `docs/decisions.md` và báo cáo DoD GĐ0) để mở khóa triển khai Giai đoạn 1–7 theo đúng gate DoD.

**Architecture:** Dự án tuân thủ kiến trúc tách lớp nghiêm ngặt: một nguồn sự thật vật lý duy nhất (`robot_spec.yaml`) nuôi toàn bộ sim/CAD/firmware/policy; mọi truy cập robot đi qua lớp trừu tượng `RobotInterface`; lớp phản xạ an toàn luôn có ưu tiên cao nhất; mọi thí nghiệm và bộ test kiểm thử (`test_seen`, `test_unseen`, `test_real`) được đóng băng seed + checksum ngay từ đầu. Vì `doc/PROJECT_PLAN.md` gồm 8 giai đoạn độc lập có gate DoD kéo dài 18–22 tuần, kế hoạch được chia thành **Lộ trình phân tầng theo Giai đoạn** (dưới đây) và **Kế hoạch triển khai chi tiết từng task cho Giai đoạn 0**; các giai đoạn tiếp theo sẽ được lập kế hoạch chi tiết ngay sau khi đạt DoD của giai đoạn trước.

**Tech Stack:** Python 3.12 (quản lý bằng `uv`, do Python hệ thống là 3.14 không tương thích wheel PyTorch/MuJoCo/LeRobot), Pydantic v2, PyYAML, NumPy, MuJoCo (hỗ trợ headless `MUJOCO_GL=egl`/`osmesa` trên server), Gymnasium, PyTorch + LeRobot (nhóm phụ thuộc tách riêng `[train]` để cài trên server GPU), pytest, ruff, GitHub Actions CI.

**Spec:** [PROJECT_PLAN.md](file:///run/media/na_duc/Folder/MyProject/Mini-embedied-desktop-assistent/doc/PROJECT_PLAN.md)

---

## Phân rã phạm vi theo Giai đoạn (Multi-Phase Roadmap)

Theo nguyên tắc **Gate theo DoD** (Mục 1.1 của spec), dự án được chia thành các kế hoạch triển khai riêng theo từng giai đoạn — mỗi giai đoạn tạo ra phần mềm/tài liệu kiểm thử được độc lập:

| Kế hoạch | Giai đoạn | Điều kiện bắt đầu | Đầu ra & DoD chính |
|----------|-----------|-------------------|---------------------|
| **Plan 0 (Tài liệu này)** | **GĐ0 — Nền móng** (1 tuần) | Ngay lập tức | Repo + `uv`/Python 3.12 + CI xanh, `robot_spec.yaml`, BOM + ngân sách thể tích, `RobotInterface` + stub sim, giao thức PC↔MCU, task/metric/test set đóng băng, `docs/decisions.md`, `experiments/phase0_report.md` |
| Plan 1 | **GĐ1 — Môi trường mô phỏng** (2 tuần) | Đạt DoD GĐ0 | Script sinh MJCF từ spec, scene bàn có mép + đồ vật, `SimRobotBackend` MuJoCo, mô hình động cơ/trễ/nhiễu, randomization loader, `ApproachEnv`/`PushToEnv`, lớp phản xạ Python, kết nối `studio/`, bảng mô-men khớp, benchmark ≥ 30 Hz, 1000 reset ổn định |
| Plan 2 | **GĐ2 — Expert & Baseline cổ điển** (2 tuần) | Đạt DoD GĐ1 | Expert đặc quyền (`approach`, `push_to` ≥ 95%), baseline ảnh cổ điển (detector + visual servoing + PID `look_at`), pipeline thu demo LeRobot ≥ 1000 demo/ngày |
| Plan 3 | **GĐ3 — Huấn luyện policy trong sim** (3–4 tuần) | Đạt DoD GĐ2 | Sinh dataset headless & huấn luyện ACT (LeRobot) trên **server GPU** (1k/3k/10k cho Q1), bảng ablation randomization (Q2) và kiến trúc, tải checkpoint nhẹ về máy cá nhân để chạy thử/đánh giá với phản xạ bật (`approach` ≥ 80%, `push_to` ≥ 60% trên `test_unseen`), `experiments/phase3_report.md` |
| Plan 4 | **GĐ4 — Bộ não trợ lý** (3 tuần, **song song GĐ2–3**) | Đạt DoD GĐ0 (chạy được với stub/sim) | Silero VAD → faster-whisper VI/EN → TTS streaming + barge-in, VLM JSON `{speech, emotion, skill, target}` + retry, Dialog Manager (ngữ cảnh bàn, nhắc việc, Pomodoro), Planner qua `RobotInterface`, mắt cảm xúc Studio, độ trễ < 2.5 s (≥ 90%) |
| Plan 5 | **GĐ5 — Reference build phần cứng** (4 tuần) | Đạt DoD GĐ3 *(đặt linh kiện cuối GĐ1)* | Chốt scale (1.0/1.3), CAD/in 3D + mạch nguồn chống brownout, firmware ESP32-S3 (hàng đợi chunk 50 Hz, phản xạ cứng C++, watchdog 300 ms, stream), `RealRobotBackend`, calibration + system ID, zero-shot `test_real` (30 thử), 0/100 rơi bàn, pin ≥ 45 phút |
| Plan 6 | **GĐ6 — Thu hẹp khoảng cách sim-to-real** (3 tuần) | Đạt DoD GĐ5 | Cập nhật sim theo SysID, teleop thu 20/50/100 demo thật trên máy cá nhân → đồng bộ lên **server GPU** để fine-tune vs real-only (Q3) → kéo checkpoint về test trên robot thật, phân tích nguyên nhân thất bại (`experiments/sim2real_analysis.md`), mở rộng Q4 SmolVLA nếu còn thời gian |
| Plan 7 | **GĐ7 — Đóng gói tái hiện** (2 tuần) | Đạt DoD GĐ6 | README + cài 1 lệnh, BOM/CAD/sơ đồ dây/firmware chốt, checkpoint + dataset mẫu, `experiments/final_report.md`, kiểm thử tái hiện trên máy sạch |

> **Phân bổ tài nguyên Máy cá nhân ↔ Server GPU:**
> - **Python:** Hệ thống hiện là `3.14.10`, nhưng `uv` đã có sẵn `cpython-3.12.15`. Kế hoạch cố định Python `3.12` + `uv.lock` để cài đặt đồng nhất giữa máy cá nhân và server Linux.
> - **Máy cá nhân (RTX 4050 Laptop 6 GB VRAM):** Phát triển code, chạy MuJoCo tương tác/Studio, thu demo thật (teleop), chạy **inference** policy đã train (ACT ở 15 Hz chỉ tốn < 1 GB VRAM), và chạy Bộ não trợ lý (`faster-whisper` nhẹ + VLM qua API). Không bắt buộc cài stack huấn luyện nặng ở máy cá nhân.
> - **Server GPU (đào tạo từ xa):** Sinh dataset số lượng lớn ở chế độ headless (`MUJOCO_GL=egl`, không cần màn hình và không tốn băng thông upload dataset từ laptop), chạy toàn bộ huấn luyện & ablation GĐ3 và fine-tune GĐ6 bằng `uv sync --extra train`, sau đó đồng bộ checkpoint gọn nhẹ về máy cá nhân (qua Hugging Face Hub / `rsync` / SSH).

---

## Global Constraints (Giai đoạn 0 & xuyên suốt dự án)

- **Gate theo DoD:** Chưa hoàn thành DoD GĐ0 và báo cáo `experiments/phase0_report.md` thì không sang GĐ1.
- **Một nguồn sự thật:** Mọi kích thước, khối lượng, khớp, cảm biến, giới hạn nằm duy nhất trong `robot_spec.yaml`; không hard-code số liệu vật lý ở nơi khác.
- **Ranh giới `RobotInterface`:** `brain/` và `motion/learned/` tuyệt đối không import `mujoco`, `serial`, hay `socket` trực tiếp; mọi tương tác đi qua `RobotInterface`.
- **Ưu tiên phản xạ:** Lớp phản xạ an toàn (mép bàn ToF < `edge_threshold_m` = `0.04` m, giới hạn khớp/tốc độ, timeout giao tiếp > `300` ms) luôn ghi đè lệnh từ policy/VLM.
- **Phạm vi policy v1:** Không gian hành động policy đúng 4 chiều `[wheel_left, wheel_right, neck_pan, neck_tilt]` chuẩn hóa `[-1, 1]`. Tay mini (`arm_shoulder`, `arm_elbow`) **không** nằm trong policy v1 (chỉ dùng cử chỉ kịch bản).
- **Quan sát policy vs đặc quyền:** Policy chỉ nhận ảnh đầu `(H, W, 3)` `uint8` + trạng thái bản thể (`neck_angles`, `wheel_velocities`, `edge_distances[4]`). Trạng thái đặc quyền (tọa độ vật, mép bàn) chỉ dành cho expert.
- **Tái lập & logging:** Mọi episode/thí nghiệm bắt buộc lưu `seed`, `git_commit`, `config_hash`, và log dạng JSON Lines (`.jsonl`); phân loại lỗi cố định trong `{timeout, fell_off, lost_target, collision, other}`.
- **Quy cách kích thước mục tiêu:** Thân thu nhỏ `0.115 × 0.067 × 0.094` m (`scale: 1.0`), ngân sách thể tích linh kiện ≤ 75% thể tích lòng thân; nếu vượt ngưỡng thì ghi nhận rõ và chốt `scale: 1.3` cho reference build.
- **Kiểm chứng tài liệu/phiên bản:** Pin phiên bản trong `pyproject.toml` + `uv.lock`; kiểm tra API thực tế của thư viện (LeRobot/MuJoCo) trước khi tích hợp, không đoán.

---

## Review Focus

Năm nhóm đầu vào / lỗi tiềm ẩn mà spec hàm ý nhưng dễ bị bỏ sót nếu không có test khóa chặt ngay từ GĐ0:

1. **Lệch hình học khi đổi `scale` trong `robot_spec.yaml`:** Nếu người dùng đổi `scale: 1.0` sang `1.3`, kích thước thân, trọng tâm và tọa độ 4 cảm biến ToF ở 4 góc đáy phải scale đồng nhất — nếu không sim/CAD sẽ đặt ToF lệch khỏi thân. *(Khóa bằng test ở Task 2)*
2. **Hành động không hợp lệ từ policy/VLM (NaN, Inf, vượt `[-1, 1]`, sai số chiều, nhầm cả tay mini):** Một `ActionChunk` có `NaN`, giá trị `> 1.0`, `T == 0`, hoặc 6 chiều (chứa khớp tay) phải bị từ chối rõ ràng trước khi tới backend. *(Khóa bằng test ở Task 3)*
3. **Vi phạm ranh giới kiến trúc (Quy tắc 3):** Mã trong `brain/` hoặc `motion/learned/` vô tình import thẳng `mujoco`, `serial`, hoặc `socket` làm hỏng tính thay thế sim↔thật. *(Khóa bằng test tĩnh AST ở Task 3)*
4. **Rớt gói Wi-Fi, gói tin lỗi/cắt cụt, hoặc mất kết nối quá `300` ms:** Codec giao thức phải phát hiện sai framing/checksum/độ dài chunk; `CommWatchdog` phải kích hoạt dừng an toàn ngay khi quá `comm_timeout_ms`. *(Khóa bằng test ở Task 4)*
5. **Trôi bộ test đóng băng hoặc thiếu siêu dữ liệu tái lập:** `test_seen.json` (200) / `test_unseen.json` (200) bị chỉnh sửa ngoài ý muốn hoặc trùng seed giữa seen/unseen, hay log episode thiếu `seed`/`config_hash`/`git_commit`. *(Khóa bằng test ở Task 5)*

---

## Cấu trúc file dự kiến sau Giai đoạn 0

```text
Mini-embedied-desktop-assistent/
├── .gitignore
├── .python-version                      # 3.12
├── pyproject.toml                       # cấu hình dự án, dependencies, pytest, ruff
├── uv.lock                              # lockfile tái lập
├── README.md                            # mô tả dự án & lệnh cài đặt/chạy test GĐ0
├── robot_spec.yaml                      # nguồn sự thật duy nhất (0.2)
├── .github/workflows/ci.yml             # CI chạy ruff + pytest (0.1)
├── configs/
│   ├── randomization/
│   │   ├── none.yaml                    # tắt randomization
│   │   ├── light.yaml                   # randomization mức nhẹ
│   │   └── full.yaml                    # randomization đầy đủ (Mục 3.4)
│   ├── tasks/
│   │   ├── tasks.yaml                   # định nghĩa task, metric, failure taxonomy (0.6)
│   │   ├── test_seen.json               # 200 tình huống đóng băng (seen)
│   │   ├── test_unseen.json             # 200 tình huống đóng băng (unseen)
│   │   ├── test_real.yaml               # 30 tình huống thật tái lập bằng băng dính
│   │   └── checksums.json               # SHA-256 của test_seen & test_unseen
│   └── train/
│       └── .gitkeep
├── interface/
│   ├── __init__.py
│   ├── spec.py                          # Pydantic loader/validator cho robot_spec.yaml (0.2)
│   ├── types.py                         # Observation, ActionChunk, ActionSpace, LeRobot schema (0.4)
│   ├── robot_interface.py               # ABC RobotInterface (0.4)
│   ├── sim_backend.py                   # Stub SimRobotBackend có kiểm tra hợp lệ + E-stop (0.4, 8.2)
│   ├── real_backend.py                  # Skeleton RealRobotBackend (chờ GĐ5)
│   ├── protocol.py                      # Codec PC<->MCU + CommWatchdog 300ms (0.5)
│   └── experiment_log.py                # EpisodeRecord, FailureReason, EpisodeLogger JSONL (0.6)
├── sim/                                 # package rỗng có __init__.py chuẩn bị cho GĐ1
│   ├── __init__.py
│   ├── mjcf/__init__.py
│   ├── scenes/__init__.py
│   ├── models/__init__.py
│   └── envs/__init__.py
├── motion/                              # package rỗng có __init__.py chuẩn bị cho GĐ1-3
│   ├── __init__.py
│   ├── reflex/__init__.py
│   ├── classic/__init__.py
│   ├── expert/__init__.py
│   └── learned/__init__.py
├── brain/                               # package rỗng có __init__.py chuẩn bị cho GĐ4
│   ├── __init__.py
│   ├── audio/__init__.py
│   ├── vlm/__init__.py
│   ├── dialog/__init__.py
│   └── planner/__init__.py
├── studio/.gitkeep
├── firmware/.gitkeep
├── cad/
│   ├── __init__.py
│   ├── bom.yaml                         # BOM sơ bộ kèm kích thước & khối lượng thật (0.3)
│   └── budget.py                        # Tính ngân sách thể tích/khối lượng cho scale 1.0 & 1.3 (0.3)
├── scripts/
│   └── generate_frozen_tests.py         # Sinh & kiểm tra checksum bộ test đóng băng (0.6)
├── experiments/
│   └── phase0_report.md                 # Báo cáo kết thúc GĐ0 + xác nhận DoD (Mục 7)
├── docs/
│   ├── PROJECT_PLAN.md                  # di chuyển từ doc/PROJECT_PLAN.md
│   ├── robot_interface.md               # đặc tả giao diện + schema LeRobot (0.4)
│   ├── protocol.md                      # đặc tả giao thức PC<->MCU (0.5)
│   ├── architecture_block_diagram.md    # sơ đồ khối hệ thống (DoD GĐ0)
│   ├── decisions.md                     # nhật ký quyết định ADR-001..006 (0.7, 8.4)
│   └── superpowers/plans/
│       └── 2026-11-28-phase0-foundation.md
└── tests/
    ├── test_scaffold.py
    ├── test_robot_spec.py
    ├── test_robot_interface.py
    ├── test_protocol.py
    ├── test_tasks_and_configs.py
    └── test_bom_budget.py
```

---

## Kế hoạch chi tiết Giai đoạn 0 (Task 1 → Task 7)

### Task 1: Khởi tạo repo, môi trường Python 3.12 (`uv`), cấu trúc thư mục và CI (Mục 0.1)

**Files:**
- Create: `.gitignore`, `.python-version`, `pyproject.toml`, `uv.lock`, `.github/workflows/ci.yml`, `README.md`
- Create: `interface/__init__.py`, `sim/__init__.py`, `sim/mjcf/__init__.py`, `sim/scenes/__init__.py`, `sim/models/__init__.py`, `sim/envs/__init__.py`, `motion/__init__.py`, `motion/reflex/__init__.py`, `motion/classic/__init__.py`, `motion/expert/__init__.py`, `motion/learned/__init__.py`, `brain/__init__.py`, `brain/audio/__init__.py`, `brain/vlm/__init__.py`, `brain/dialog/__init__.py`, `brain/planner/__init__.py`, `cad/__init__.py`, `configs/train/.gitkeep`, `studio/.gitkeep`, `firmware/.gitkeep`
- Move: `doc/PROJECT_PLAN.md` → `docs/PROJECT_PLAN.md` (xóa thư mục `doc/` sau khi chuyển để thống nhất với Mục 2)
- Test: `tests/test_scaffold.py`

**Interfaces:**
- Consumes: Không có (task đầu tiên).
- Produces: Môi trường `uv` chạy Python 3.12 với `pytest`, `ruff`, `pydantic`, `pyyaml`, `numpy`, `gymnasium`, `mujoco` cài nhẹ trên máy cá nhân, và nhóm optional `[train]` (`torch`, `lerobot`) sẵn sàng chạy trên server GPU qua cùng `uv.lock`; cấu trúc package importable `interface`, `sim`, `motion`, `brain`, `cad`.

- [ ] **Step 1: Khởi tạo git repo và cấu hình Python 3.12 với `uv`**

Khởi tạo `git init`, đặt `.python-version` là `3.12`, tạo `.gitignore` (bỏ qua `.venv/`, `__pycache__/`, `.pytest_cache/`, `.ruff_cache/`, `*.pyc`, `experiments/runs/`, `*.mp4`, `*.pt`, `*.safetensors`), di chuyển `doc/PROJECT_PLAN.md` sang `docs/PROJECT_PLAN.md`.

- [ ] **Step 2: Viết `pyproject.toml`, skeleton packages, `README.md` và `.github/workflows/ci.yml`**

Trong `pyproject.toml`:
- `name = "embodied-ai-playground"`, `version = "0.1.0"`, `requires-python = ">=3.11,<3.13"`
- `dependencies`: `pydantic>=2.7,<3`, `pyyaml>=6.0,<7`, `numpy>=1.26,<3`, `gymnasium>=1.0,<2`, `mujoco>=3.2,<4`
- `[project.optional-dependencies]`:
  - `dev = ["pytest>=8.0,<9", "ruff>=0.6,<1"]`
  - `train = ["torch>=2.4,<3", "lerobot"]` (nhóm cài trên server GPU; kiểm tra phiên bản hiện hành của `lerobot` trước khi pin giới hạn cụ thể theo Quy tắc 11; máy cá nhân không cần tải gói CUDA nặng ở GĐ0)
- Cấu hình `[tool.pytest.ini_options]` (`testpaths = ["tests"]`) và `[tool.ruff]` (`line-length = 100`, `target-version = "py312"`).
- Cấu hình `[tool.hatch.build.targets.wheel]` (hoặc `setuptools.packages.find`) để tìm `interface`, `sim`, `motion`, `brain`, `cad`.
- Trong `.github/workflows/ci.yml`: cài `uv`, `uv sync --extra dev`, chạy `uv run ruff check .` và `uv run pytest -v`.

- [ ] **Step 3: Viết test kiểm tra scaffold và môi trường (`tests/test_scaffold.py`)**

```python
import importlib
import sys
from pathlib import Path

REQUIRED_DIRS = [
    "configs/randomization",
    "configs/tasks",
    "configs/train",
    "interface",
    "sim/mjcf",
    "sim/scenes",
    "sim/models",
    "sim/envs",
    "motion/reflex",
    "motion/classic",
    "motion/expert",
    "motion/learned",
    "brain/audio",
    "brain/vlm",
    "brain/dialog",
    "brain/planner",
    "studio",
    "firmware",
    "cad",
    "experiments",
    "tests",
    "docs",
]

def test_python_version_compatible():
    assert (3, 11) <= sys.version_info[:2] < (3, 13)

def test_repo_directory_structure():
    root = Path(__file__).resolve().parent.parent
    for rel in REQUIRED_DIRS:
        assert (root / rel).is_dir(), f"Missing directory: {rel}"
    assert (root / "docs" / "PROJECT_PLAN.md").is_file()

def test_core_packages_importable():
    for pkg in ("interface", "sim", "motion", "brain", "mujoco", "gymnasium", "pydantic", "yaml", "numpy"):
        importlib.import_module(pkg)
```

- [ ] **Step 4: Sync môi trường `uv` (nhẹ cho máy cá nhân) và khóa `uv.lock` cho cả `[train]`**

Run:
```bash
uv lock
uv sync --extra dev
uv run ruff check .
uv run pytest tests/test_scaffold.py -v
```
Expected: `uv lock` giải quyết sạch cả phụ thuộc core + `dev` + `train` (khóa phiên bản `torch` + `lerobot` trong `uv.lock` mà **không** cần tải wheel CUDA lớn về laptop ở GĐ0), `uv sync --extra dev` cài nhẹ trên máy cá nhân, `3 passed`, ruff báo 0 lỗi. Ghi hướng dẫn cài trên server (`uv sync --extra train` + `MUJOCO_GL=egl`) vào `README.md`.

- [ ] **Step 5: Commit**

```bash
git add .gitignore .python-version pyproject.toml uv.lock README.md .github/workflows/ci.yml docs/PROJECT_PLAN.md interface sim motion brain configs studio firmware cad experiments tests/test_scaffold.py
git commit -m "chore: scaffold repository, Python 3.12 uv environment, and CI"
```

---

### Task 2: `robot_spec.yaml` và bộ nạp/kiểm chứng `RobotSpec` (Mục 0.2)

**Files:**
- Create: `robot_spec.yaml`
- Create: `interface/spec.py`
- Test: `tests/test_robot_spec.py`

**Interfaces:**
- Consumes: `pydantic`, `pyyaml`.
- Produces (trong `interface/spec.py`):
  - `JointSpec(name: str, range_deg: tuple[float, float], max_speed_deg_s: float, max_torque_nm: float = 0.15)`
  - `BodySpec(length_m: float, width_m: float, height_m: float, mass_kg: float, com_offset_m: tuple[float, float, float], wall_thickness_m: float = 0.0025)`
  - `BaseSpec(wheels: int, wheel_diameter_m: float, wheel_friction: float, motor: str, max_wheel_speed_rad_s: float, drive: str)`
  - `CameraSpec(resolution: tuple[int, int], fov_deg: float, fps: int, mount: str)`
  - `EdgeTofSpec(count: int, range_m: tuple[float, float], edge_threshold_m: float, noise_std_m: float, dropout_prob: float, inset_ratio: float = 0.85)`
  - `ControlSpec(policy_hz: int, chunk_len: int, mcu_loop_hz: int, comm_timeout_ms: int)`
  - `LatencySpec(min: int, max: int)`
  - `RobotSpec`: chứa toàn bộ cấu trúc từ `robot_spec.yaml`, kèm các phương thức:
    - `scaled_body() -> BodySpec` (nhân `length_m`, `width_m`, `height_m`, `com_offset_m` theo `scale`, không mutate bản gốc)
    - `edge_sensor_positions_m() -> list[tuple[float, float, float]]` (tính tọa độ 4 góc đáy `(±x, ±y, z)` từ `scaled_body()` và `inset_ratio`)
    - `policy_action_names() -> tuple[str, str, str, str]` (luôn trả về `("wheel_left", "wheel_right", "neck_pan", "neck_tilt")`, không bao gồm khớp tay)
    - `joint_by_name(name: str) -> JointSpec`
  - `load_robot_spec(path: Path | str = "robot_spec.yaml") -> RobotSpec`

- [ ] **Step 1: Viết các test thất bại trong `tests/test_robot_spec.py`**

```python
from pathlib import Path
import pytest
from interface.spec import RobotSpec, load_robot_spec

ROOT = Path(__file__).resolve().parent.parent

def test_load_default_robot_spec():
    spec = load_robot_spec(ROOT / "robot_spec.yaml")
    assert spec.name == "mini_desk_assistant"
    assert spec.body.length_m == pytest.approx(0.115)
    assert spec.body.width_m == pytest.approx(0.067)
    assert spec.body.height_m == pytest.approx(0.094)
    assert spec.base.wheels == 4
    assert spec.sensors.edge_tof.count == 4
    assert spec.sensors.edge_tof.edge_threshold_m == pytest.approx(0.04)
    assert spec.control.policy_hz == 15
    assert spec.control.chunk_len == 10
    assert spec.control.mcu_loop_hz == 50
    assert spec.control.comm_timeout_ms == 300
    assert spec.policy_action_names() == ("wheel_left", "wheel_right", "neck_pan", "neck_tilt")
    assert all("arm" not in name for name in spec.policy_action_names())

def test_scale_updates_geometry_and_tof_positions():
    base_spec = load_robot_spec(ROOT / "robot_spec.yaml")
    scaled_spec = base_spec.model_copy(update={"scale": 1.3})
    assert scaled_spec.scaled_body().length_m == pytest.approx(base_spec.body.length_m * 1.3)
    assert scaled_spec.scaled_body().width_m == pytest.approx(base_spec.body.width_m * 1.3)
    pos_1 = base_spec.edge_sensor_positions_m()
    pos_13 = scaled_spec.edge_sensor_positions_m()
    assert len(pos_1) == 4 and len(pos_13) == 4
    assert abs(pos_13[0][0]) == pytest.approx(abs(pos_1[0][0]) * 1.3)
    assert abs(pos_13[0][1]) == pytest.approx(abs(pos_1[0][1]) * 1.3)

def test_rejects_invalid_spec_constraints():
    spec = load_robot_spec(ROOT / "robot_spec.yaml")
    raw = spec.model_dump()
    raw["scale"] = -0.5
    with pytest.raises(ValueError):
        RobotSpec.model_validate(raw)

    raw_tof = spec.model_dump()
    raw_tof["sensors"]["edge_tof"]["count"] = 2
    with pytest.raises(ValueError):
        RobotSpec.model_validate(raw_tof)

    raw_joint = spec.model_dump()
    raw_joint["neck"]["joints"][0]["range_deg"] = [90, -90]
    with pytest.raises(ValueError):
        RobotSpec.model_validate(raw_joint)
```

- [ ] **Step 2: Chạy test xác nhận thất bại**

Run: `uv run pytest tests/test_robot_spec.py -v`
Expected: FAIL với `ModuleNotFoundError: No module named 'interface.spec'`.

- [ ] **Step 3: Tạo `robot_spec.yaml` và triển khai `interface/spec.py`**

- Trong `robot_spec.yaml`: điền đầy đủ giá trị từ Mục 3.1 của `PROJECT_PLAN.md`, bổ sung thêm `wall_thickness_m: 0.0025`, `max_torque_nm` ước lượng cho từng servo cổ/tay, `inset_ratio: 0.85` cho 4 cảm biến ToF góc đáy, và `arm.policy_enabled: false` (khóa rõ Quy tắc 10).
- Trong `interface/spec.py`: dùng Pydantic v2 `BaseModel` với `ConfigDict(extra="forbid")` để bắt lỗi gõ sai khóa YAML; validate `scale > 0`, kích thước/khối lượng `> 0`, `range_deg[0] < range_deg[1]`, `edge_tof.count == 4`, `0 < range_m[0] < edge_threshold_m < range_m[1]`, `0 <= dropout_prob <= 1`, `latency_ms.min <= latency_ms.max`, `arm.policy_enabled is False`. `load_robot_spec()` đọc mục gốc `robot:` từ YAML và trả về `RobotSpec`.

- [ ] **Step 4: Chạy test và ruff xác nhận pass**

Run: `uv run pytest tests/test_robot_spec.py -v && uv run ruff check interface/spec.py tests/test_robot_spec.py`
Expected: `3 passed`, ruff 0 lỗi.

- [ ] **Step 5: Commit**

```bash
git add robot_spec.yaml interface/spec.py tests/test_robot_spec.py
git commit -m "feat: add robot_spec.yaml single source of truth and Pydantic validator"
```

---

### Task 3: `RobotInterface`, Schema dữ liệu & LeRobot, Stub `SimRobotBackend` và kiểm tra ranh giới kiến trúc (Mục 0.4, 8.2)

**Files:**
- Create: `interface/types.py`
- Create: `interface/robot_interface.py`
- Create: `interface/sim_backend.py`
- Create: `interface/real_backend.py`
- Create: `docs/robot_interface.md`
- Test: `tests/test_robot_interface.py`

**Interfaces:**
- Consumes: `interface.spec.RobotSpec`, `interface.spec.load_robot_spec`.
- Produces:
  - Trong `interface/types.py`:
    - `Observation(image: np.ndarray, neck_angles_deg: np.ndarray, arm_angles_deg: np.ndarray, wheel_velocities_rad_s: np.ndarray, edge_distances_m: np.ndarray, timestamp_s: float, imu: np.ndarray | None = None)` kèm hàm `validate(spec: RobotSpec) -> None` và `to_proprio_vector() -> np.ndarray` (trả về vector 8 chiều `[neck_pan, neck_tilt, wheel_l, wheel_r, tof_fl, tof_fr, tof_rl, tof_rr]` cho policy — không chứa trạng thái đặc quyền, không chứa góc tay).
    - `ActionChunk(actions: np.ndarray, hz: float, chunk_id: int = 0)` với `actions` shape `(T, 4)` dtype `float32` trong `[-1.0, 1.0]`, kèm `validate(spec: RobotSpec) -> None`.
    - `ActionSpace(spec: RobotSpec)` với `denormalize(norm_actions: np.ndarray) -> np.ndarray` và `normalize(physical_actions: np.ndarray) -> np.ndarray` ánh xạ giữa `[-1, 1]` và giới hạn `[±max_wheel_speed_rad_s, neck_pan.range_deg, neck_tilt.range_deg]`.
    - `build_lerobot_features(spec: RobotSpec) -> dict[str, dict]` trả về schema feature chuẩn dùng chung giữa sim và thật (`observation.images.head`, `observation.state` 8-dim, `action` 4-dim).
  - Trong `interface/robot_interface.py`:
    - `class RobotInterface(ABC)` với đúng 5 phương thức trừu tượng ở Mục 3.2: `get_observation() -> Observation`, `send_action_chunk(chunk: ActionChunk) -> None`, `emergency_stop() -> None`, `reset(seed: int | None = None) -> Observation`, `spec() -> RobotSpec`, cộng thêm `close() -> None`.
  - Trong `interface/sim_backend.py`:
    - `class SimRobotBackend(RobotInterface)` (stub GĐ0: trạng thái nội bộ xác định theo `seed`, kiểm tra `chunk.validate(spec)`, chốt `emergency_stop()` cho tới khi `reset()` lại, mô phỏng đơn giản lớp phản xạ khóa tiến khi bất kỳ `edge_distances_m < edge_threshold_m` để Studio/Brain/test dùng được ngay).
  - Trong `interface/real_backend.py`:
    - `class RealRobotBackend(RobotInterface)` (skeleton: giữ `RobotSpec`, validate chunk đầu vào, raise `NotImplementedError("RealRobotBackend hardware transport is implemented in Phase 5")` khi gọi I/O thật).

- [ ] **Step 1: Viết các test thất bại trong `tests/test_robot_interface.py`**

```python
import ast
from pathlib import Path
import numpy as np
import pytest
from interface.robot_interface import RobotInterface
from interface.sim_backend import SimRobotBackend
from interface.real_backend import RealRobotBackend
from interface.spec import load_robot_spec
from interface.types import ActionChunk, ActionSpace, build_lerobot_features

ROOT = Path(__file__).resolve().parent.parent

def test_stub_sim_backend_contract_and_determinism():
    spec = load_robot_spec(ROOT / "robot_spec.yaml")
    backend = SimRobotBackend(spec)
    assert isinstance(backend, RobotInterface)
    obs1 = backend.reset(seed=42)
    obs2 = backend.reset(seed=42)
    h, w = spec.sensors.head_camera.resolution
    assert obs1.image.shape == (h, w, 3)
    assert obs1.image.dtype == np.uint8
    assert np.array_equal(obs1.image, obs2.image)
    assert obs1.to_proprio_vector().shape == (8,)

def test_rejects_invalid_action_shape_and_non_finite_values():
    spec = load_robot_spec(ROOT / "robot_spec.yaml")
    backend = SimRobotBackend(spec)
    backend.reset(seed=1)

    # Sai số chiều (6 chiều cố gửi khớp tay)
    with pytest.raises(ValueError):
        backend.send_action_chunk(ActionChunk(actions=np.zeros((10, 6), dtype=np.float32), hz=15.0))
    # Rỗng (T=0)
    with pytest.raises(ValueError):
        backend.send_action_chunk(ActionChunk(actions=np.zeros((0, 4), dtype=np.float32), hz=15.0))
    # NaN / vượt [-1, 1]
    bad_nan = np.zeros((10, 4), dtype=np.float32)
    bad_nan[0, 0] = np.nan
    with pytest.raises(ValueError):
        backend.send_action_chunk(ActionChunk(actions=bad_nan, hz=15.0))
    bad_range = np.full((10, 4), 1.5, dtype=np.float32)
    with pytest.raises(ValueError):
        backend.send_action_chunk(ActionChunk(actions=bad_range, hz=15.0))

def test_emergency_stop_latches_until_reset():
    spec = load_robot_spec(ROOT / "robot_spec.yaml")
    backend = SimRobotBackend(spec)
    backend.reset(seed=7)
    backend.emergency_stop()
    chunk = ActionChunk(actions=np.ones((5, 4), dtype=np.float32) * 0.5, hz=15.0)
    backend.send_action_chunk(chunk)
    obs = backend.get_observation()
    assert np.allclose(obs.wheel_velocities_rad_s, 0.0)
    backend.reset(seed=7)
    backend.send_action_chunk(chunk)
    obs_after = backend.get_observation()
    assert np.any(obs_after.wheel_velocities_rad_s > 0.0)

def test_action_space_roundtrip_and_lerobot_schema():
    spec = load_robot_spec(ROOT / "robot_spec.yaml")
    space = ActionSpace(spec)
    norm = np.array([[0.5, -0.5, 0.25, -0.25]], dtype=np.float32)
    phys = space.denormalize(norm)
    assert np.allclose(space.normalize(phys), norm, atol=1e-5)
    features = build_lerobot_features(spec)
    assert features["observation.images.head"]["shape"] == (224, 224, 3)
    assert features["observation.state"]["shape"] == (8,)
    assert features["action"]["shape"] == (4,)

def test_real_backend_skeleton_raises_not_implemented():
    spec = load_robot_spec(ROOT / "robot_spec.yaml")
    real = RealRobotBackend(spec)
    assert real.spec() == spec
    with pytest.raises(NotImplementedError):
        real.get_observation()

def test_architecture_boundary_no_direct_backend_imports():
    forbidden = {"mujoco", "serial", "socket"}
    for folder in (ROOT / "brain", ROOT / "motion" / "learned"):
        for py_file in folder.rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = {alias.name.split(".")[0] for alias in node.names}
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names = {node.module.split(".")[0]}
                else:
                    names = set()
                assert not (names & forbidden), f"{py_file} imports forbidden module {names & forbidden}"
```

- [ ] **Step 2: Chạy test xác nhận thất bại**

Run: `uv run pytest tests/test_robot_interface.py -v`
Expected: FAIL với `ModuleNotFoundError`.

- [ ] **Step 3: Triển khai `interface/types.py`, `interface/robot_interface.py`, `interface/sim_backend.py`, `interface/real_backend.py` và viết `docs/robot_interface.md`**

- `interface/types.py`: triển khai dataclass `Observation`, `ActionChunk`, `ActionSpace` và `build_lerobot_features(spec)`. `Observation.validate(spec)` kiểm tra shape `(H, W, 3)` `uint8`, `neck_angles_deg` shape `(2,)`, `arm_angles_deg` shape `(2,)`, `wheel_velocities_rad_s` shape `(2,)`, `edge_distances_m` shape `(4,)`. `ActionChunk.validate(spec)` kiểm tra 2D shape `(T, 4)` với `T >= 1`, `hz > 0`, toàn bộ phần tử hữu hạn (`np.isfinite`), và nằm trong `[-1.0, 1.0]`.
- `interface/robot_interface.py`: ABC đúng chữ ký Mục 3.2.
- `interface/sim_backend.py`: Stub `SimRobotBackend` quản lý RNG nội bộ (`np.random.default_rng(seed)`), `_estop_active: bool`, cập nhật trạng thái bản thể bằng bước cuối của `ActionChunk` qua `ActionSpace.denormalize()` nếu không bị E-stop và không bị khóa phản xạ mép bàn.
- `interface/real_backend.py`: Skeleton giữ `self._spec = spec`, gọi `chunk.validate(self._spec)` trước khi raise `NotImplementedError`.
- `docs/robot_interface.md`: tài liệu hợp đồng `RobotInterface`, quy ước hệ tọa độ (phải-trước-lên), ánh xạ `ActionSpace`, thứ tự 4 cảm biến ToF (`FL, FR, RL, RR`), schema dataset LeRobot dùng chung cho sim & thật, và nguyên tắc ưu tiên phản xạ.

- [ ] **Step 4: Chạy test và ruff xác nhận pass**

Run: `uv run pytest tests/test_robot_interface.py -v && uv run ruff check interface/ tests/test_robot_interface.py`
Expected: `6 passed`, ruff 0 lỗi.

- [ ] **Step 5: Commit**

```bash
git add interface/types.py interface/robot_interface.py interface/sim_backend.py interface/real_backend.py docs/robot_interface.md tests/test_robot_interface.py
git commit -m "feat: add RobotInterface, schemas, stub SimRobotBackend, and boundary tests"
```

---

### Task 4: Đặc tả giao thức PC ↔ MCU, Codec gói tin và Watchdog `300` ms (Mục 0.5)

**Files:**
- Create: `interface/protocol.py`
- Create: `docs/protocol.md`
- Test: `tests/test_protocol.py`

**Interfaces:**
- Consumes: `interface.spec.RobotSpec`, `interface.types.ActionChunk`.
- Produces (trong `interface/protocol.py`):
  - `PROTOCOL_VERSION: int = 1`
  - `ActionChunkPacket(seq: int, timestamp_ms: int, hz: float, actions: np.ndarray)`
  - `TelemetryPacket(seq: int, timestamp_ms: int, neck_angles_deg: tuple[float, float], wheel_velocities_rad_s: tuple[float, float], edge_distances_m: tuple[float, float, float, float], reflex_flags: int, battery_mv: int)`
  - `EmergencyStopPacket(seq: int, timestamp_ms: int, reason: str)`
  - `encode_action_chunk(packet: ActionChunkPacket) -> bytes` & `decode_action_chunk(data: bytes) -> ActionChunkPacket` (framing nhị phân nhỏ gọn gồm magic `b"MD"`, version, msg_type, seq, timestamp_ms, hz, chunk_len, payload float32 LE và `zlib.crc32` 4 byte ở cuối để khớp hoàn toàn với firmware C++ trên ESP32-S3)
  - `encode_telemetry(packet: TelemetryPacket) -> bytes` & `decode_telemetry(data: bytes) -> TelemetryPacket`
  - `class CommWatchdog(timeout_ms: int)`: `feed(now_ms: int) -> None`, `is_timed_out(now_ms: int) -> bool`, `time_since_last_ms(now_ms: int) -> int`

- [ ] **Step 1: Viết các test thất bại trong `tests/test_protocol.py`**

```python
import numpy as np
import pytest
from interface.protocol import (
    ActionChunkPacket,
    CommWatchdog,
    ProtocolError,
    TelemetryPacket,
    decode_action_chunk,
    decode_telemetry,
    encode_action_chunk,
    encode_telemetry,
)

def test_action_chunk_packet_roundtrip():
    actions = np.linspace(-0.8, 0.8, 40, dtype=np.float32).reshape(10, 4)
    pkt = ActionChunkPacket(seq=12, timestamp_ms=123456, hz=15.0, actions=actions)
    raw = encode_action_chunk(pkt)
    decoded = decode_action_chunk(raw)
    assert decoded.seq == 12
    assert decoded.timestamp_ms == 123456
    assert decoded.hz == pytest.approx(15.0)
    assert np.allclose(decoded.actions, actions)

def test_telemetry_packet_roundtrip():
    pkt = TelemetryPacket(
        seq=99,
        timestamp_ms=5000,
        neck_angles_deg=(10.0, -5.0),
        wheel_velocities_rad_s=(2.5, 2.5),
        edge_distances_m=(0.02, 0.02, 0.021, 0.019),
        reflex_flags=0,
        battery_mv=7800,
    )
    decoded = decode_telemetry(encode_telemetry(pkt))
    assert decoded.seq == 99
    assert decoded.battery_mv == 7800
    assert decoded.edge_distances_m == pytest.approx(pkt.edge_distances_m, rel=1e-4)

def test_protocol_rejects_corrupted_packet():
    actions = np.zeros((5, 4), dtype=np.float32)
    raw = bytearray(encode_action_chunk(ActionChunkPacket(seq=1, timestamp_ms=10, hz=15.0, actions=actions)))
    # Lật 1 bit trong payload -> phải lỗi CRC
    raw[-6] ^= 0xFF
    with pytest.raises(ProtocolError):
        decode_action_chunk(bytes(raw))
    # Cắt cụt gói -> phải lỗi độ dài
    with pytest.raises(ProtocolError):
        decode_action_chunk(bytes(raw[:8]))

def test_watchdog_triggers_stop_after_comm_timeout():
    wd = CommWatchdog(timeout_ms=300)
    assert wd.is_timed_out(now_ms=0) is True  # chưa nhận gói nào -> an toàn là dừng
    wd.feed(now_ms=1000)
    assert wd.is_timed_out(now_ms=1299) is False
    assert wd.is_timed_out(now_ms=1300) is False
    assert wd.is_timed_out(now_ms=1301) is True
```

- [ ] **Step 2: Chạy test xác nhận thất bại**

Run: `uv run pytest tests/test_protocol.py -v`
Expected: FAIL với `ModuleNotFoundError: No module named 'interface.protocol'`.

- [ ] **Step 3: Triển khai `interface/protocol.py` và viết `docs/protocol.md`**

- Trong `interface/protocol.py`: dùng `struct` định dạng little-endian (`<`), kiểm tra magic header `b"MD"`, version `1`, `msg_type` (`0x01` action chunk, `0x02` telemetry, `0x03` E-stop), kiểm tra `zlib.crc32` trước khi giải mã payload, validate `actions.shape == (T, 4)` và `1 <= T <= 50`. Raise `ProtocolError(ValueError)` khi sai header, sai version, sai độ dài hoặc sai CRC.
- Trong `docs/protocol.md`: mô tả kiến trúc kênh truyền (WebSocket nhị phân trên TCP cho lệnh action chunk + E-stop đáng tin cậy; UDP/WebSocket binary stream cho khung hình MJPEG 15 fps + telemetry 50 Hz), bảng layout byte chi tiết (giúp viết struct C++ tương ứng ở GĐ5 không bị lệch alignment), cơ chế hàng đợi chunk trên ESP32-S3, và cơ chế watchdog 300 ms tự dừng an toàn.

- [ ] **Step 4: Chạy test và ruff xác nhận pass**

Run: `uv run pytest tests/test_protocol.py -v && uv run ruff check interface/protocol.py tests/test_protocol.py`
Expected: `4 passed`, ruff 0 lỗi.

- [ ] **Step 5: Commit**

```bash
git add interface/protocol.py docs/protocol.md tests/test_protocol.py
git commit -m "feat: add PC-MCU binary protocol codec, CommWatchdog, and spec"
```

---

### Task 5: Định nghĩa Task/Metric, Config Randomization, Bộ test đóng băng & Episode JSONL Logger (Mục 0.6, 3.3, 3.4)

**Files:**
- Create: `configs/randomization/none.yaml`, `configs/randomization/light.yaml`, `configs/randomization/full.yaml`
- Create: `configs/tasks/tasks.yaml`, `configs/tasks/test_real.yaml`
- Create: `scripts/generate_frozen_tests.py`
- Create (sinh bởi script): `configs/tasks/test_seen.json`, `configs/tasks/test_unseen.json`, `configs/tasks/checksums.json`
- Create: `interface/experiment_log.py`
- Test: `tests/test_tasks_and_configs.py`

**Interfaces:**
- Consumes: `pydantic`, `pyyaml`.
- Produces (trong `interface/experiment_log.py`):
  - `class FailureReason(str, Enum)`: `TIMEOUT = "timeout"`, `FELL_OFF = "fell_off"`, `LOST_TARGET = "lost_target"`, `COLLISION = "collision"`, `OTHER = "other"`
  - `class EpisodeRecord(BaseModel)`: `episode_id: str`, `task: Literal["approach", "push_to", "look_at"]`, `split: Literal["train", "test_seen", "test_unseen", "test_real"]`, `seed: int`, `git_commit: str`, `config_hash: str`, `start_pose: dict[str, float]`, `object_id: str`, `lighting: str`, `success: bool`, `duration_s: float`, `reflex_triggers: int`, `failure_reason: FailureReason | None = None`, `extra_metrics: dict[str, float] = {}`
    - Validator: khi `success is False`, bắt buộc `failure_reason is not None`; khi `success is True`, `failure_reason is None`; `git_commit` và `config_hash` không được rỗng (Quy tắc 5).
  - `class EpisodeLogger(path: Path | str)`: `log(record: EpisodeRecord) -> None`, `read_all() -> list[EpisodeRecord]`
  - `compute_file_sha256(path: Path | str) -> str`

- [ ] **Step 1: Viết các test thất bại trong `tests/test_tasks_and_configs.py`**

```python
import json
from pathlib import Path
import pytest
import yaml
from interface.experiment_log import EpisodeLogger, EpisodeRecord, FailureReason, compute_file_sha256

ROOT = Path(__file__).resolve().parent.parent

def test_randomization_configs_exist_and_have_expected_sections():
    expected_keys = {"camera", "lighting", "textures", "physics", "actuation", "latency_ms", "sensors"}
    for name in ("none.yaml", "light.yaml", "full.yaml"):
        cfg = yaml.safe_load((ROOT / "configs" / "randomization" / name).read_text(encoding="utf-8"))
        assert expected_keys.issubset(cfg.keys()), f"{name} missing keys"
    full = yaml.safe_load((ROOT / "configs" / "randomization" / "full.yaml").read_text(encoding="utf-8"))
    assert full["latency_ms"] == [50, 150]
    assert full["physics"]["wheel_friction"] == [0.6, 1.4]

def test_tasks_yaml_matches_spec_thresholds():
    tasks = yaml.safe_load((ROOT / "configs" / "tasks" / "tasks.yaml").read_text(encoding="utf-8"))
    assert tasks["tasks"]["approach"]["success"]["max_distance_m"] == pytest.approx(0.08)
    assert tasks["tasks"]["approach"]["success"]["max_heading_err_deg"] == pytest.approx(20.0)
    assert tasks["tasks"]["approach"]["timeout_s"] == pytest.approx(20.0)
    assert tasks["tasks"]["push_to"]["success"]["goal_radius_m"] == pytest.approx(0.04)
    assert tasks["tasks"]["push_to"]["timeout_s"] == pytest.approx(40.0)
    assert tasks["tasks"]["look_at"]["success"]["center_tolerance_ratio"] == pytest.approx(0.10)
    assert set(tasks["failure_reasons"]) == {"timeout", "fell_off", "lost_target", "collision", "other"}

def test_frozen_test_sets_checksum_and_disjointness():
    tasks_dir = ROOT / "configs" / "tasks"
    seen = json.loads((tasks_dir / "test_seen.json").read_text(encoding="utf-8"))
    unseen = json.loads((tasks_dir / "test_unseen.json").read_text(encoding="utf-8"))
    real = yaml.safe_load((tasks_dir / "test_real.yaml").read_text(encoding="utf-8"))
    checksums = json.loads((tasks_dir / "checksums.json").read_text(encoding="utf-8"))

    assert len(seen["scenarios"]) == 200
    assert len(unseen["scenarios"]) == 200
    assert len(real["scenarios"]) == 30
    seen_seeds = {s["seed"] for s in seen["scenarios"]}
    unseen_seeds = {s["seed"] for s in unseen["scenarios"]}
    assert len(seen_seeds) == 200 and len(unseen_seeds) == 200
    assert seen_seeds.isdisjoint(unseen_seeds)
    assert compute_file_sha256(tasks_dir / "test_seen.json") == checksums["test_seen.json"]
    assert compute_file_sha256(tasks_dir / "test_unseen.json") == checksums["test_unseen.json"]

def test_episode_logger_requires_reproducibility_fields(tmp_path: Path):
    log_path = tmp_path / "episodes.jsonl"
    logger = EpisodeLogger(log_path)
    rec = EpisodeRecord(
        episode_id="ep_001",
        task="approach",
        split="test_seen",
        seed=1001,
        git_commit="abc1234",
        config_hash="deadbeef",
        start_pose={"x": 0.0, "y": 0.0, "yaw_deg": 0.0},
        object_id="mug_red",
        lighting="neutral_5000k",
        success=False,
        duration_s=20.0,
        reflex_triggers=2,
        failure_reason=FailureReason.TIMEOUT,
    )
    logger.log(rec)
    loaded = logger.read_all()
    assert len(loaded) == 1 and loaded[0] == rec

    # Thiếu failure_reason khi thất bại -> lỗi
    with pytest.raises(ValueError):
        EpisodeRecord(**{**rec.model_dump(), "failure_reason": None})
    # Rỗng config_hash -> lỗi (Quy tắc 5)
    with pytest.raises(ValueError):
        EpisodeRecord(**{**rec.model_dump(), "config_hash": ""})
```

- [ ] **Step 2: Chạy test xác nhận thất bại**

Run: `uv run pytest tests/test_tasks_and_configs.py -v`
Expected: FAIL với `ModuleNotFoundError: No module named 'interface.experiment_log'`.

- [ ] **Step 3: Tạo randomization YAML, `tasks.yaml`, `test_real.yaml`, `interface/experiment_log.py` và chạy `scripts/generate_frozen_tests.py`**

- `configs/randomization/full.yaml`: copy chính xác từng dải số ở Mục 3.4 của `PROJECT_PLAN.md`; `none.yaml` đặt toàn bộ biên về giá trị mặc định cố định (`[0.0, 0.0]`, `[1.0, 1.0]`, `default`, `latency_ms: [0, 0]`); `light.yaml` đặt dải hẹp ~30–40% của `full.yaml`.
- `configs/tasks/tasks.yaml`: khóa chính xác định nghĩa thành công, metric chính/phụ và 5 `failure_reasons` theo Mục 3.3.
- `scripts/generate_frozen_tests.py`: sinh xác định (từ master seed cố định `20260001` cho `test_seen`, `20260002` cho `test_unseen`) 200 tình huống `test_seen` (seed `10000..10199`, vật/ánh sáng/texture trong phân phối huấn luyện) và 200 tình huống `test_unseen` (seed `20000..20199`, vật/ánh sáng/texture/vị trí ngoài phân phối), ghi `checksums.json`, hỗ trợ cờ `--verify` trả về exit code 0 nếu khớp checksum và exit code 1 nếu lệch.
- `configs/tasks/test_real.yaml`: định nghĩa 30 tình huống thật (lưới tọa độ đánh dấu bằng băng dính trên mặt bàn 80×60 cm cho cả `approach` và `push_to`, kèm mã vật và mức ánh sáng).
- `interface/experiment_log.py`: triển khai `FailureReason`, `EpisodeRecord`, `EpisodeLogger` (append JSONL từng dòng có flush) và `compute_file_sha256()`.

- [ ] **Step 4: Sinh bộ test đóng băng, verify checksum và chạy test**

Run:
```bash
uv run python scripts/generate_frozen_tests.py
uv run python scripts/generate_frozen_tests.py --verify
uv run pytest tests/test_tasks_and_configs.py -v
uv run ruff check interface/experiment_log.py scripts/generate_frozen_tests.py tests/test_tasks_and_configs.py
```
Expected: verify báo OK, `4 passed`, ruff 0 lỗi.

- [ ] **Step 5: Commit**

```bash
git add configs/randomization configs/tasks scripts/generate_frozen_tests.py interface/experiment_log.py tests/test_tasks_and_configs.py
git commit -m "feat: freeze task metrics, randomization presets, test sets, and episode logger"
```

---

### Task 6: BOM sơ bộ kèm kích thước thật, Bộ tính ngân sách thể tích/khối lượng và Sơ đồ khối (Mục 0.3, 8.3)

**Files:**
- Create: `cad/bom.yaml`
- Create: `cad/budget.py`
- Create: `docs/architecture_block_diagram.md`
- Test: `tests/test_bom_budget.py`

**Interfaces:**
- Consumes: `interface.spec.RobotSpec`, `interface.spec.load_robot_spec`.
- Produces (trong `cad/budget.py`):
  - `BomItem(id: str, name: str, category: str, qty: int, dims_mm: tuple[float, float, float], mass_g: float, voltage_v: float, max_current_ma: float, unit_price_usd: float, internal: bool)`
  - `BudgetReport(scale: float, internal_volume_cm3: float, components_volume_cm3: float, packing_ratio: float, passes_volume_limit: bool, components_mass_g: float, estimated_shell_mass_g: float, total_mass_g: float, total_price_usd: float, peak_current_ma: float)`
  - `load_bom(path: Path | str = "cad/bom.yaml") -> list[BomItem]`
  - `evaluate_budget(spec: RobotSpec, items: list[BomItem], scale: float, max_packing_ratio: float = 0.75) -> BudgetReport`
  - `recommend_scale(spec: RobotSpec, items: list[BomItem]) -> float` (trả về `1.0` nếu packing ratio ≤ 0.75 ở scale 1.0, ngược lại trả về `1.3`)

- [ ] **Step 1: Viết các test thất bại trong `tests/test_bom_budget.py`**

```python
from pathlib import Path
import pytest
from cad.budget import evaluate_budget, load_bom, recommend_scale
from interface.spec import load_robot_spec

ROOT = Path(__file__).resolve().parent.parent

REQUIRED_CATEGORIES = {"motor", "battery", "driver", "mcu", "camera", "tof", "display", "audio", "servo", "power"}

def test_bom_covers_all_required_hardware_subsystems():
    items = load_bom(ROOT / "cad" / "bom.yaml")
    categories = {item.category for item in items}
    assert REQUIRED_CATEGORIES.issubset(categories)
    for item in items:
        assert item.qty >= 1
        assert all(d > 0 for d in item.dims_mm)
        assert item.mass_g > 0

def test_volume_and_mass_budget_consistency():
    spec = load_robot_spec(ROOT / "robot_spec.yaml")
    items = load_bom(ROOT / "cad" / "bom.yaml")
    r10 = evaluate_budget(spec, items, scale=1.0)
    r13 = evaluate_budget(spec, items, scale=1.3)
    assert r13.internal_volume_cm3 > r10.internal_volume_cm3 * 2.0
    assert r13.packing_ratio < r10.packing_ratio
    assert r13.passes_volume_limit is True
    rec = recommend_scale(spec, items)
    assert rec in (1.0, 1.3)
    if not r10.passes_volume_limit:
        assert rec == pytest.approx(1.3)
```

- [ ] **Step 2: Chạy test xác nhận thất bại**

Run: `uv run pytest tests/test_bom_budget.py -v`
Expected: FAIL với `ModuleNotFoundError: No module named 'cad.budget'`.

- [ ] **Step 3: Lập `cad/bom.yaml`, triển khai `cad/budget.py` và viết `docs/architecture_block_diagram.md`**

- `cad/bom.yaml`: liệt kê đầy đủ linh kiện với kích thước & khối lượng thực tế từ datasheet (4× N20 + bánh 28 mm, pin LiPo 2S 1000–1200 mAh, 2× TB6612FNG/DRV8833, ESP32-S3-CAM/WROOM + OV2640, 4× VL53L0X + dây/hub XSHUT, màn IPS 1.54"/1.69" SPI, loa 28 mm + MAX98357A, mic INMP441, 2× servo cổ MG90S/SG90 + 2× servo tay SG90, 2× mạch buck 5V 3A riêng cho servo/motor + logic, tụ 1000 µF, công tắc nguồn, mạch sạc 2S USB-C). Đánh dấu `internal: true/false` (ví dụ bánh xe và tay mini ở ngoài thân).
- `cad/budget.py`: tính thể tích lòng thân trừ bề dày thành (`wall_thickness_m`), trừ khe chứa bánh xe nếu nằm trong hốc, cộng thêm 15% hệ số dây dẫn/đầu nối, tính `packing_ratio = components_volume_cm3 / internal_volume_cm3`, ước lượng khối lượng vỏ in 3D PLA theo diện tích mặt ngoài × độ dày × mật độ PLA `1.24 g/cm³`, xuất bảng Markdown khi chạy trực tiếp `uv run python cad/budget.py`.
- Cập nhật `robot_spec.yaml` nếu `mass_kg` thực tế từ BOM chênh lệch lớn so với ước lượng 0.35 kg ban đầu (giữ đồng bộ một nguồn sự thật!).
- `docs/architecture_block_diagram.md`: sơ đồ khối Mermaid (`flowchart LR`) thể hiện đầy đủ: Khối nguồn (LiPo 2S → Buck Motor/Servo + Buck 5V/3.3V Logic + Tụ lọc), Khối MCU ESP32-S3 (hàng đợi chunk 50 Hz, phản xạ cứng C++, 4 ToF, camera, màn hình, motor/servo), Khối truyền thông Wi-Fi (PC↔MCU), Khối PC (`RobotInterface` ↔ `SimRobotBackend`/`RealRobotBackend`, Policy ACT, Expert/Classic, Voice/VLM Brain, Three.js Studio).

- [ ] **Step 4: Chạy bộ tính ngân sách, kiểm tra kết quả scale 1.0 vs 1.3 và chạy test**

Run:
```bash
uv run python cad/budget.py
uv run pytest tests/test_bom_budget.py -v
uv run ruff check cad/budget.py tests/test_bom_budget.py
```
Expected: In ra bảng thể tích/khối lượng cho scale `1.0` và `1.3` kèm khuyến nghị scale rõ ràng; `2 passed`; ruff 0 lỗi.

- [ ] **Step 5: Commit**

```bash
git add cad/bom.yaml cad/budget.py docs/architecture_block_diagram.md robot_spec.yaml tests/test_bom_budget.py
git commit -m "feat: add preliminary BOM, volume/mass budget calculator, and block diagram"
```

---

### Task 7: Nhật ký quyết định `docs/decisions.md` và Báo cáo xác nhận DoD Giai đoạn 0 (`experiments/phase0_report.md`) (Mục 0.7, 7, 8.4)

**Files:**
- Create: `docs/decisions.md`
- Create: `experiments/phase0_report.md`

**Interfaces:**
- Consumes: Kết quả thực tế từ Task 1–6 (phiên bản thư viện, bảng ngân sách thể tích/khối lượng từ `cad/budget.py`, SHA-256 từ `configs/tasks/checksums.json`, kết quả `pytest` và `ruff`).
- Produces: Hồ sơ quyết định kiến trúc (ADR-001..006) và báo cáo cổng DoD GĐ0 mở khóa cho GĐ1.

- [ ] **Step 1: Viết `docs/decisions.md` với 6 quyết định nền tảng (ADR-001 đến ADR-006)**

Mỗi mục gồm đúng 4 trường theo Quy tắc 9 (`Ngày`, `Quyết định`, `Lý do`, `Phương án đã bỏ`):
- **ADR-001 (Môi trường Python & tách tính toán Local ↔ Server):** `uv` + Python 3.12 (`uv.lock`), tách phụ thuộc nhẹ trên máy cá nhân (`dev` + sim/inference) và nhóm `[train]` (`torch` + `lerobot`) chạy headless (`MUJOCO_GL=egl`) trên server GPU từ xa; đồng bộ dataset/checkpoint bằng chuẩn LeRobot.
- **ADR-002 (Camera đầu — Mục 0.7):** Phân tích OV2640 qua ESP32-S3 (nhẹ, rẻ, MJPEG 640×480 @ 15–25 fps, ảnh yếu cần DR mạnh và huấn luyện độ phân giải 96/128/224) so với OV5640 / Raspberry Pi Zero 2W + Pi Camera (ảnh tốt hơn nhưng tăng thể tích, công suất và độ phức tạp khởi động). Chốt phương án kèm điều kiện đổi nếu kết quả ảnh quá kém ở GĐ5.
- **ADR-003 (Phân chia tính toán MCU ↔ PC ↔ Server):** ESP32-S3 đảm nhiệm vòng 50 Hz, nội suy chunk và phản xạ cứng C++; máy cá nhân đảm nhiệm inference policy 15 Hz (< 1 GB VRAM) + Voice/VLM + Studio + teleop; server GPU từ xa đảm nhiệm sinh dataset số lượng lớn và huấn luyện/fine-tune model.
- **ADR-004 (Giao thức PC ↔ MCU):** WebSocket nhị phân trên TCP cho action chunk/E-stop (kèm CRC32) + stream MJPEG/telemetry + watchdog `300` ms.
- **ADR-005 (Scale của Reference Build):** Ghi trực tiếp số liệu `%` thể tích từ `uv run python cad/budget.py` ở Task 6; chốt giữ `scale: 1.0` hay chọn `scale: 1.3` cho reference build.
- **ADR-006 (Hợp đồng `RobotInterface` & Schema LeRobot):** 4-dim normalized policy action (loại bỏ tay mini ở v1), 8-dim proprioception + ảnh đầu `(224, 224, 3)` (hỗ trợ ablation 96/128/224).

- [ ] **Step 2: Chạy toàn bộ bộ kiểm thử & xác minh cổng DoD GĐ0**

Run:
```bash
uv run ruff check .
uv run pytest -v
uv run python cad/budget.py
uv run python scripts/generate_frozen_tests.py --verify
```
Expected: Tất cả test PASS, `ruff` 0 lỗi, `checksums.json` hợp lệ, bảng ngân sách hợp lệ.

- [ ] **Step 3: Viết `experiments/phase0_report.md` theo đúng mẫu 6 mục ở Mục 7 của `PROJECT_PLAN.md`**

Bao gồm:
1. **Việc đã làm** (đối chiếu 0.1–0.7).
2. **Kết quả đo** (bảng tổng hợp so với DoD GĐ0: trạng thái pytest/ruff, packing ratio thể tích, tổng khối lượng BOM, checksum `test_seen`/`test_unseen`, trạng thái cài đặt `mujoco`/`gymnasium`/`torch`/`lerobot`).
3. **Vấn đề gặp phải** và cách xử lý (ví dụ Python 3.14 → 3.12, giới hạn 6 GB VRAM, thể tích scale 1.0 vs 1.3).
4. **Quyết định đã đưa ra** (liên kết tới ADR-001..006 trong `docs/decisions.md`).
5. **Rủi ro mới / thay đổi kế hoạch** (nếu có).
6. **Xác nhận DoD:** Đạt / Không đạt và căn cứ.

- [ ] **Step 4: Commit cuối Giai đoạn 0**

```bash
git add docs/decisions.md experiments/phase0_report.md
git commit -m "docs: record Phase 0 ADRs and DoD gate report"
```
