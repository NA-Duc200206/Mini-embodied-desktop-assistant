# Báo cáo kết thúc Giai đoạn 0 — Nền móng (`experiments/phase0_report.md`)

> Báo cáo cổng DoD theo Mục 7 của [`docs/PROJECT_PLAN.md`](../docs/PROJECT_PLAN.md).

## 1. Việc đã làm (đối chiếu checklist GĐ0)

- [x] **0.1 Khởi tạo repo, môi trường & CI:** Đã khởi tạo Git, cấu trúc thư mục đầy đủ theo Mục 2, di chuyển đặc tả sang `docs/PROJECT_PLAN.md`, ghim Python `3.12` qua `uv` + `pyproject.toml` + `uv.lock` (tách lõi nhẹ trên máy cá nhân và nhóm `[train]` cho server GPU), cấu hình `.github/workflows/ci.yml` chạy `ruff`, kiểm tra checksum bộ test đóng băng và `pytest`.
- [x] **0.2 `robot_spec.yaml`:** Hoàn thiện `robot_spec.yaml` cùng bộ kiểm chứng Pydantic `interface/spec.py` hỗ trợ scale hình học/tọa độ 4 ToF nhất quán và cấm bật tay mini trong policy v1.
- [x] **0.3 BOM sơ bộ, ngân sách thể tích/khối lượng & sơ đồ khối:** Lập `cad/bom.yaml` (16 hạng mục linh kiện kèm kích thước/khối lượng/dòng thực tế), `cad/budget.py`, và sơ đồ khối phần mềm + nguồn chống brownout tại `docs/architecture_block_diagram.md`.
- [x] **0.4 `RobotInterface` & stub `SimRobotBackend`:** Triển khai `interface/types.py`, `interface/robot_interface.py`, stub `interface/sim_backend.py` (xác định theo seed, khóa E-stop, phản xạ mép bàn), skeleton `interface/real_backend.py`, tài liệu `docs/robot_interface.md`, và test AST thực thi Quy tắc 3.
- [x] **0.5 Giao thức PC ↔ MCU:** Thiết kế và triển khai codec nhị phân little-endian có CRC32 + `CommWatchdog` `300` ms tại `interface/protocol.py` và đặc tả `docs/protocol.md`.
- [x] **0.6 Task, metric, randomization & bộ test đóng băng:** Tạo `configs/randomization/{none,light,full}.yaml`, `configs/tasks/tasks.yaml`, sinh và đóng băng 200 `test_seen.json` + 200 `test_unseen.json` kèm SHA-256 (`checksums.json`), 30 tình huống `test_real.yaml`, và `interface/experiment_log.py` (JSONL bắt buộc `seed`/`git_commit`/`config_hash`).
- [x] **0.7 Lựa chọn camera & nhật ký quyết định:** Hoàn thiện `docs/decisions.md` với 6 ADR nền tảng (ADR-001 đến ADR-006).

## 2. Kết quả đo (so với DoD GĐ0)

| Hạng mục DoD | Yêu cầu | Kết quả thực tế | Trạng thái |
|--------------|---------|-----------------|------------|
| `robot_spec.yaml` + validator | Nguồn sự thật duy nhất, đầy đủ khớp/cảm biến/giới hạn | `robot_spec.yaml` + `interface/spec.py` pass 3/3 test (kể cả scale 1.0↔1.3) | **Đạt** |
| BOM + ngân sách thể tích | ≤ 75% thể tích khả dụng ở scale 1.0 (hoặc chốt 1.3) | `50.3%` @ 1.0x (`183.1 / 364.2 cm³`, `476.2 g`, `$85.50`, đỉnh `27.77 W`, tách 4 rail nguồn); `21.9%` @ 1.3x (`619.5 g`) | **Đạt** |
| Sơ đồ khối | Sơ đồ hệ thống + nguồn | `docs/architecture_block_diagram.md` (phần mềm 3 tầng + mạch nguồn 4 buck chống brownout) | **Đạt** |
| `RobotInterface` & stub sim | Đúng chữ ký Mục 3.2, có schema LeRobot, test ranh giới | `docs/robot_interface.md` + 8/8 test pass (gồm AST boundary check) | **Đạt** |
| Giao thức PC ↔ MCU | Action chunk + timeout 300 ms | `interface/protocol.py` + `docs/protocol.md` + 6/6 test pass (CRC32 + watchdog fail-safe) | **Đạt** |
| Task/metric/test set đóng băng | 200 `test_seen`, 200 `test_unseen`, 30 `test_real`, seed/hash khóa | `test_seen`: `be31ac36...`, `test_unseen`: `18c48967...`, khoảng cách tối thiểu robot–vật ≥ 14 cm & vật–đích ≥ 12 cm, OOD yaw/vị trí/vật/texture/ánh sáng, `--verify` OK | **Đạt** |
| Môi trường & CI | `pyproject.toml`/`uv.lock`, pytest + lint xanh | `uv.lock` (163 gói gồm `mujoco==3.17.0`, `gymnasium==1.4.0`, `torch==2.15.0`, `lerobot==0.7.0`), `ruff` 0 lỗi, `pytest` 27/27 pass | **Đạt** |

## 3. Vấn đề gặp phải và cách xử lý

1. **Python hệ thống 3.14 không tương thích wheel ML:** Chốt Python `3.12` qua `.python-version` và `uv` (tận dụng `cpython-3.12.15` có sẵn).
2. **Nhu cầu train trên server GPU thay vì laptop:** Tách phụ thuộc huấn luyện nặng (`torch`, `lerobot`) sang extra `[train]` trong `pyproject.toml`; `uv.lock` vẫn khóa đầy đủ phiên bản cho server còn laptop chỉ cần `uv sync --extra dev`.
3. **Sai lệch ước lượng khối lượng ban đầu (`0.35 kg` vs BOM `0.476 kg`) & quá tải nhánh nguồn 5V/3.3V:** Tách thành 4 nhánh nguồn độc lập (Buck 6V 3A motor, Buck 5V 3A servo, Buck 5V 3A logic/audio, Buck 3.3V 1.5A riêng bỏ qua LDO board) và cập nhật `body.mass_kg: 0.48` (tổng khối lượng lắp hoàn chỉnh) trong `robot_spec.yaml`.
4. **Diễn đạt ngưỡng ToF mép bàn:** Chuẩn hóa quy ước vật lý trong `docs/robot_interface.md` và `SimRobotBackend`: cảm biến ToF hướng xuống vượt ngưỡng `> 0.04 m` (hẫng khỏi mặt bàn) sẽ kích hoạt phản xạ khóa bánh tương ứng.
5. **Rà soát độc lập cuối nhánh (`code-reviewer`):** Phát hiện và khắc phục triệt để tình huống `push_to` sinh vật nằm sẵn trong vùng đích ở bản sinh đầu, bổ sung kiểm tra đối xứng ở codec/watchdog/`Observation`/`ActionChunk`/`EpisodeRecord` và khóa đầy đủ key trong `checksums.json`.

## 4. Quyết định đã đưa ra

Xem chi tiết tại [`docs/decisions.md`](../docs/decisions.md):
- **ADR-001:** Python 3.12 (`uv`) & tách máy cá nhân ↔ server GPU.
- **ADR-002:** Camera đầu OV2640 trên ESP32-S3 (dự phòng Pi Zero 2W + Pi Cam).
- **ADR-003:** Phân chia tính toán 3 tầng MCU / PC / Server.
- **ADR-004:** Giao thức nhị phân CRC32 qua WebSocket + luồng MJPEG tách riêng + watchdog 300 ms.
- **ADR-005:** Giữ `scale: 1.0` (`mass_kg: 0.48`) cho GĐ1–4, dự phòng `scale: 1.3` nếu CAD 1D ở GĐ5 chật chiều ngang `62 mm`.
- **ADR-006:** Hợp đồng `RobotInterface` 4-dim policy action + 8-dim proprioception + schema LeRobot.

## 5. Rủi ro mới / thay đổi kế hoạch

- **Rủi ro chiều ngang 1D ở `scale: 1.0`:** Dù thể tích 3D chỉ chiếm `50.3%`, lòng ngang `62 mm` chứa 2 motor N20 đối trục (`48 mm`) cộng 4 mạch buck & 3 tụ 1000 µF khá chật — cần kiểm chứng lắp ghép sớm khi dựng CAD GĐ5 (có sẵn đường lui `scale: 1.3`).
- **Tối ưu quy trình GĐ2–3 trên server:** Do training thực hiện trên server GPU, GĐ1 cần đảm bảo MuJoCo render offscreen hoạt động ổn định với `MUJOCO_GL=egl` ngay từ đầu để GĐ2 sinh dataset trực tiếp trên server, đồng thời xác minh tên chiều ảnh `"channel"` vs `"channels"` trên `lerobot==0.7.0` khi cài `[train]` lần đầu trên server.

## 6. Xác nhận DoD

- **Trạng thái:** **ĐẠT (PASS)** — toàn bộ 7 hạng mục 0.1–0.7 và toàn bộ tiêu chí DoD GĐ0 đều có hiện vật và bằng chứng kiểm thử xanh (`ruff`: 0 lỗi, `pytest`: 27/27 pass, `generate_frozen_tests.py --verify`: OK).
- **Đủ điều kiện mở khóa:** Giai đoạn 1 (Môi trường mô phỏng MuJoCo) và Giai đoạn 4 (Bộ não trợ lý chạy song song trên stub).
