# Đặc tả `RobotInterface` và Schema Dataset LeRobot

Tài liệu này khóa hợp đồng phần mềm giữa lớp điều khiển cấp cao (`brain/`, `motion/learned/`, `motion/classic/`) và lớp thực thi vật lý (`SimRobotBackend` / `RealRobotBackend`).

## 1. Nguyên tắc ranh giới (Quy tắc 3 & 4)

- Mọi tương tác với robot **phải** đi qua `interface.robot_interface.RobotInterface`.
- `brain/` và `motion/learned/` **bị cấm** import trực tiếp `mujoco`, `serial`, hoặc `socket` (được kiểm tra tự động bằng test AST trong `tests/test_robot_interface.py`).
- **Lớp phản xạ an toàn luôn có ưu tiên cao nhất** trên cả sim và firmware ESP32-S3:
  - `emergency_stop()` chốt trạng thái dừng (`wheel_velocities = 0`) cho tới khi gọi `reset()`.
  - Cảm biến mép bàn `edge_tof` hướng xuống đặt ở 4 góc đáy theo thứ tự **`[FL, FR, RL, RR]`**:
    - Mặt bàn an toàn ngay dưới cảm biến: `edge_distances_m[i] <= edge_threshold_m` (`0.04` m).
    - Phát hiện mép bàn / hẫng: `edge_distances_m[i] > edge_threshold_m` (hoặc cảm biến dropout/lỗi → xử lý fail-safe).
    - Nếu `FL` hoặc `FR` vượt ngưỡng → khóa toàn bộ vận tốc bánh tiến (`> 0`). Nếu `RL` hoặc `RR` vượt ngưỡng → khóa vận tốc bánh lùi (`< 0`).

## 2. Hệ tọa độ & quy ước dấu

- Hệ tọa độ thân robot chuẩn **REP-103** (`+X` hướng ra phía trước, `+Y` sang trái, `+Z` hướng lên).
- `wheel_left`, `wheel_right`: vận tốc góc dương (`rad/s`) làm robot tiến theo `+X`.
- `neck_pan`: góc dương (`deg`) quay đầu sang trái (`+Z` theo quy tắc bàn tay phải), phạm vi `[-90, 90]`.
- `neck_tilt`: góc dương (`deg`) ngẩng đầu lên, phạm vi `[-30, 45]`.

## 3. Schema Quan sát (`Observation`) & Hành động (`ActionChunk`)

| Trường | Shape | Dtype | Ý nghĩa | Đưa vào Policy v1? |
|--------|-------|-------|---------|--------------------|
| `image` | `(H, W, 3)` | `uint8` | Ảnh RGB camera đầu (`224×224` mặc định; hỗ trợ `96`/`128` trong ablation) | **Có** |
| `neck_angles_deg` | `(2,)` | `float32` | `[neck_pan, neck_tilt]` | **Có** (`observation.state[0:2]`) |
| `wheel_velocities_rad_s` | `(2,)` | `float32` | `[wheel_left, wheel_right]` | **Có** (`observation.state[2:4]`) |
| `edge_distances_m` | `(4,)` | `float32` | `[FL, FR, RL, RR]` | **Có** (`observation.state[4:8]`) |
| `arm_angles_deg` | `(2,)` | `float32` | `[arm_shoulder, arm_elbow]` (chỉ dùng cử chỉ kịch bản) | **Không** (Quy tắc 10) |
| `imu` *(tùy chọn)* | `(6,)` | `float32` | `[ax, ay, az, gx, gy, gz]` | Tùy chọn |
| `ActionChunk.actions` | `(T, 4)` | `float32` | `[wheel_left, wheel_right, neck_pan, neck_tilt]` chuẩn hóa `[-1, 1]` | **Đầu ra Policy v1** |

> Trạng thái đặc quyền (tọa độ vật, vùng đích, biên bàn) **tuyệt đối không** nằm trong `Observation`; chỉ `ApproachEnv`/`PushToEnv` cung cấp riêng cho Expert trong `motion/expert/`.

## 4. Định dạng Dataset LeRobot dùng chung (Sim ↔ Thật)

Hàm `interface.types.build_lerobot_features(spec)` sinh cấu trúc feature thống nhất:

```python
{
    "observation.images.head": {"dtype": "video", "shape": (224, 224, 3), "names": ["height", "width", "channel"]},
    "observation.state": {
        "dtype": "float32",
        "shape": (8,),
        "names": [
            "neck_pan_deg", "neck_tilt_deg",
            "wheel_left_rad_s", "wheel_right_rad_s",
            "edge_tof_fl_m", "edge_tof_fr_m", "edge_tof_rl_m", "edge_tof_rr_m",
        ],
    },
    "action": {
        "dtype": "float32",
        "shape": (4,),
        "names": ["wheel_left", "wheel_right", "neck_pan", "neck_tilt"],
    },
}
```
