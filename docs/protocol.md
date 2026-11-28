# Đặc tả giao thức truyền thông PC ↔ MCU (ESP32-S3)

## 1. Lựa chọn tầng truyền tải

| Luồng dữ liệu | Chiều | Tầng truyền tải | Tần số mục tiêu | Lý do |
|---------------|-------|-----------------|-----------------|-------|
| Lệnh `ActionChunk` & `EmergencyStop` | PC → MCU | **WebSocket nhị phân (TCP)** | 15 Hz (chunk 10 bước) | Đảm bảo thứ tự, không mất gói E-stop, dễ debug và tái kết nối |
| Telemetry (`neck`, `wheels`, `4×ToF`, `reflex_flags`, `battery_mv`) | MCU → PC | **WebSocket nhị phân** *(tùy chọn UDP nếu đo jitter cao ở GĐ5)* | 50 Hz | Gói cực nhỏ (51 byte), độ trễ thấp, đồng bộ timestamp dễ dàng |
| Luồng ảnh camera đầu (MJPEG) | MCU → PC | **HTTP/WebSocket MJPEG stream riêng** | 15 fps (`640×480` hoặc `224×224`) | Tách khỏi kênh điều khiển để khung hình lớn không chặn gói lệnh hoặc E-stop |

## 2. Cấu trúc khung nhị phân (Little-Endian `<`, có CRC32)

Mọi gói điều khiển và telemetry đều tuân theo khung nhị phân cố định triển khai tại [`interface/protocol.py`](../interface/protocol.py) để ánh xạ 1-1 với struct C++ (`__attribute__((packed))`) trên ESP32-S3:

```text
Offset  Size  Type     Field
0       2     char[2]  magic = "MD" (0x4D, 0x44)
2       1     uint8    version = 1
3       1     uint8    msg_type (0x01=ActionChunk, 0x02=Telemetry, 0x03=EmergencyStop)
4       4     uint32   seq (số thứ tự đơn điệu)
8       4     uint32   timestamp_ms (ms theo đồng hồ đơn điệu phía gửi)
12      N     bytes    payload (tùy theo msg_type)
12+N    4     uint32   crc32 (IEEE 802.3 CRC32 của toàn bộ byte [0 .. 12+N-1])
```

### 2.1 `MSG_ACTION_CHUNK` (`0x01`)
- `hz` (`float32`, 4 byte): tần số phát lại bước hành động (mặc định `15.0` Hz).
- `chunk_len` (`uint16`, 2 byte): số bước `T` (`1 <= T <= 50`, mặc định `10`).
- `actions` (`float32[T][4]`, `16*T` byte): mỗi bước gồm `[wheel_left, wheel_right, neck_pan, neck_tilt]` chuẩn hóa `[-1.0, 1.0]`.
- Tổng kích thước cho `T=10`: `12 + 6 + 160 + 4 = 182` byte.

### 2.2 `MSG_TELEMETRY` (`0x02`)
- `8 × float32` (32 byte): `[neck_pan_deg, neck_tilt_deg, wheel_left_rad_s, wheel_right_rad_s, tof_fl_m, tof_fr_m, tof_rl_m, tof_rr_m]`.
- `reflex_flags` (`uint8`, 1 byte): bitmask (`bit0=front_edge`, `bit1=rear_edge`, `bit2=comm_timeout`, `bit3=estop_latched`).
- `battery_mv` (`uint16`, 2 byte): điện áp pin đo qua ADC (mV).
- Tổng kích thước cố định: `12 + 35 + 4 = 51` byte.

### 2.3 `MSG_EMERGENCY_STOP` (`0x03`)
- `reason_len` (`uint8`, 1 byte, `<= 64`).
- `reason` (`utf-8`, `reason_len` byte).

## 3. Hàng đợi Chunk & Cơ chế Timeout `300 ms`

1. ESP32-S3 chạy vòng điều khiển phần cứng ở **`mcu_loop_hz = 50` Hz** (`20 ms`/chu kỳ).
2. Khi nhận gói `MSG_ACTION_CHUNK` hợp lệ (khớp CRC32, `seq` mới hơn), MCU nạp chunk mới vào hàng đợi (ghi đè phần dư của chunk cũ để bám sát quan sát mới nhất), đồng thời gọi `watchdog.feed(now_ms)`.
3. Giữa hai bước của chunk (`15` Hz), MCU nội suy tuyến tính ở `50` Hz và kẹp tốc độ khớp theo `robot_spec.yaml`.
4. **Phản xạ cứng C++ & Watchdog:**
   - Nếu `now_ms - last_rx_ms > comm_timeout_ms` (**`300` ms**), MCU lập tức đặt vận tốc 4 bánh về `0`, giữ nguyên góc cổ hiện tại, bật `bit2` trong `reflex_flags` và chỉ mở lại khi có gói hợp lệ mới (và không đang bị E-stop).
   - Phản xạ 4 cảm biến ToF chạy ở mức ưu tiên cao nhất ở mọi chu kỳ `50` Hz, không phụ thuộc kết nối Wi-Fi.
