# Bảng Mô-men Khớp Yêu Cầu (`experiments/joint_torques.md`)

> Sinh tự động từ kết quả đo thực tế của `scripts/verify_simulation.py` ở `scale = 1.0`, tổng khối lượng `0.48 kg`.

- **Độ nghiêng thân cực đại khi tăng/phanh gấp & vẫy tay:** `5.184°` (ngưỡng cho phép `< 20°`).
- **Quy đổi:** `1 N·m ≈ 10.197 kg·cm`.

| Khớp | Đỉnh đo (N·m) | Yêu cầu 2× an toàn | Định mức BOM (`robot_spec`) | Hệ số dự phòng | Linh kiện chọn | Đánh giá |
|------|---------------|--------------------|-----------------------------|---------------|----------------|----------|
| `wheel_fl` | 0.0060 | 0.0120 (0.12 kg·cm) | 0.15 (1.53 kg·cm) | 25.0× | N20 6V 100RPM (giới hạn actuator sim 0.15 N·m) | Đạt (>= 2×) |
| `wheel_fr` | 0.0184 | 0.0368 (0.37 kg·cm) | 0.15 (1.53 kg·cm) | 8.2× | N20 6V 100RPM (giới hạn actuator sim 0.15 N·m) | Đạt (>= 2×) |
| `wheel_rl` | 0.0056 | 0.0112 (0.11 kg·cm) | 0.15 (1.53 kg·cm) | 26.8× | N20 6V 100RPM (giới hạn actuator sim 0.15 N·m) | Đạt (>= 2×) |
| `wheel_rr` | 0.0305 | 0.0611 (0.62 kg·cm) | 0.15 (1.53 kg·cm) | 4.9× | N20 6V 100RPM (giới hạn actuator sim 0.15 N·m) | Đạt (>= 2×) |
| `neck_pan` | 0.0475 | 0.0950 (0.97 kg·cm) | 0.18 (1.84 kg·cm) | 3.8× | MG90S (metal gear) | Đạt (>= 2×) |
| `neck_tilt` | 0.0503 | 0.1006 (1.03 kg·cm) | 0.18 (1.84 kg·cm) | 3.6× | MG90S (metal gear) | Đạt (>= 2×) |
| `arm_shoulder` | 0.0142 | 0.0285 (0.29 kg·cm) | 0.12 (1.22 kg·cm) | 8.4× | SG90 (9g micro) | Đạt (>= 2×) |
| `arm_elbow` | 0.0047 | 0.0094 (0.10 kg·cm) | 0.12 (1.22 kg·cm) | 25.6× | SG90 (9g micro) | Đạt (>= 2×) |

## Khuyến nghị chọn cơ cấu chấp hành thực tế

1. **Cụm 4 bánh (`wheel_*`):** Đỉnh đo được phản ánh mô-men phanh/tăng tốc tức thời của mô hình. Động cơ N20 6V 100 RPM (~1.6 kg·cm stall / ~0.15 N·m) dư sức kéo tổng khối lượng `0.48 kg` trên mặt bàn phẳng.
2. **Cổ 2 DOF (`neck_pan`, `neck_tilt`):** Chọn **MG90S** (`~0.18 N·m` / `1.8 kg·cm`, bánh răng kim loại) để chịu va chạm nhẹ và tải trọng khối đầu + màn hình + camera ổn định.
3. **Tay mini 2 DOF (`arm_shoulder`, `arm_elbow`):** **SG90** (`~0.12 N·m` / `1.2 kg·cm`) đạt dư hệ số an toàn 2× cho cử chỉ kịch bản nhẹ (không mang tải nặng ở v1).
