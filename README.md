# Mini Embodied Desktop Assistant

Mini Embodied Desktop Assistant là dự án nghiên cứu và tạo mẫu một trợ lý AI để bàn có thân robot. Robot hướng đến khả năng nghe và trò chuyện với người dùng, quan sát các vật trên bàn, rồi thực hiện những tương tác đơn giản như tiến đến một vật hoặc đẩy vật vào vùng đích.

## Tổng quan

Phần mềm tách việc hiểu yêu cầu ngôn ngữ khỏi việc điều khiển chuyển động. Yêu cầu bằng giọng nói hoặc văn bản được chuyển thành một kỹ năng có cấu trúc, kiểm tra với ngữ cảnh bàn, rồi gửi qua giao diện robot chung. Mô phỏng MuJoCo biểu diễn robot, cảm biến, vật thể và mặt bàn; cùng giao diện điều khiển được dùng cho các backend mô phỏng và phần cứng. Lớp phản xạ an toàn có thể ghi đè lệnh chuyển động khi phát hiện mép bàn, lỗi cảm biến hoặc mất liên lạc.

Dự án kết hợp các phần chính sau:

- Nhận biết hoạt động giọng nói, chuyển lời nói thành văn bản, quản lý ngữ cảnh hội thoại, diễn giải yêu cầu có cấu trúc và phản hồi bằng giọng nói.
- Giao diện robot dùng chung cho mô phỏng và phần cứng.
- Mô hình MuJoCo của robot, bàn, vật thể, cảm biến, cơ cấu chấp hành, độ trễ và biến thiên môi trường.
- Kỹ năng robot cổ điển và học máy để tiếp cận, đẩy vật.
- Ghi log thí nghiệm, các tình huống đánh giá cố định và công cụ quan sát mô phỏng trên trình duyệt.
- Thiết kế phần cứng tham chiếu dựa trên thông số robot và ngân sách linh kiện.

## Cấu trúc phần mềm

```text
.
├── brain/                  # Âm thanh, hội thoại, diễn giải và lập kế hoạch kỹ năng
├── cad/                    # BOM và ngân sách kích thước/khối lượng
├── configs/
│   ├── randomization/      # Preset randomization cho mô phỏng
│   └── tasks/              # Định nghĩa tác vụ và bộ tình huống đánh giá
├── docs/                   # Kiến trúc, giao thức và hợp đồng giao diện
├── experiments/            # Log và báo cáo thí nghiệm
├── interface/              # RobotInterface, backend, giao thức và kiểu dữ liệu
├── motion/
│   ├── classic/            # Bộ dò màu, visual servo và PID look_at
│   ├── expert/             # Expert dùng trạng thái đặc quyền
│   ├── learned/            # Dataset và giao diện policy học máy
│   └── reflex/             # Phản xạ an toàn
├── scripts/                # Thu demo, đánh giá và kiểm chứng mô phỏng
├── sim/                    # Mô hình MuJoCo, cảnh và môi trường Gymnasium
├── studio/                 # Web Studio cho mô phỏng
├── tests/                  # Kiểm thử module và tích hợp
├── robot_spec.yaml         # Thông số vật lý chuẩn của robot
└── pyproject.toml          # Phụ thuộc và cấu hình công cụ
```

## Cách các công nghệ được dùng

Phần mềm được viết bằng **Python**. Luồng xử lý một yêu cầu đi từ âm thanh/văn bản qua quản lý hội thoại và bộ diễn giải để tạo hành động có cấu trúc; planner chọn kỹ năng, sau đó kỹ năng gửi lệnh qua `RobotInterface`. Pipeline âm thanh hiện dùng các giao diện VAD/STT/TTS có thể thay thế adapter, kèm adapter giả lập xác định để chạy offline và kiểm thử.

**MuJoCo** mô phỏng thân robot, bàn, vật thể, cảm biến và cơ cấu chấp hành. **Gymnasium** bọc backend mô phỏng thành môi trường có observation, action, reset và step, để chạy các tác vụ tiếp cận/đẩy vật và thu dữ liệu. Cấu hình cảnh, tác vụ và randomization nằm trong YAML; `robot_spec.yaml` là nguồn thông số vật lý dùng chung. **NumPy** xử lý mảng cảm biến/ảnh và tính toán số, còn **Pydantic** kiểm tra cấu trúc dữ liệu và đặc tả robot.

`RobotInterface` tách kỹ năng khỏi nơi chạy: cùng một luồng điều khiển có thể dùng backend MuJoCo hoặc backend phần cứng. Trong lớp chuyển động, các bộ điều khiển cổ điển và expert cung cấp cách chạy/thu demo; `motion/learned` lưu dataset và điểm tích hợp để nạp policy đã huấn luyện. **PyTorch** và **LeRobot** được khai báo như phụ thuộc tùy chọn cho quy trình huấn luyện, nên có thể huấn luyện riêng rồi tích hợp policy vào runner.

Web Studio dùng **Three.js** để dựng hình robot và cảnh trong trình duyệt; server Python cung cấp trạng thái mô phỏng qua HTTP/WebSocket. **uv** quản lý môi trường và phụ thuộc; **pytest** chạy kiểm thử, **Ruff** kiểm tra quy tắc mã nguồn.

## Chạy kiểm thử

Cài môi trường phát triển và chạy lint, kiểm tra bộ tình huống cố định cùng test suite:

```bash
uv sync --extra dev
uv run ruff check .
uv run python scripts/generate_frozen_tests.py --verify
uv run pytest -v
```
