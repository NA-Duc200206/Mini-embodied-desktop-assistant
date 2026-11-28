# Sơ đồ khối hệ thống — Mini Embodied Desktop Assistant

Tài liệu này mô tả kiến trúc tổng thể giữa **Server GPU huấn luyện**, **PC cục bộ (Inference + Bộ não + Studio)**, và **Robot thật (ESP32-S3 + Hệ thống nguồn & cảm biến)**.

## 1. Kiến trúc phần mềm & ranh giới `RobotInterface`

```mermaid
flowchart LR
    SPEC["robot_spec.yaml\n(Single Source of Truth)"]

    subgraph SERVER["Server GPU từ xa (uv --extra train)"]
        EXP["Expert đặc quyền (GĐ2)\nMuJoCo Headless (EGL)"]
        DS["LeRobot Dataset\n(1k / 3k / 10k demos)"]
        TRAIN["ACT / Diffusion Trainer\n(PyTorch + LeRobot)"]
        EXP --> DS --> TRAIN
    end

    subgraph PC["Máy cá nhân (Inference + Brain + Studio)"]
        BRAIN["Bộ não trợ lý (GĐ4)\nSilero VAD -> faster-whisper -> VLM JSON -> TTS"]
        PLAN["Planner\nJSON -> look_at / approach / push_to / gesture"]
        POL["Student Policy (ACT)\n15 Hz Action Chunk [T, 4]"]
        CLASSIC["Classic Motion\nPID look_at / Gestures"]
        STUDIO["Three.js Web Studio\nMặt ảo / Camera / Trạng thái"]
        IFACE["RobotInterface (ABC)\nget_observation / send_action_chunk / emergency_stop"]
        SIM["SimRobotBackend\n(MuJoCo + Python Reflex)"]
        REAL["RealRobotBackend\n(Binary WS + CRC32 + Watchdog)"]

        BRAIN --> PLAN
        PLAN --> POL
        PLAN --> CLASSIC
        POL --> IFACE
        CLASSIC --> IFACE
        IFACE --> SIM
        IFACE --> REAL
        IFACE -.-> STUDIO
    end

    subgraph MCU["Robot thật — ESP32-S3 (GĐ5)"]
        RX["Chunk Queue + Watchdog 300ms"]
        REFLEX["Phản xạ cứng C++ (50 Hz)\nƯu tiên cao nhất"]
        ACT["4x N20 Motors + 2x Neck Servos\n(+2x Arm Gesture Servos)"]
        SENS["OV2640 Camera + 4x VL53L0X ToF\n+ IPS Display + I2S Mic/Speaker"]

        RX --> REFLEX --> ACT
        SENS --> REFLEX
    end

    SPEC -.-> EXP
    SPEC -.-> SIM
    SPEC -.-> REAL
    SPEC -.-> RX
    TRAIN -. "Checkpoint nhẹ" .-> POL
    REAL <== "Wi-Fi (ActionChunk / Telemetry / MJPEG)" ==> RX
    SENS -. "MJPEG + Telemetry 50 Hz" .-> REAL
```

## 2. Sơ đồ khối nguồn chống Brownout (Hardware Reference Build)

```mermaid
flowchart TD
    CHG["USB-C 2S BMS / Charger"] --> BAT["Pin LiPo 2S 7.4V 1200mAh"]
    BAT --> SW["Công tắc nguồn chính 5A"]
    SW --> BUCK_MOT["Buck 6V 3A #1\n(Nhánh Motor, đỉnh 1.8A)"]
    SW --> BUCK_SRV["Buck 5V 3A #2\n(Nhánh Servo, đỉnh 2.4A)"]
    SW --> BUCK_LOG["Buck 5V 3A #3\n(Nhánh Logic & Audio)"]

    BUCK_MOT --> CAP1["Tụ lọc 1000uF 16V"]
    CAP1 --> DRV["2x TB6612FNG -> 4x Motor N20 (6V)"]

    BUCK_SRV --> CAP2["Tụ lọc 1000uF 16V"]
    CAP2 --> SRV["2x MG90S Cổ + 2x SG90 Tay (5V)"]

    BUCK_LOG --> CAP3["Tụ lọc 1000uF 16V"]
    CAP3 --> AMP["MAX98357A + Loa 3W (5V, 500mA)"]
    CAP3 --> BUCK_3V3["Buck 3.3V 1.5A riêng\n(bỏ qua LDO board, đỉnh 635mA)"]
    BUCK_3V3 --> ESP["ESP32-S3-WROOM-1 (350mA)"]
    BUCK_3V3 --> PERIPH["OV2640 + 4x VL53L0X + IPS 1.69in + INMP441 (285mA)"]
```
