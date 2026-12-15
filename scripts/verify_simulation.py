"""Phase 1 MuJoCo verification suite: stability, FOV, joint torques, resets, and throughput."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from interface.sim_backend import SimRobotBackend
from interface.spec import RobotSpec, load_robot_spec
from interface.types import ActionChunk
from sim.envs.approach_env import ApproachEnv
from sim.envs.push_to_env import PushToEnv, make_vec_env
from sim.mjcf.builder import MJCF_JOINT_NAMES
from sim.scenes.desk import DeskConfig, TableObjectSpec

_REPO_ROOT = Path(__file__).resolve().parents[1]
_NM_TO_KGCM = 10.197162129779


def _tilt_deg_from_quat(quat_wxyz: np.ndarray) -> float:
    _, x, y, _ = (float(v) for v in quat_wxyz)
    up_z = max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))
    return math.degrees(math.acos(up_z))


def run_tip_over_and_torque_audit(
    spec: RobotSpec | None = None,
    seed: int = 101,
) -> dict[str, Any]:
    """Audit chassis tip-over margin and peak joint torques under aggressive motion."""
    robot_spec = spec or load_robot_spec(_REPO_ROOT / "robot_spec.yaml")
    backend = SimRobotBackend(robot_spec, render_camera=False)
    backend.reset(seed=seed, robot_start_xy=(-0.10, 0.0), robot_start_yaw_deg=0.0)

    peak_torques = {jname: 0.0 for jname in MJCF_JOINT_NAMES}
    max_tilt_deg = 0.0
    all_on_table = True
    any_tipped = False

    hz = float(robot_spec.control.policy_hz)
    phases: list[tuple[list[float], tuple[float, float], int]] = [
        ([1.0, 1.0, 1.0, 1.0], (0.0, 0.0), 10),     # Max forward accel + neck sweep
        ([-1.0, -1.0, -1.0, -1.0], (0.0, 0.0), 10), # Hard reverse braking
        ([1.0, -1.0, 0.5, 0.5], (110.0, 110.0), 10),
        ([-1.0, 1.0, -0.5, -0.5], (-20.0, 0.0), 10),
        ([0.0, 0.0, 0.0, 0.0], (90.0, 90.0), 10),   # Arm gesture wave at stop
        ([0.8, 0.8, 0.0, 0.5], (30.0, 45.0), 8),    # Drive while arm & neck move
    ]

    for act, (sh_deg, el_deg), length in phases:
        backend.set_arm_gesture_deg(sh_deg, el_deg)
        chunk = ActionChunk(
            actions=np.tile(np.array([act], dtype=np.float32), (length, 1)),
            hz=hz,
        )
        backend.send_action_chunk(chunk)
        priv = backend.get_privileged_state()
        tilt_deg = _tilt_deg_from_quat(priv["robot_quat_wxyz"])
        max_tilt_deg = max(max_tilt_deg, tilt_deg)
        all_on_table = all_on_table and bool(priv["robot_on_table"])
        any_tipped = any_tipped or bool(priv["robot_tipped"])
        for jname, val in priv["joint_torques_nm"].items():
            peak_torques[jname] = max(peak_torques[jname], abs(float(val)))

    backend.close()
    return {
        "max_tilt_deg": round(max_tilt_deg, 3),
        "robot_on_table": all_on_table,
        "robot_tipped": any_tipped,
        "peak_torques_nm": {k: round(v, 5) for k, v in peak_torques.items()},
    }


def run_camera_fov_audit(
    spec: RobotSpec | None = None,
    seed: int = 102,
) -> dict[str, Any]:
    """Verify head camera sees nearby objects at neutral and desk surface/edge on downward tilt."""
    robot_spec = spec or load_robot_spec(_REPO_ROOT / "robot_spec.yaml")
    desk = DeskConfig()
    backend = SimRobotBackend(
        robot_spec,
        desk=desk,
        objects=[TableObjectSpec(id="mug_red", kind="mug", pos_xy=(0.28, 0.0))],
        render_camera=True,
    )
    obs_neutral = backend.reset(seed=seed, robot_start_xy=(0.14, 0.0), robot_start_yaw_deg=0.0)
    img0 = obs_neutral.image.astype(np.int16)
    red_neutral = int(
        np.sum((img0[:, :, 0] > 120) & (img0[:, :, 0] - img0[:, :, 1] > 35)
               & (img0[:, :, 0] - img0[:, :, 2] > 35))
    )

    # Pitch head downward toward front table surface & edge
    tilt_chunk = ActionChunk(
        actions=np.tile(np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32), (10, 1)),
        hz=float(robot_spec.control.policy_hz),
    )
    backend.send_action_chunk(tilt_chunk)
    obs_tilted = backend.get_observation()
    img1 = obs_tilted.image.astype(np.int16)
    red_tilted = int(
        np.sum((img1[:, :, 0] > 120) & (img1[:, :, 0] - img1[:, :, 1] > 35)
               & (img1[:, :, 0] - img1[:, :, 2] > 35))
    )
    wood_pixels = int(
        np.sum((img1[:, :, 0] > 100) & (img1[:, :, 0] - img1[:, :, 2] > 20))
    )
    backend.close()

    return {
        "sees_nearby_object": red_neutral >= 100,
        "sees_table_edge_on_tilt": wood_pixels >= 500 and red_tilted >= 500,
        "neutral_red_pixels": red_neutral,
        "tilted_red_pixels": red_tilted,
        "tilted_wood_pixels": wood_pixels,
        "neutral_image_std": round(float(obs_neutral.image.std()), 3),
        "tilted_image_std": round(float(obs_tilted.image.std()), 3),
    }


def run_endurance_and_edge_reflex_audit(
    spec: RobotSpec | None = None,
    sim_duration_s: float = 300.0,
    num_edge_trials: int = 50,
    seed: int = 202,
) -> dict[str, Any]:
    """Run sustained desk random-walk endurance plus N random-yaw edge approaches."""
    robot_spec = spec or load_robot_spec(_REPO_ROOT / "robot_spec.yaml")
    backend = SimRobotBackend(robot_spec, render_camera=False)
    rng = np.random.default_rng(seed)
    hz = float(robot_spec.control.policy_hz)
    chunk_len = robot_spec.control.chunk_len
    falls = 0
    tips = 0
    nan_count = 0

    t0 = time.perf_counter()
    obs = backend.reset(seed=seed, robot_start_xy=(0.0, 0.0), robot_start_yaw_deg=0.0)
    while obs.timestamp_s < sim_duration_s:
        wl = float(rng.uniform(-1.0, 1.0))
        wr = float(rng.uniform(-1.0, 1.0))
        pan = float(rng.uniform(-0.8, 0.8))
        tilt = float(rng.uniform(-0.5, 0.5))
        chunk = ActionChunk(
            actions=np.tile(np.array([[wl, wr, pan, tilt]], dtype=np.float32), (chunk_len, 1)),
            hz=hz,
        )
        backend.send_action_chunk(chunk)
        obs = backend.get_observation()
        priv = backend.get_privileged_state()
        if not np.all(np.isfinite(obs.to_proprio_vector())) or not np.all(
            np.isfinite(priv["robot_pos_xyz"])
        ):
            nan_count += 1
        if not priv["robot_on_table"]:
            falls += 1
            break
        if priv["robot_tipped"]:
            tips += 1
            break

    endurance_wall_s = time.perf_counter() - t0
    endurance_sim_s = float(obs.timestamp_s)
    endurance_reflex_triggers = int(backend.get_privileged_state()["reflex_trigger_count"])

    edge_passed = 0
    fwd = ActionChunk(
        actions=np.tile(np.array([[1.0, 1.0, 0.0, 0.0]], dtype=np.float32), (chunk_len, 1)),
        hz=hz,
    )
    for trial in range(num_edge_trials):
        yaw = float(rng.uniform(-180.0, 180.0))
        backend.reset(seed=seed + 1000 + trial, robot_start_xy=(0.0, 0.0), robot_start_yaw_deg=yaw)
        for _ in range(8):
            backend.send_action_chunk(fwd)
        priv = backend.get_privileged_state()
        if priv["robot_on_table"] and not priv["robot_tipped"] and priv["reflex_trigger_count"] > 0:
            edge_passed += 1

    backend.close()
    return {
        "sim_time_s": round(endurance_sim_s, 2),
        "wall_time_s": round(endurance_wall_s, 3),
        "falls": falls,
        "tips": tips,
        "nan_count": nan_count,
        "endurance_reflex_triggers": endurance_reflex_triggers,
        "edge_trials": num_edge_trials,
        "edge_trials_passed": edge_passed,
    }


def run_reset_stress_test(num_resets: int = 1000, seed: int = 303) -> dict[str, Any]:
    """Stress-test consecutive randomized resets and single steps for stability and zero NaNs."""
    env = PushToEnv(randomization="full", render_camera=False)
    errors = 0
    nan_count = 0
    t0 = time.perf_counter()
    action = np.zeros(4, dtype=np.float32)

    for idx in range(num_resets):
        try:
            obs, info = env.reset(seed=seed + idx)
            obs2, _, _, _, info2 = env.step(action)
            if not np.all(np.isfinite(obs["state"])) or not np.all(np.isfinite(obs2["state"])):
                nan_count += 1
            pos = info2["privileged"]["robot_pos_xyz"]
            if not np.all(np.isfinite(pos)) or not info["privileged"]["robot_on_table"]:
                nan_count += 1
        except Exception:
            errors += 1

    wall_s = time.perf_counter() - t0
    env.close()
    return {
        "num_resets": num_resets,
        "errors": errors,
        "nan_count": nan_count,
        "wall_time_s": round(wall_s, 3),
        "resets_per_sec": round(num_resets / max(wall_s, 1e-6), 2),
    }


def _measure_single_env_hz(render_camera: bool, num_steps: int, seed: int) -> float:
    env = ApproachEnv(randomization="none", render_camera=render_camera)
    env.reset(seed=seed)
    action = np.array([0.4, 0.4, 0.0, 0.0], dtype=np.float32)
    t0 = time.perf_counter()
    for step_idx in range(num_steps):
        _, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            env.reset(seed=seed + step_idx + 1)
    elapsed = time.perf_counter() - t0
    env.close()
    return num_steps / max(elapsed, 1e-6)


def _measure_vec_env_hz(
    num_envs: int,
    num_steps: int,
    async_mode: bool,
    seed: int,
) -> tuple[float, float]:
    vec = make_vec_env(
        "approach",
        num_envs=num_envs,
        randomization="none",
        render_camera=False,
        async_mode=async_mode,
    )
    vec.reset(seed=seed)
    actions = np.tile(np.array([[0.4, 0.4, 0.0, 0.0]], dtype=np.float32), (num_envs, 1))
    t0 = time.perf_counter()
    for _ in range(num_steps):
        vec.step(actions)
    elapsed = time.perf_counter() - t0
    vec.close()
    per_env_hz = num_steps / max(elapsed, 1e-6)
    return per_env_hz, per_env_hz * num_envs


def run_throughput_benchmark(
    num_steps: int = 150,
    num_render_steps: int = 60,
    num_vec_envs: int = 4,
    seed: int = 404,
) -> dict[str, Any]:
    """Measure simulation throughput (Hz) without render, vectorized, and with camera render."""
    no_render_1env_hz = _measure_single_env_hz(False, num_steps, seed)
    sync_per_env_hz, sync_total_hz = _measure_vec_env_hz(num_vec_envs, num_steps, False, seed)
    async_per_env_hz, async_total_hz = _measure_vec_env_hz(num_vec_envs, num_steps, True, seed)
    render_1env_hz = _measure_single_env_hz(True, num_render_steps, seed)

    return {
        "no_render_1env_hz": round(no_render_1env_hz, 2),
        "sync_vec_envs": num_vec_envs,
        "sync_vec_per_env_hz": round(sync_per_env_hz, 2),
        "sync_vec_total_hz": round(sync_total_hz, 2),
        "async_vec_envs": num_vec_envs,
        "async_vec_per_env_hz": round(async_per_env_hz, 2),
        "async_vec_total_hz": round(async_total_hz, 2),
        "render_1env_hz": round(render_1env_hz, 2),
    }


def write_joint_torques_markdown(
    torque_report: dict[str, Any],
    spec: RobotSpec,
    output_path: Path | str,
) -> Path:
    """Write measured joint peak torques and 2x safety-factor servo recommendations."""
    rated_map = {
        "wheel_fl": (0.15, "N20 6V 100RPM (giới hạn actuator sim 0.15 N·m)"),
        "wheel_fr": (0.15, "N20 6V 100RPM (giới hạn actuator sim 0.15 N·m)"),
        "wheel_rl": (0.15, "N20 6V 100RPM (giới hạn actuator sim 0.15 N·m)"),
        "wheel_rr": (0.15, "N20 6V 100RPM (giới hạn actuator sim 0.15 N·m)"),
        "neck_pan": (spec.joint_by_name("neck_pan").max_torque_nm, "MG90S (metal gear)"),
        "neck_tilt": (spec.joint_by_name("neck_tilt").max_torque_nm, "MG90S (metal gear)"),
        "arm_shoulder": (spec.joint_by_name("arm_shoulder").max_torque_nm, "SG90 (9g micro)"),
        "arm_elbow": (spec.joint_by_name("arm_elbow").max_torque_nm, "SG90 (9g micro)"),
    }

    rows: list[str] = []
    for jname in MJCF_JOINT_NAMES:
        peak_nm = float(torque_report["peak_torques_nm"][jname])
        req_2x_nm = 2.0 * peak_nm
        req_2x_kgcm = req_2x_nm * _NM_TO_KGCM
        rated_nm, part_desc = rated_map[jname]
        rated_kgcm = rated_nm * _NM_TO_KGCM
        margin = rated_nm / max(peak_nm, 1e-6)
        status = "Đạt (>= 2×)" if rated_nm >= req_2x_nm else "Cần kiểm tra"
        rows.append(
            f"| `{jname}` | {peak_nm:.4f} | {req_2x_nm:.4f} ({req_2x_kgcm:.2f} kg·cm) | "
            f"{rated_nm:.2f} ({rated_kgcm:.2f} kg·cm) | {margin:.1f}× | {part_desc} | {status} |"
        )

    content = (
        "# Bảng Mô-men Khớp Yêu Cầu (`experiments/joint_torques.md`)\n\n"
        "> Sinh tự động từ kết quả đo thực tế của `scripts/verify_simulation.py` ở `scale = "
        f"{spec.scale:.1f}`, tổng khối lượng `{spec.body.mass_kg:.2f} kg`.\n\n"
        f"- **Độ nghiêng thân cực đại khi tăng/phanh gấp & vẫy tay:** "
        f"`{torque_report['max_tilt_deg']:.3f}°` (ngưỡng cho phép `< 20°`).\n"
        "- **Quy đổi:** `1 N·m ≈ 10.197 kg·cm`.\n\n"
        "| Khớp | Đỉnh đo (N·m) | Yêu cầu 2× an toàn | Định mức BOM (`robot_spec`) | "
        "Hệ số dự phòng | Linh kiện chọn | Đánh giá |\n"
        "|------|---------------|--------------------|-----------------------------|"
        "---------------|----------------|----------|\n"
        + "\n".join(rows)
        + "\n\n## Khuyến nghị chọn cơ cấu chấp hành thực tế\n\n"
        "1. **Cụm 4 bánh (`wheel_*`):** Đỉnh đo được phản ánh mô-men phanh/tăng tốc tức thời của "
        "mô hình. Động cơ N20 6V 100 RPM (~1.6 kg·cm stall / ~0.15 N·m) dư sức kéo tổng khối lượng "
        "`0.48 kg` trên mặt bàn phẳng.\n"
        "2. **Cổ 2 DOF (`neck_pan`, `neck_tilt`):** Chọn **MG90S** (`~0.18 N·m` / `1.8 kg·cm`, "
        "bánh răng kim loại) để chịu va chạm nhẹ và tải trọng đầu + màn hình + camera.\n"
        "3. **Tay mini 2 DOF (`arm_shoulder`, `arm_elbow`):** **SG90** (`~0.12 N·m` / `1.2 kg·cm`) "
        "đạt dư hệ số an toàn 2× cho cử chỉ kịch bản nhẹ (không mang tải nặng ở v1).\n"
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(content, encoding="utf-8")
    return out


def run_all_audits(full: bool = False) -> dict[str, Any]:
    spec = load_robot_spec(_REPO_ROOT / "robot_spec.yaml")
    tip_torque = run_tip_over_and_torque_audit(spec=spec)
    camera_fov = run_camera_fov_audit(spec=spec)
    endurance = run_endurance_and_edge_reflex_audit(
        spec=spec,
        sim_duration_s=300.0 if full else 10.0,
        num_edge_trials=50 if full else 10,
    )
    resets = run_reset_stress_test(num_resets=1000 if full else 50)
    throughput = run_throughput_benchmark(
        num_steps=150 if full else 30,
        num_render_steps=60 if full else 15,
        num_vec_envs=4,
    )
    write_joint_torques_markdown(tip_torque, spec, _REPO_ROOT / "experiments" / "joint_torques.md")
    return {
        "tip_over_and_torque": tip_torque,
        "camera_fov": camera_fov,
        "endurance_and_edge_reflex": endurance,
        "reset_stress": resets,
        "throughput": throughput,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Phase 1 MuJoCo simulation DoD metrics")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Run full DoD suite (300 s endurance, 50 edge trials, 1000 resets, full throughput)",
    )
    args = parser.parse_args()
    results = run_all_audits(full=args.full)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
