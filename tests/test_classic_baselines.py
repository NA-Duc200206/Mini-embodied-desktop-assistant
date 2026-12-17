"""Tests for pure-vision classic baselines (detector, look_at PID, visual servoing)."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

from interface.spec import load_robot_spec
from interface.types import ActionChunk, ActionSpace
from motion.classic.detector import ColorBlobDetector, Detection
from motion.classic.look_at_pid import LookAtPIDController, evaluate_look_at_episode
from motion.classic.visual_servoing import VisualServoingApproach, VisualServoingConfig
from sim.envs.approach_env import ApproachEnv


def test_classic_module_has_no_privileged_or_mujoco_imports() -> None:
    forbidden = {"mujoco", "serial", "socket", "sim", "torch", "cv2", "scipy"}
    for py_file in Path("motion/classic").glob("*.py"):
        src = py_file.read_text(encoding="utf-8")
        assert "privileged" not in src, f"{py_file} references 'privileged'"
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(a.name.split(".")[0] not in forbidden for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden


def test_detector_look_at_pid_and_visual_servoing_on_rendered_env() -> None:
    spec = load_robot_spec("robot_spec.yaml")
    env = ApproachEnv(spec=spec, randomization="none", render_camera=True)
    scenario = {
        "id": "classic_smoke",
        "seed": 11,
        "task": "approach",
        "robot_start": {"x": -0.10, "y": 0.0, "yaw_deg": 8.0},
        "object_id": "mug_red",
        "object_pos": {"x": 0.16, "y": 0.03},
        "table_texture": "wood_oak",
        "lighting": "warm_4200k",
    }
    obs, _ = env.reset(seed=11, options={"scenario": scenario})
    det = ColorBlobDetector().detect(obs["image"], target_label="mug_red")
    assert det is not None
    assert -1.0 <= det.cx_norm <= 1.0 and -1.0 <= det.cy_norm <= 1.0
    assert 0.0 < det.area_ratio <= 1.0
    assert len(det.bbox_norm) == 4

    pid = LookAtPIDController(spec)
    metrics = evaluate_look_at_episode(
        env, pid, ColorBlobDetector(), target_label="mug_red", max_steps=45
    )
    assert metrics["pct_time_centered"] > 0.0
    assert metrics["tracking_latency_ms"] >= 0.0
    assert metrics["angular_jitter_deg"] >= 0.0

    obs, _ = env.reset(seed=11, options={"scenario": scenario})
    vs = VisualServoingApproach(spec)
    act = vs.act(obs, target_label="mug_red")
    assert act.shape == (4,) and act.dtype == np.float32 and np.all(np.abs(act) <= 1.0)
    env.close()


def test_color_blob_detector_detects_all_8_seen_and_unseen_objects() -> None:
    spec = load_robot_spec("robot_spec.yaml")
    env = ApproachEnv(spec=spec, randomization="none", render_camera=True)
    detector = ColorBlobDetector()
    catalog_ids = (
        "mug_red",
        "block_blue",
        "pen_black",
        "sticky_note_yellow",
        "bottle_green",
        "can_silver",
        "cube_orange",
        "eraser_white",
    )

    for idx, obj_id in enumerate(catalog_ids):
        sc = {
            "id": f"det_{obj_id}",
            "seed": 200 + idx,
            "task": "approach",
            "robot_start": {"x": -0.12, "y": 0.0, "yaw_deg": 0.0},
            "object_id": obj_id,
            "object_pos": {"x": 0.12, "y": 0.0},
            "table_texture": "wood_oak",
            "lighting": "warm_4200k",
        }
        obs, _ = env.reset(seed=200 + idx, options={"scenario": sc})
        for _ in range(8):
            obs, _, _, _, _ = env.step(np.array([0.0, 0.0, 0.0, 0.35], dtype=np.float32))
        det = detector.detect(obs["image"], target_label=obj_id)
        assert det is not None, f"Failed to detect {obj_id}"
        assert det.label == obj_id
        assert abs(det.cx_norm) < 0.35
        assert det.area_ratio >= 0.0015

    # Empty view (object behind robot) must not trigger false positives on sky or wood_oak
    sc_empty = {
        "id": "empty_desk",
        "seed": 299,
        "task": "approach",
        "robot_start": {"x": -0.15, "y": 0.0, "yaw_deg": 0.0},
        "object_id": "block_blue",
        "object_pos": {"x": -0.35, "y": 0.20},
        "table_texture": "wood_oak",
        "lighting": "warm_4200k",
    }
    obs_empty, _ = env.reset(seed=299, options={"scenario": sc_empty})
    for label in ("pen_black", "mug_red", "sticky_note_yellow", "cube_orange", "block_blue"):
        assert detector.detect(obs_empty["image"], target_label=label) is None

    env.close()


def test_look_at_pid_centers_off_axis_target_and_sweeps_when_lost() -> None:
    spec = load_robot_spec("robot_spec.yaml")
    aspace = ActionSpace(spec)
    pid = LookAtPIDController(spec)
    pid.reset()
    dt_s = 1.0 / float(spec.control.policy_hz)

    # Target on left (cx_norm < 0) and below center (cy_norm > 0): pan increases, tilt increases
    det_left_low = Detection(
        label="mug_red",
        cx_norm=-0.45,
        cy_norm=0.35,
        area_ratio=0.04,
        bbox_norm=(0.2, 0.5, 0.35, 0.8),
        confidence=0.8,
    )
    act0 = pid.step(det_left_low, dt_s=dt_s)
    phys0 = aspace.denormalize(act0.reshape(1, 4))[0]
    assert act0.shape == (4,) and act0.dtype == np.float32
    assert act0[0] == 0.0 and act0[1] == 0.0
    assert phys0[2] > 0.0
    assert phys0[3] > 12.0

    # Lost target -> sweeps pan smoothly back and forth within joint bounds
    pid.reset()
    pan_history: list[float] = []
    for _ in range(90):
        act_sweep = pid.step(None, dt_s=dt_s)
        assert act_sweep.shape == (4,) and act_sweep.dtype == np.float32
        assert np.all(np.isfinite(act_sweep)) and np.all(np.abs(act_sweep) <= 1.0)
        assert act_sweep[0] == 0.0 and act_sweep[1] == 0.0
        pan_history.append(float(aspace.denormalize(act_sweep.reshape(1, 4))[0, 2]))
    assert max(pan_history) > 40.0
    assert min(pan_history) < max(pan_history) - 5.0


def test_visual_servoing_edge_backoff_stop_condition_and_fuzz_safety() -> None:
    spec = load_robot_spec("robot_spec.yaml")
    hz = float(spec.control.policy_hz)
    vs = VisualServoingApproach(spec, config=VisualServoingConfig(target_area_ratio=0.085))

    # Large centered red blob -> stops wheels
    big_red = np.zeros((224, 224, 3), dtype=np.uint8)
    big_red[70:160, 70:160] = np.array([200, 20, 20], dtype=np.uint8)
    safe_state = np.array([0.0, 15.0, 0.0, 0.0, 0.02, 0.02, 0.02, 0.02], dtype=np.float32)
    vs.reset()
    act_stop = vs.act({"image": big_red, "state": safe_state}, target_label="mug_red")
    assert act_stop[0] == 0.0 and act_stop[1] == 0.0

    # Front ToF edge -> reverse-only (<= 0), rear ToF edge -> forward-only (>= 0), both/NaN -> stop
    for tof, expected_sign in (
        (np.array([0.10, 0.02, 0.02, 0.02], dtype=np.float32), "neg"),
        (np.array([0.02, 0.10, 0.02, 0.02], dtype=np.float32), "neg"),
        (np.array([0.10, 0.10, 0.02, 0.02], dtype=np.float32), "neg"),
        (np.array([0.02, 0.02, 0.10, 0.02], dtype=np.float32), "pos"),
        (np.array([0.02, 0.02, 0.02, 0.10], dtype=np.float32), "pos"),
        (np.array([0.02, 0.02, 0.10, 0.10], dtype=np.float32), "pos"),
        (np.array([0.10, 0.02, 0.10, 0.02], dtype=np.float32), "zero"),
        (np.array([np.nan, 0.02, 0.02, 0.02], dtype=np.float32), "zero"),
    ):
        vs.reset()
        st = np.concatenate([np.zeros(4, dtype=np.float32), tof])
        act_edge = vs.act({"image": big_red, "state": st}, target_label="mug_red")
        if expected_sign == "neg":
            assert act_edge[0] <= 0.0 and act_edge[1] <= 0.0
            assert act_edge[0] < 0.0 or act_edge[1] < 0.0
        elif expected_sign == "pos":
            assert act_edge[0] >= 0.0 and act_edge[1] >= 0.0
            assert act_edge[0] > 0.0 or act_edge[1] > 0.0
        else:
            assert act_edge[0] == 0.0 and act_edge[1] == 0.0

    # Fuzz blank/white images & non-finite proprio states -> valid ActionChunk
    for img_val in (0, 255):
        for bad_state in (
            np.zeros(8, dtype=np.float32),
            np.array([np.nan, np.inf, 0.0, 0.0, 0.02, 0.02, 0.02, 0.02], dtype=np.float32),
        ):
            vs.reset()
            f_act = vs.act(
                {"image": np.full((224, 224, 3), img_val, dtype=np.uint8), "state": bad_state},
                target_label="block_blue",
            )
            assert f_act.shape == (4,) and f_act.dtype == np.float32
            assert np.all(np.isfinite(f_act)) and np.all(np.abs(f_act) <= 1.0)
            ActionChunk(actions=f_act.reshape(1, 4), hz=hz).validate(spec)

    # Closed-loop rollout on rendered ApproachEnv makes clear progress without falling
    env = ApproachEnv(spec=spec, randomization="none", render_camera=True)
    sc = {
        "id": "vs_rollout",
        "seed": 31,
        "task": "approach",
        "robot_start": {"x": -0.14, "y": -0.03, "yaw_deg": 10.0},
        "object_id": "block_blue",
        "object_pos": {"x": 0.14, "y": 0.01},
        "table_texture": "wood_oak",
        "lighting": "warm_4200k",
    }
    obs, info = env.reset(seed=31, options={"scenario": sc})
    vs.reset()
    start_dist = float(
        np.linalg.norm(
            info["privileged"]["robot_pos_xyz"][:2]
            - info["privileged"]["objects"]["block_blue"][:2]
        )
    )
    min_dist = start_dist
    for _ in range(90):
        act = vs.act(obs, target_label="block_blue")
        obs, _, term, trunc, info = env.step(act)
        min_dist = min(min_dist, float(info["distance_m"]))
        assert info["privileged"]["robot_on_table"] is True
        if term or trunc:
            break
    env.close()
    assert min_dist < start_dist - 0.10
