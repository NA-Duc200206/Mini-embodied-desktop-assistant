"""Tests for Phase 1 simulation verification benchmarks and DoD reports."""

from __future__ import annotations

from pathlib import Path

from scripts.verify_simulation import (
    run_camera_fov_audit,
    run_reset_stress_test,
    run_tip_over_and_torque_audit,
)

ROOT = Path(__file__).resolve().parent.parent


def test_tip_over_stability_and_joint_torque_audit() -> None:
    report = run_tip_over_and_torque_audit()
    assert report["max_tilt_deg"] < 20.0
    assert report["robot_on_table"] is True
    for joint in (
        "wheel_fl",
        "wheel_fr",
        "wheel_rl",
        "wheel_rr",
        "neck_pan",
        "neck_tilt",
        "arm_shoulder",
        "arm_elbow",
    ):
        assert report["peak_torques_nm"][joint] >= 0.0


def test_100_fast_random_resets_no_errors() -> None:
    res = run_reset_stress_test(num_resets=100)
    assert res["errors"] == 0
    assert res["nan_count"] == 0


def test_camera_fov_sees_object_and_table() -> None:
    res = run_camera_fov_audit()
    assert res["sees_nearby_object"] is True
    assert res["sees_table_edge_on_tilt"] is True
    assert res["neutral_image_std"] > 1.0


def test_verification_reports_exist_and_have_required_sections() -> None:
    torques_md = (ROOT / "experiments" / "joint_torques.md").read_text(encoding="utf-8")
    assert "neck_pan" in torques_md
    assert "arm_shoulder" in torques_md
    assert "2×" in torques_md or "2x" in torques_md

    phase1_md = (ROOT / "experiments" / "phase1_report.md").read_text(encoding="utf-8")
    for heading in (
        "## 1. Việc đã làm",
        "## 2. Kết quả đo",
        "## 3. Vấn đề gặp phải",
        "## 4. Quyết định đã đưa ra",
        "## 5. Rủi ro mới",
        "## 6. Xác nhận DoD",
    ):
        assert heading in phase1_md
