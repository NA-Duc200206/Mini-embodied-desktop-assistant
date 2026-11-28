from pathlib import Path

import pytest

from interface.spec import RobotSpec, load_robot_spec

ROOT = Path(__file__).resolve().parent.parent


def test_load_default_robot_spec() -> None:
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
    assert spec.joint_by_name("neck_pan").range_deg == (-90.0, 90.0)
    assert spec.joint_by_name("neck_tilt").range_deg == (-30.0, 45.0)


def test_scale_updates_geometry_and_tof_positions() -> None:
    base_spec = load_robot_spec(ROOT / "robot_spec.yaml")
    scaled_spec = base_spec.model_copy(update={"scale": 1.3})
    assert scaled_spec.scaled_body().length_m == pytest.approx(base_spec.body.length_m * 1.3)
    assert scaled_spec.scaled_body().width_m == pytest.approx(base_spec.body.width_m * 1.3)
    assert scaled_spec.scaled_body().height_m == pytest.approx(base_spec.body.height_m * 1.3)
    pos_1 = base_spec.edge_sensor_positions_m()
    pos_13 = scaled_spec.edge_sensor_positions_m()
    assert len(pos_1) == 4 and len(pos_13) == 4
    assert abs(pos_13[0][0]) == pytest.approx(abs(pos_1[0][0]) * 1.3)
    assert abs(pos_13[0][1]) == pytest.approx(abs(pos_1[0][1]) * 1.3)
    assert pos_13[0][2] == pytest.approx(pos_1[0][2] * 1.3)
    assert scaled_spec.scaled_body().com_offset_m == pytest.approx(
        tuple(c * 1.3 for c in base_spec.body.com_offset_m)
    )
    # Original spec must remain unmutated
    assert base_spec.scale == pytest.approx(1.0)


def test_rejects_invalid_spec_constraints() -> None:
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

    raw_arm = spec.model_dump()
    raw_arm["arm"]["policy_enabled"] = True
    with pytest.raises(ValueError):
        RobotSpec.model_validate(raw_arm)
