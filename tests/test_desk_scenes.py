"""Tests for parameterized MuJoCo desk scenes, objects, and ToF parsing."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from interface.spec import load_robot_spec
from sim.scenes.desk import (
    DeskConfig,
    GoalZoneSpec,
    TableObjectSpec,
    build_desk_scene_mjcf,
    parse_tof_readings,
)


def test_robot_rests_on_table_and_tof_detects_surface_vs_dropoff() -> None:
    spec = load_robot_spec("robot_spec.yaml")
    desk = DeskConfig(length_x_m=0.80, width_y_m=0.60)
    objs = [
        TableObjectSpec(id="mug_red", kind="mug", pos_xy=(0.10, 0.0)),
        TableObjectSpec(id="pen_black", kind="pen", pos_xy=(0.12, 0.10)),
        TableObjectSpec(id="block_blue", kind="block", pos_xy=(0.05, -0.10)),
        TableObjectSpec(id="note_yellow", kind="sticky_note", pos_xy=(0.15, -0.05)),
    ]
    xml = build_desk_scene_mjcf(
        spec,
        desk=desk,
        objects=objs,
        goal_zone=GoalZoneSpec(pos_xy=(0.24, 0.0), radius_m=0.04),
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    for _ in range(100):
        mujoco.mj_step(model, data)

    assert np.all(np.isfinite(data.qpos))
    assert np.all(np.isfinite(data.qvel))

    tof_on_table = parse_tof_readings(data.sensordata[:4], spec)
    assert np.all(tof_on_table >= spec.sensors.edge_tof.range_m[0])
    assert np.all(tof_on_table <= spec.sensors.edge_tof.edge_threshold_m)

    # Robot nose overhangs front desk edge (+X > 0.40 m) -> FL/FR must trigger drop-off!
    xml_edge = build_desk_scene_mjcf(
        spec,
        desk=desk,
        robot_start_xy=(0.39, 0.0),
        robot_start_yaw_deg=0.0,
    )
    m_edge = mujoco.MjModel.from_xml_string(xml_edge)
    d_edge = mujoco.MjData(m_edge)
    mujoco.mj_forward(m_edge, d_edge)

    tof_edge = parse_tof_readings(d_edge.sensordata[:4], spec)
    assert np.all(tof_edge[:2] > spec.sensors.edge_tof.edge_threshold_m)
    assert np.all(tof_edge[2:] <= spec.sensors.edge_tof.edge_threshold_m)


def test_parse_tof_readings_maps_minus_one_and_non_finite_to_max_range() -> None:
    spec = load_robot_spec("robot_spec.yaml")
    max_r = spec.sensors.edge_tof.range_m[1]
    parsed = parse_tof_readings(
        np.array([-1.0, float("nan"), float("inf"), 0.015], dtype=np.float64),
        spec,
    )
    assert parsed.dtype == np.float32
    assert np.allclose(parsed, np.array([max_r, max_r, max_r, 0.015], dtype=np.float32))

    with pytest.raises(ValueError):
        parse_tof_readings(np.array([0.02, 0.02, 0.02], dtype=np.float32), spec)


def test_robot_actually_falls_off_table_when_past_edge() -> None:
    spec = load_robot_spec("robot_spec.yaml")
    desk = DeskConfig(length_x_m=0.80, width_y_m=0.60, height_m=0.72)
    xml = build_desk_scene_mjcf(
        spec,
        desk=desk,
        robot_start_xy=(0.50, 0.0),
        robot_start_yaw_deg=0.0,
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    for _ in range(150):
        mujoco.mj_step(model, data)

    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot_base")
    assert base_id >= 0
    assert data.xpos[base_id][2] < desk.height_m - 0.10


def test_desk_scene_rejects_duplicate_object_ids_and_invalid_kind() -> None:
    spec = load_robot_spec("robot_spec.yaml")
    dup_objs = [
        TableObjectSpec(id="item_1", kind="block", pos_xy=(0.0, 0.0)),
        TableObjectSpec(id="item_1", kind="mug", pos_xy=(0.1, 0.0)),
    ]
    with pytest.raises(ValueError, match="Duplicate"):
        build_desk_scene_mjcf(spec, objects=dup_objs)

    bad_obj = TableObjectSpec(id="bad", kind="invalid", pos_xy=(0.0, 0.0))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported"):
        build_desk_scene_mjcf(spec, objects=[bad_obj])
