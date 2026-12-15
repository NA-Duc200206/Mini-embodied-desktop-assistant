"""Tests for dynamic MJCF generation from `robot_spec.yaml`."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from interface.spec import load_robot_spec
from sim.mjcf.builder import (
    MJCF_JOINT_NAMES,
    TOF_SENSOR_NAMES,
    TOF_SITE_NAMES,
    build_robot_actuators_and_sensors_xml,
    build_robot_body_xml,
    build_standalone_robot_mjcf,
    robot_standing_z,
)


def test_mjcf_compiles_and_matches_spec_mass_and_joints() -> None:
    spec = load_robot_spec("robot_spec.yaml")
    xml = build_standalone_robot_mjcf(spec)
    model = mujoco.MjModel.from_xml_string(xml)

    assert sum(model.body_mass[1:]) == pytest.approx(spec.body.mass_kg, rel=1e-2)

    for name in MJCF_JOINT_NAMES:
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) >= 0

    for idx, sname in enumerate(TOF_SENSOR_NAMES):
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, sname)
        assert sid == idx

    for site_name in TOF_SITE_NAMES:
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name) >= 0

    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "head_camera")
    assert cam_id >= 0
    assert model.cam_fovy[cam_id] == pytest.approx(spec.sensors.head_camera.fov_deg, abs=1.0)


def test_mjcf_scales_geometry_with_spec_scale() -> None:
    spec1 = load_robot_spec("robot_spec.yaml")
    spec13 = spec1.model_copy(update={"scale": 1.3})

    m1 = mujoco.MjModel.from_xml_string(build_standalone_robot_mjcf(spec1))
    m13 = mujoco.MjModel.from_xml_string(build_standalone_robot_mjcf(spec13))

    s1 = mujoco.mj_name2id(m1, mujoco.mjtObj.mjOBJ_SITE, "tof_site_fl")
    s13 = mujoco.mj_name2id(m13, mujoco.mjtObj.mjOBJ_SITE, "tof_site_fl")
    assert m13.site_pos[s13][0] == pytest.approx(m1.site_pos[s1][0] * 1.3, rel=1e-3)
    assert m13.site_pos[s13][1] == pytest.approx(m1.site_pos[s1][1] * 1.3, rel=1e-3)
    assert sum(m13.body_mass[1:]) == pytest.approx(spec13.body.mass_kg, rel=1e-2)


def test_standalone_robot_settles_on_floor_and_tof_reads_ground_clearance() -> None:
    spec = load_robot_spec("robot_spec.yaml")
    model = mujoco.MjModel.from_xml_string(build_standalone_robot_mjcf(spec))
    data = mujoco.MjData(model)

    for _ in range(100):
        mujoco.mj_step(model, data)

    assert np.all(np.isfinite(data.qpos))
    assert np.all(np.isfinite(data.qvel))

    tof = data.sensordata[:4]
    assert np.all(np.isfinite(tof))
    assert np.all(tof > spec.sensors.edge_tof.range_m[0])
    assert np.all(tof < spec.sensors.edge_tof.edge_threshold_m)


def test_robot_body_xml_respects_start_pos_and_yaw() -> None:
    spec = load_robot_spec("robot_spec.yaml")
    z = robot_standing_z(spec)
    body_xml = build_robot_body_xml(spec, start_pos=(0.2, -0.1, z), start_yaw_deg=90.0)
    act_sensor_xml = build_robot_actuators_and_sensors_xml(spec)
    xml = (
        '<mujoco model="wrap">'
        '<compiler angle="radian" autolimits="true"/>'
        "<worldbody>"
        '<geom name="floor" type="plane" size="2 2 0.05"/>'
        f"{body_xml}"
        "</worldbody>"
        f"{act_sensor_xml}"
        "</mujoco>"
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot_base")
    assert base_id >= 0
    assert data.xpos[base_id][0] == pytest.approx(0.2, abs=1e-5)
    assert data.xpos[base_id][1] == pytest.approx(-0.1, abs=1e-5)
    assert data.xpos[base_id][2] == pytest.approx(z, abs=1e-5)

    expected_w = math.cos(math.radians(90.0) / 2.0)
    expected_z = math.sin(math.radians(90.0) / 2.0)
    assert data.xquat[base_id][0] == pytest.approx(expected_w, abs=1e-5)
    assert data.xquat[base_id][3] == pytest.approx(expected_z, abs=1e-5)
