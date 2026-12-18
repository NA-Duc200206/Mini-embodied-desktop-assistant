"""Parameterized MuJoCo desk scene builder and ToF sensor reading parser."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from interface.spec import RobotSpec
from sim.mjcf.builder import (
    build_robot_actuators_and_sensors_xml,
    build_robot_body_xml,
    robot_standing_z,
)

ObjectKind = Literal["block", "mug", "pen", "sticky_note"]
_SUPPORTED_KINDS: frozenset[str] = frozenset({"block", "mug", "pen", "sticky_note"})
_MIN_INERTIA = 1e-7


@dataclass(frozen=True)
class DeskConfig:
    length_x_m: float = 0.80
    width_y_m: float = 0.60
    height_m: float = 0.72
    thickness_m: float = 0.03
    friction: float = 0.8
    rgba: tuple[float, float, float, float] = (0.76, 0.60, 0.42, 1.0)


@dataclass(frozen=True)
class TableObjectSpec:
    id: str
    kind: ObjectKind
    pos_xy: tuple[float, float]
    mass_kg: float = 0.04
    friction: float = 0.5
    rgba: tuple[float, float, float, float] = (0.85, 0.2, 0.2, 1.0)


@dataclass(frozen=True)
class GoalZoneSpec:
    pos_xy: tuple[float, float]
    radius_m: float = 0.04
    rgba: tuple[float, float, float, float] = (0.15, 0.82, 0.35, 0.65)


def _fmt_vec(values: tuple[float, ...]) -> str:
    return " ".join(f"{v:.6g}" for v in values)


def _box_inertia(mass: float, lx: float, ly: float, lz: float) -> tuple[float, float, float]:
    return (
        max(mass * (ly * ly + lz * lz) / 12.0, _MIN_INERTIA),
        max(mass * (lx * lx + lz * lz) / 12.0, _MIN_INERTIA),
        max(mass * (lx * lx + ly * ly) / 12.0, _MIN_INERTIA),
    )


def _cylinder_inertia(mass: float, radius: float, height: float) -> tuple[float, float, float]:
    ixy = max(mass * (3.0 * radius * radius + height * height) / 12.0, _MIN_INERTIA)
    izz = max(0.5 * mass * radius * radius, _MIN_INERTIA)
    return (ixy, ixy, izz)


def parse_tof_readings(raw_sensordata: np.ndarray, spec: RobotSpec) -> np.ndarray:
    """Normalize raw MuJoCo ToF rangefinder outputs (`-1.0` / non-finite -> `range_m[1]`)."""
    arr = np.asarray(raw_sensordata, dtype=np.float32)
    if arr.shape != (4,):
        raise ValueError(f"Expected 4 ToF readings, got shape {arr.shape}")

    min_range = np.float32(spec.sensors.edge_tof.range_m[0])
    max_range = np.float32(spec.sensors.edge_tof.range_m[1])
    invalid_mask = (~np.isfinite(arr)) | (arr < 0.0)
    cleaned = np.where(invalid_mask, max_range, arr)
    near_surface = np.isfinite(arr) & (arr > 0.0) & (arr < min_range)
    cleaned = np.where(near_surface, min_range, cleaned)
    return np.minimum(cleaned, max_range).astype(np.float32, copy=False)


def _build_object_xml(obj: TableObjectSpec, table_top_z: float) -> str:
    if obj.kind not in _SUPPORTED_KINDS:
        raise ValueError(f"Unsupported object kind '{obj.kind}' for '{obj.id}'")

    rgba_str = _fmt_vec(obj.rgba)
    friction_str = f"{obj.friction:.6g} 0.005 0.0001"
    clearance = 0.0005

    if obj.kind == "block":
        half = (0.02, 0.02, 0.02)
        center_z = table_top_z + half[2] + clearance
        inertia = _box_inertia(obj.mass_kg, 2.0 * half[0], 2.0 * half[1], 2.0 * half[2])
        geom_xml = (
            f'<geom name="obj_{obj.id}_geom" type="box" size="{_fmt_vec(half)}" '
            f'friction="{friction_str}" rgba="{rgba_str}"/>'
        )
    elif obj.kind == "mug":
        radius, half_h = 0.018, 0.035
        center_z = table_top_z + half_h + clearance
        inertia = _cylinder_inertia(obj.mass_kg, radius, 2.0 * half_h)
        geom_xml = (
            f'<geom name="obj_{obj.id}_geom" type="cylinder" size="{radius:.6g} {half_h:.6g}" '
            f'friction="{friction_str}" rgba="{rgba_str}"/>'
        )
    elif obj.kind == "pen":
        radius, half_len = 0.005, 0.06
        center_z = table_top_z + radius + clearance
        inertia = _box_inertia(obj.mass_kg, 2.0 * radius, 2.0 * half_len, 2.0 * radius)
        pen_friction_str = f"{obj.friction:.6g} 0.005 0.015"
        geom_xml = (
            f'<geom name="obj_{obj.id}_geom" type="capsule" condim="6" '
            f'fromto="0 -{half_len:.6g} 0 0 {half_len:.6g} 0" size="{radius:.6g}" '
            f'friction="{pen_friction_str}" rgba="{rgba_str}"/>'
        )
    else:  # sticky_note
        half = (0.019, 0.019, 0.003)
        center_z = table_top_z + half[2] + clearance
        inertia = _box_inertia(obj.mass_kg, 2.0 * half[0], 2.0 * half[1], 2.0 * half[2])
        geom_xml = (
            f'<geom name="obj_{obj.id}_geom" type="box" size="{_fmt_vec(half)}" '
            f'friction="{friction_str}" rgba="{rgba_str}"/>'
        )

    pos_str = _fmt_vec((obj.pos_xy[0], obj.pos_xy[1], center_z))
    return (
        f'    <body name="obj_{obj.id}" pos="{pos_str}">\n'
        f'      <freejoint name="obj_{obj.id}_freejoint"/>\n'
        f'      <inertial pos="0 0 0" mass="{obj.mass_kg:.6g}" '
        f'diaginertia="{_fmt_vec(inertia)}"/>\n'
        f"      {geom_xml}\n"
        "    </body>"
    )


def build_desk_scene_mjcf(
    robot_spec: RobotSpec,
    desk: DeskConfig | None = None,
    objects: list[TableObjectSpec] | None = None,
    goal_zone: GoalZoneSpec | None = None,
    robot_start_xy: tuple[float, float] = (-0.18, 0.0),
    robot_start_yaw_deg: float = 0.0,
) -> str:
    """Build complete MuJoCo XML for a desk with real drop-off edges, objects, and robot."""
    desk_cfg = desk or DeskConfig()
    obj_list = objects or []

    seen_ids: set[str] = set()
    for obj in obj_list:
        if obj.id in seen_ids:
            raise ValueError(f"Duplicate object id: '{obj.id}'")
        seen_ids.add(obj.id)

    half_x = 0.5 * desk_cfg.length_x_m
    half_y = 0.5 * desk_cfg.width_y_m
    half_t = 0.5 * desk_cfg.thickness_m
    top_center_z = desk_cfg.height_m - half_t
    desk_friction = f"{desk_cfg.friction:.6g} 0.005 0.0001"

    leg_half_h = 0.5 * (desk_cfg.height_m - desk_cfg.thickness_m)
    leg_x = max(0.0, half_x - 0.05)
    leg_y = max(0.0, half_y - 0.05)
    leg_positions = (
        ("leg_fl", leg_x, leg_y),
        ("leg_fr", leg_x, -leg_y),
        ("leg_rl", -leg_x, leg_y),
        ("leg_rr", -leg_x, -leg_y),
    )
    legs_xml = "\n".join(
        f'      <geom name="desk_{lname}" type="cylinder" '
        f'pos="{lx:.6g} {ly:.6g} {leg_half_h:.6g}" size="0.02 {leg_half_h:.6g}" '
        'rgba="0.28 0.28 0.30 1"/>'
        for lname, lx, ly in leg_positions
    )

    goal_xml = ""
    if goal_zone is not None:
        gz_pos = (goal_zone.pos_xy[0], goal_zone.pos_xy[1], desk_cfg.height_m + 0.0005)
        goal_xml = (
            f'    <geom name="goal_zone_marker" type="cylinder" pos="{_fmt_vec(gz_pos)}" '
            f'size="{goal_zone.radius_m:.6g} 0.0005" contype="0" conaffinity="0" '
            f'rgba="{_fmt_vec(goal_zone.rgba)}"/>\n'
        )

    objects_xml = "\n".join(_build_object_xml(obj, desk_cfg.height_m) for obj in obj_list)
    if objects_xml:
        objects_xml = f"{objects_xml}\n"

    robot_z = desk_cfg.height_m + robot_standing_z(robot_spec)
    robot_body_xml = build_robot_body_xml(
        robot_spec,
        start_pos=(robot_start_xy[0], robot_start_xy[1], robot_z),
        start_yaw_deg=robot_start_yaw_deg,
    )
    act_sensors_xml = build_robot_actuators_and_sensors_xml(robot_spec)
    cam_h, cam_w = robot_spec.sensors.head_camera.resolution

    return (
        f'<mujoco model="{robot_spec.name}_desk_scene">\n'
        '  <compiler angle="radian" autolimits="true"/>\n'
        '  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>\n'
        "  <visual>\n"
        f'    <global offwidth="{cam_w}" offheight="{cam_h}"/>\n'
        "  </visual>\n"
        "  <worldbody>\n"
        '    <light pos="0.4 0.3 2.0" dir="-0.2 -0.15 -1.0" directional="true"/>\n'
        '    <geom name="room_floor" type="plane" size="3 3 0.05" '
        'friction="0.8 0.005 0.0001" rgba="0.88 0.88 0.86 1"/>\n'
        '    <body name="desk_table" pos="0 0 0">\n'
        f'      <geom name="desk_top" type="box" pos="0 0 {top_center_z:.6g}" '
        f'size="{half_x:.6g} {half_y:.6g} {half_t:.6g}" '
        f'friction="{desk_friction}" rgba="{_fmt_vec(desk_cfg.rgba)}"/>\n'
        f"{legs_xml}\n"
        "    </body>\n"
        f"{goal_xml}"
        f"{objects_xml}"
        f"{robot_body_xml}\n"
        "  </worldbody>\n"
        f"{act_sensors_xml}\n"
        "</mujoco>"
    )
