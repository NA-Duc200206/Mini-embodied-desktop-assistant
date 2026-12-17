"""Dynamic MuJoCo XML (MJCF) builder driven by `robot_spec.yaml`."""

from __future__ import annotations

import math

from interface.spec import RobotSpec

MJCF_JOINT_NAMES: tuple[str, ...] = (
    "wheel_fl",
    "wheel_fr",
    "wheel_rl",
    "wheel_rr",
    "neck_pan",
    "neck_tilt",
    "arm_shoulder",
    "arm_elbow",
)

TOF_SENSOR_NAMES: tuple[str, str, str, str] = (
    "edge_tof_fl",
    "edge_tof_fr",
    "edge_tof_rl",
    "edge_tof_rr",
)

TOF_SITE_NAMES: tuple[str, str, str, str] = (
    "tof_site_fl",
    "tof_site_fr",
    "tof_site_rl",
    "tof_site_rr",
)

_MIN_INERTIA = 1e-7


def _box_inertia(mass: float, lx: float, ly: float, lz: float) -> tuple[float, float, float]:
    ixx = max(mass * (ly * ly + lz * lz) / 12.0, _MIN_INERTIA)
    iyy = max(mass * (lx * lx + lz * lz) / 12.0, _MIN_INERTIA)
    izz = max(mass * (lx * lx + ly * ly) / 12.0, _MIN_INERTIA)
    return (ixx, iyy, izz)


def _wheel_inertia(mass: float, radius: float, width: float) -> tuple[float, float, float]:
    # Wheel axis is aligned with local Y.
    ixz = max(mass * (3.0 * radius * radius + width * width) / 12.0, _MIN_INERTIA)
    iyy = max(0.5 * mass * radius * radius, _MIN_INERTIA)
    return (ixz, iyy, ixz)


def _fmt_vec(values: tuple[float, ...]) -> str:
    return " ".join(f"{v:.6g}" for v in values)


def _joint_range_rad(spec: RobotSpec, name: str) -> tuple[tuple[float, float], float]:
    joint = spec.joint_by_name(name)
    return (
        (math.radians(joint.range_deg[0]), math.radians(joint.range_deg[1])),
        joint.max_torque_nm,
    )


def robot_standing_z(spec: RobotSpec) -> float:
    """Return initial `robot_base` world Z so wheels rest cleanly on the Z=0 surface."""
    sb = spec.scaled_body()
    ground_clearance = 0.012 * spec.scale
    return 0.5 * sb.height_m + ground_clearance


def build_robot_body_xml(
    spec: RobotSpec,
    start_pos: tuple[float, float, float] = (0.0, 0.0, 0.05),
    start_yaw_deg: float = 0.0,
) -> str:
    """Build the `<body name="robot_base">...</body>` MJCF fragment from `RobotSpec`."""
    s = spec.scale
    sb = spec.scaled_body()
    total_mass = sb.mass_kg

    # Mass split sums to 100% of `spec.body.mass_kg` (no double counting).
    chassis_mass = 0.76 * total_mass
    wheel_mass = 0.015 * total_mass  # 4 * 0.015 = 0.06
    neck_yaw_mass = 0.02 * total_mass
    head_mass = 0.12 * total_mass  # neck + head = 0.14
    arm_upper_mass = 0.02 * total_mass
    arm_forearm_mass = 0.02 * total_mass  # arm = 0.04

    z_bottom = -0.5 * sb.height_m
    ground_clearance = 0.012 * s

    chassis_bottom_offset = 0.002 * s
    chassis_h = 0.60 * sb.height_m
    chassis_center_z = z_bottom + chassis_bottom_offset + 0.5 * chassis_h
    chassis_top_z = z_bottom + chassis_bottom_offset + chassis_h
    chassis_width_m = 0.60 * sb.width_m
    chassis_inertia = _box_inertia(chassis_mass, sb.length_m, chassis_width_m, chassis_h)
    chassis_half = (0.5 * sb.length_m, 0.5 * chassis_width_m, 0.5 * chassis_h)
    pusher_clearance = 0.0015 * s
    pusher_h = ground_clearance + chassis_bottom_offset - pusher_clearance
    pusher_pos = (
        0.44 * sb.length_m,
        0.0,
        z_bottom - ground_clearance + pusher_clearance + 0.5 * pusher_h,
    )
    pusher_half = (0.002 * s, 0.39 * sb.width_m, 0.5 * pusher_h)

    wheel_r = 0.5 * spec.base.wheel_diameter_m * s
    wheel_w = 0.008 * s
    wheel_x = 0.30 * sb.length_m
    wheel_y = 0.38 * sb.width_m
    wheel_z = z_bottom + wheel_r - ground_clearance
    wheel_inertia = _wheel_inertia(wheel_mass, wheel_r, wheel_w)
    wheel_friction = f"{spec.base.wheel_friction:.6g} 0.005 0.0001"

    wheel_specs = (
        ("wheel_fl", wheel_x, wheel_y),
        ("wheel_fr", wheel_x, -wheel_y),
        ("wheel_rl", -wheel_x, wheel_y),
        ("wheel_rr", -wheel_x, -wheel_y),
    )

    neck_pan_range, _ = _joint_range_rad(spec, "neck_pan")
    neck_tilt_range, _ = _joint_range_rad(spec, "neck_tilt")
    arm_shoulder_range, _ = _joint_range_rad(spec, "arm_shoulder")
    arm_elbow_range, _ = _joint_range_rad(spec, "arm_elbow")

    neck_h = 0.010 * s
    neck_r = 0.012 * s
    neck_inertia = _box_inertia(neck_yaw_mass, 2.0 * neck_r, 2.0 * neck_r, neck_h)

    head_lx = 0.48 * sb.length_m
    head_ly = 0.65 * sb.width_m
    head_lz = max(0.24 * sb.height_m, sb.height_m - chassis_h - neck_h - chassis_bottom_offset)
    head_inertia = _box_inertia(head_mass, head_lx, head_ly, head_lz)
    head_half = (0.5 * head_lx, 0.5 * head_ly, 0.5 * head_lz)
    screen_pos = (0.5 * head_lx + 0.0005 * s, 0.0, 0.42 * head_lz)
    screen_half = (0.0008 * s, 0.38 * head_ly, 0.28 * head_lz)
    cam_pos = (0.5 * head_lx + 0.002 * s, 0.0, 0.55 * head_lz)
    cam_fov = spec.sensors.head_camera.fov_deg

    arm_mount_x = 0.0
    arm_mount_y = -(0.5 * chassis_width_m + 0.005 * s)
    arm_mount_z = chassis_center_z + 0.18 * chassis_h
    arm_upper_len = 0.25 * sb.height_m
    arm_forearm_len = 0.22 * sb.height_m
    arm_radius = 0.004 * s
    arm_upper_inertia = _box_inertia(
        arm_upper_mass, 2.0 * arm_radius, 2.0 * arm_radius, arm_upper_len
    )
    arm_forearm_inertia = _box_inertia(
        arm_forearm_mass, 2.0 * arm_radius, 2.0 * arm_radius, arm_forearm_len
    )

    half_yaw = 0.5 * math.radians(start_yaw_deg)
    quat = (math.cos(half_yaw), 0.0, 0.0, math.sin(half_yaw))

    tof_coords = spec.edge_sensor_positions_m()
    tof_sites_xml = "\n".join(
        f'      <site name="{site_name}" pos="{_fmt_vec(coord)}" '
        f'zaxis="0 0 -1" size="{0.003 * s:.6g}" rgba="0.1 0.9 0.2 0.8"/>'
        for site_name, coord in zip(TOF_SITE_NAMES, tof_coords, strict=True)
    )

    wheel_quat = "0.70710678 0.70710678 0 0"
    wheels_xml = "\n".join(
        f'      <body name="{wname}" pos="{wx:.6g} {wy:.6g} {wheel_z:.6g}">\n'
        f'        <inertial pos="0 0 0" mass="{wheel_mass:.6g}" '
        f'diaginertia="{_fmt_vec(wheel_inertia)}"/>\n'
        f'        <joint name="{wname}" type="hinge" axis="0 1 0" damping="1e-4" '
        'armature="1e-4"/>\n'
        f'        <geom name="{wname}_geom" type="cylinder" '
        f'size="{wheel_r:.6g} {0.5 * wheel_w:.6g}" quat="{wheel_quat}" '
        f'friction="{wheel_friction}" rgba="0.15 0.15 0.18 1"/>\n'
        "      </body>"
        for wname, wx, wy in wheel_specs
    )

    return (
        f'    <body name="robot_base" pos="{_fmt_vec(start_pos)}" quat="{_fmt_vec(quat)}">\n'
        '      <freejoint name="robot_freejoint"/>\n'
        f'      <inertial pos="{_fmt_vec(sb.com_offset_m)}" mass="{chassis_mass:.6g}" '
        f'diaginertia="{_fmt_vec(chassis_inertia)}"/>\n'
        f'      <geom name="chassis_geom" type="box" pos="0 0 {chassis_center_z:.6g}" '
        f'size="{_fmt_vec(chassis_half)}" rgba="0.92 0.93 0.95 1"/>\n'
        f'      <geom name="front_pusher_geom" type="box" pos="{_fmt_vec(pusher_pos)}" '
        f'size="{_fmt_vec(pusher_half)}" friction="0.3 0.005 0.0001" '
        'rgba="0.25 0.28 0.32 1"/>\n'
        f"{tof_sites_xml}\n"
        f"{wheels_xml}\n"
        f'      <body name="neck_yaw_link" pos="{0.10 * sb.length_m:.6g} 0 {chassis_top_z:.6g}">\n'
        f'        <inertial pos="0 0 {0.5 * neck_h:.6g}" mass="{neck_yaw_mass:.6g}" '
        f'diaginertia="{_fmt_vec(neck_inertia)}"/>\n'
        '        <joint name="neck_pan" type="hinge" axis="0 0 1" limited="true" '
        f'range="{_fmt_vec(neck_pan_range)}" damping="0.01" armature="1e-4"/>\n'
        f'        <geom name="neck_geom" type="cylinder" pos="0 0 {0.5 * neck_h:.6g}" '
        f'size="{neck_r:.6g} {0.5 * neck_h:.6g}" rgba="0.25 0.28 0.32 1"/>\n'
        f'        <body name="head" pos="0 0 {neck_h:.6g}">\n'
        f'          <inertial pos="0 0 {0.5 * head_lz:.6g}" mass="{head_mass:.6g}" '
        f'diaginertia="{_fmt_vec(head_inertia)}"/>\n'
        '          <joint name="neck_tilt" type="hinge" axis="0 1 0" limited="true" '
        f'range="{_fmt_vec(neck_tilt_range)}" damping="0.01" armature="1e-4"/>\n'
        f'          <geom name="head_geom" type="box" pos="0 0 {0.5 * head_lz:.6g}" '
        f'size="{_fmt_vec(head_half)}" rgba="0.2 0.24 0.30 1"/>\n'
        f'          <geom name="face_screen_geom" type="box" pos="{_fmt_vec(screen_pos)}" '
        f'size="{_fmt_vec(screen_half)}" contype="0" conaffinity="0" '
        'rgba="0.12 0.55 0.95 1"/>\n'
        f'          <camera name="head_camera" pos="{_fmt_vec(cam_pos)}" '
        f'xyaxes="0 -1 0 0 0 1" fovy="{cam_fov:.6g}"/>\n'
        "        </body>\n"
        "      </body>\n"
        f'      <body name="arm_upper" '
        f'pos="{arm_mount_x:.6g} {arm_mount_y:.6g} {arm_mount_z:.6g}">\n'
        f'        <inertial pos="0 0 {0.5 * arm_upper_len:.6g}" mass="{arm_upper_mass:.6g}" '
        f'diaginertia="{_fmt_vec(arm_upper_inertia)}"/>\n'
        '        <joint name="arm_shoulder" type="hinge" axis="0 1 0" limited="true" '
        f'range="{_fmt_vec(arm_shoulder_range)}" damping="0.005" armature="1e-4"/>\n'
        '        <geom name="arm_upper_geom" type="capsule" '
        f'fromto="0 0 0 0 0 {arm_upper_len:.6g}" size="{arm_radius:.6g}" '
        'rgba="0.75 0.78 0.82 1"/>\n'
        f'        <body name="arm_forearm" pos="0 0 {arm_upper_len:.6g}">\n'
        f'          <inertial pos="{0.5 * arm_forearm_len:.6g} 0 0" '
        f'mass="{arm_forearm_mass:.6g}" diaginertia="{_fmt_vec(arm_forearm_inertia)}"/>\n'
        '          <joint name="arm_elbow" type="hinge" axis="0 1 0" limited="true" '
        f'range="{_fmt_vec(arm_elbow_range)}" damping="0.005" armature="1e-4"/>\n'
        '          <geom name="arm_forearm_geom" type="capsule" '
        f'fromto="0 0 0 {arm_forearm_len:.6g} 0 0" size="{0.85 * arm_radius:.6g}" '
        'rgba="0.85 0.45 0.2 1"/>\n'
        "        </body>\n"
        "      </body>\n"
        "    </body>"
    )


def build_robot_actuators_and_sensors_xml(spec: RobotSpec) -> str:
    """Build `<actuator>` and `<sensor>` blocks matching `RobotSpec` limits."""
    max_w = spec.base.max_wheel_speed_rad_s
    pan_range, pan_torque = _joint_range_rad(spec, "neck_pan")
    tilt_range, tilt_torque = _joint_range_rad(spec, "neck_tilt")
    shoulder_range, shoulder_torque = _joint_range_rad(spec, "arm_shoulder")
    elbow_range, elbow_torque = _joint_range_rad(spec, "arm_elbow")

    tof_cutoff = spec.sensors.edge_tof.range_m[1]
    tof_sensors_xml = "\n".join(
        f'    <rangefinder name="{sname}" site="{site_name}" cutoff="{tof_cutoff:.6g}"/>'
        for sname, site_name in zip(TOF_SENSOR_NAMES, TOF_SITE_NAMES, strict=True)
    )

    wheel_actuators_xml = "\n".join(
        f'    <velocity name="act_{wname}" joint="{wname}" kv="0.05" '
        f'ctrlrange="-{max_w:.6g} {max_w:.6g}" forcerange="-0.15 0.15"/>'
        for wname in ("wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr")
    )

    pos_actuators = (
        ("act_neck_pan", "neck_pan", "0.8", pan_range, pan_torque),
        ("act_neck_tilt", "neck_tilt", "0.8", tilt_range, tilt_torque),
        ("act_arm_shoulder", "arm_shoulder", "1.5", shoulder_range, shoulder_torque),
        ("act_arm_elbow", "arm_elbow", "1.5", elbow_range, elbow_torque),
    )
    pos_actuators_xml = "\n".join(
        f'    <position name="{aname}" joint="{jname}" kp="{kp}" '
        f'ctrlrange="{_fmt_vec(jrange)}" forcerange="-{torque:.6g} {torque:.6g}"/>'
        for aname, jname, kp, jrange, torque in pos_actuators
    )

    return (
        "  <actuator>\n"
        f"{wheel_actuators_xml}\n"
        f"{pos_actuators_xml}\n"
        "  </actuator>\n"
        "  <sensor>\n"
        f"{tof_sensors_xml}\n"
        "  </sensor>"
    )


def build_standalone_robot_mjcf(spec: RobotSpec) -> str:
    """Build a complete standalone MJCF model on a flat floor for independent testing."""
    cam_h, cam_w = spec.sensors.head_camera.resolution
    body_xml = build_robot_body_xml(spec, start_pos=(0.0, 0.0, robot_standing_z(spec)))
    act_sensors_xml = build_robot_actuators_and_sensors_xml(spec)

    return (
        f'<mujoco model="{spec.name}">\n'
        '  <compiler angle="radian" autolimits="true"/>\n'
        '  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>\n'
        "  <visual>\n"
        f'    <global offwidth="{cam_w}" offheight="{cam_h}"/>\n'
        "  </visual>\n"
        "  <worldbody>\n"
        '    <light pos="0.5 0.5 1.5" dir="-0.3 -0.3 -1.0" directional="true"/>\n'
        '    <geom name="floor" type="plane" size="2 2 0.05" '
        'friction="0.8 0.005 0.0001" rgba="0.85 0.85 0.82 1"/>\n'
        f"{body_xml}\n"
        "  </worldbody>\n"
        f"{act_sensors_xml}\n"
        "</mujoco>"
    )
