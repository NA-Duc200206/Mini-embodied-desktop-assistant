"""Privileged-state state-machine expert controller for the `push_to(object, zone)` skill."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from interface.spec import RobotSpec
from interface.types import ActionSpace

_DEFAULT_TASKS_PATH = Path(__file__).resolve().parents[2] / "configs" / "tasks" / "tasks.yaml"


class PushPhase(StrEnum):
    """Finite-state machine phases for `PushToExpert`."""

    MOVE_TO_STAGING = "move_to_staging"
    ALIGN_BEHIND = "align_behind"
    PUSH = "push"
    RECOVER = "recover"


@dataclass(frozen=True)
class PushToExpertConfig:
    """Tuning parameters for the privileged `PushToExpert` controller."""

    staging_offset_m: float = 0.14
    avoid_radius_m: float = 0.13
    push_speed: float = 0.65
    max_cross_track_m: float = 0.055
    target_neck_tilt_deg: float = 25.0


def _wrap_angle_deg(angle_deg: float) -> float:
    return (angle_deg + 180.0) % 360.0 - 180.0


def _load_push_task_params(
    tasks_config_path: Path | str | None,
) -> tuple[float, float, float]:
    path = Path(tasks_config_path) if tasks_config_path is not None else _DEFAULT_TASKS_PATH
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    table_cfg = raw["table_default_m"]
    goal_radius_m = float(raw["tasks"]["push_to"]["success"]["goal_radius_m"])
    return float(table_cfg["length_x"]), float(table_cfg["width_y"]), goal_radius_m


class PushToExpert:
    """Privileged-state 4-phase controller that circles behind an object and pushes it to goal."""

    def __init__(
        self,
        spec: RobotSpec,
        config: PushToExpertConfig | None = None,
        tasks_config_path: Path | str | None = None,
    ) -> None:
        self._spec = spec
        self._config = config or PushToExpertConfig()
        self._action_space = ActionSpace(spec)

        table_lx, table_wy, default_goal_r = _load_push_task_params(tasks_config_path)
        self._default_goal_radius_m = default_goal_r
        # Keep robot center inside table bounds with margin for the 4 bottom ToF sensors.
        self._x_lim = max(0.10, 0.5 * table_lx - 0.065)
        self._y_lim = max(0.10, 0.5 * table_wy - 0.065)

        self._max_wheel_rad_s = float(spec.base.max_wheel_speed_rad_s)
        self._edge_threshold_m = float(spec.sensors.edge_tof.edge_threshold_m)

        pan = spec.joint_by_name("neck_pan")
        tilt = spec.joint_by_name("neck_tilt")
        self._pan_min_deg, self._pan_max_deg = float(pan.range_deg[0]), float(pan.range_deg[1])
        self._tilt_min_deg, self._tilt_max_deg = float(tilt.range_deg[0]), float(tilt.range_deg[1])

        self._phase = PushPhase.MOVE_TO_STAGING
        self._orbit_dir: float | None = None
        self._orbit_flip_cd = 0
        self._wall_sign: float | None = None
        self._recover_remaining = 0
        self._recover_wheels = (0.0, 0.0)

    @property
    def phase(self) -> PushPhase:
        """Return the active state-machine phase."""
        return self._phase

    def reset(self) -> None:
        """Reset state machine, orbit memory, and edge recovery state for a new episode."""
        self._phase = PushPhase.MOVE_TO_STAGING
        self._orbit_dir = None
        self._orbit_flip_cd = 0
        self._wall_sign = None
        self._recover_remaining = 0
        self._recover_wheels = (0.0, 0.0)

    def _encode_action(
        self,
        wl_norm: float,
        wr_norm: float,
        neck_pan_deg: float,
        neck_tilt_deg: float,
    ) -> np.ndarray:
        physical = np.array(
            [
                float(np.clip(wl_norm, -1.0, 1.0)) * self._max_wheel_rad_s,
                float(np.clip(wr_norm, -1.0, 1.0)) * self._max_wheel_rad_s,
                float(np.clip(neck_pan_deg, self._pan_min_deg, self._pan_max_deg)),
                float(np.clip(neck_tilt_deg, self._tilt_min_deg, self._tilt_max_deg)),
            ],
            dtype=np.float32,
        )
        norm = self._action_space.normalize(physical)
        return np.clip(norm, -1.0, 1.0).astype(np.float32)

    def _clamp_pt(self, x: float, y: float) -> tuple[float, float]:
        return (
            float(np.clip(x, -self._x_lim, self._x_lim)),
            float(np.clip(y, -self._y_lim, self._y_lim)),
        )

    def _margin(self, x: float, y: float) -> float:
        return min(self._x_lim - abs(x), self._y_lim - abs(y))

    def _max_ray_dist_in_bounds(
        self,
        ox: float,
        oy: float,
        dx: float,
        dy: float,
        max_d: float,
    ) -> float:
        t_max = max_d
        if abs(dx) > 1e-9:
            bound = self._x_lim if dx > 0.0 else -self._x_lim
            t_max = min(t_max, (bound - ox) / dx)
        if abs(dy) > 1e-9:
            bound = self._y_lim if dy > 0.0 else -self._y_lim
            t_max = min(t_max, (bound - oy) / dy)
        return max(0.0, t_max)

    def _handle_edge_recovery(self, state: np.ndarray) -> tuple[float, float] | None:
        if state.shape[0] < 8:
            self._phase = PushPhase.RECOVER
            self._recover_remaining = 0
            return (0.0, 0.0)

        tof = state[4:8]
        if not np.all(np.isfinite(tof)):
            self._phase = PushPhase.RECOVER
            self._recover_remaining = 0
            return (0.0, 0.0)

        fl_edge = bool(tof[0] > self._edge_threshold_m)
        fr_edge = bool(tof[1] > self._edge_threshold_m)
        rl_edge = bool(tof[2] > self._edge_threshold_m)
        rr_edge = bool(tof[3] > self._edge_threshold_m)
        front_edge = fl_edge or fr_edge
        rear_edge = rl_edge or rr_edge

        if front_edge and rear_edge:
            self._phase = PushPhase.RECOVER
            self._recover_remaining = 0
            self._recover_wheels = (0.0, 0.0)
            return (0.0, 0.0)

        if front_edge:
            self._phase = PushPhase.RECOVER
            if fl_edge and not fr_edge:
                self._recover_wheels = (-0.30, -0.60)
            elif fr_edge and not fl_edge:
                self._recover_wheels = (-0.60, -0.30)
            else:
                self._recover_wheels = (-0.50, -0.50)
            self._recover_remaining = 4
            return self._recover_wheels

        if rear_edge:
            self._phase = PushPhase.RECOVER
            if rl_edge and not rr_edge:
                self._recover_wheels = (0.60, 0.30)
            elif rr_edge and not rl_edge:
                self._recover_wheels = (0.30, 0.60)
            else:
                self._recover_wheels = (0.50, 0.50)
            self._recover_remaining = 4
            return self._recover_wheels

        if self._recover_remaining > 0:
            self._phase = PushPhase.RECOVER
            self._recover_remaining -= 1
            wheels = self._recover_wheels
            if self._recover_remaining == 0:
                self._phase = PushPhase.MOVE_TO_STAGING
                self._orbit_dir = None
            return wheels

        return None

    def _effective_push_dir_and_offset(
        self,
        ox: float,
        oy: float,
        ux_raw: float,
        uy_raw: float,
    ) -> tuple[float, float, float]:
        staging_d = self._config.staging_offset_m
        d_avail = self._max_ray_dist_in_bounds(ox, oy, -ux_raw, -uy_raw, staging_d)
        if d_avail >= 0.095:
            self._wall_sign = None
            return ux_raw, uy_raw, d_avail

        # When object sits near a table edge behind it, tilt push inward to scoop it clear.
        curr_margin = self._margin(ox, oy)
        signs: tuple[float, float] = (
            (self._wall_sign, -self._wall_sign)
            if self._wall_sign is not None
            else (1.0, -1.0)
        )
        for min_d in (0.105, 0.092, 0.070):
            per_sign: dict[float, tuple[int, float, float, float, float]] = {}
            for sign in signs:
                for deg in range(15, 130, 5):
                    rad = math.radians(sign * deg)
                    c, s = math.cos(rad), math.sin(rad)
                    cux = c * ux_raw - s * uy_raw
                    cuy = s * ux_raw + c * uy_raw
                    d_c = self._max_ray_dist_in_bounds(ox, oy, -cux, -cuy, staging_d)
                    if d_c < min_d:
                        continue
                    next_ox, next_oy = ox + 0.08 * cux, oy + 0.08 * cuy
                    next_m = self._margin(next_ox, next_oy)
                    if next_m < min(curr_margin, 0.015):
                        continue
                    center_dot = -(ox * cux + oy * cuy)
                    score = next_m + 0.35 * center_dot
                    per_sign[sign] = (deg, score, cux, cuy, min(d_c, 0.125))
                    break
            if not per_sign:
                continue
            # Keep committed wall-scoop side within 20 deg hysteresis to avoid mid-push ping-pong.
            if self._wall_sign is not None and self._wall_sign in per_sign:
                ws = self._wall_sign
                opp = -ws
                if opp not in per_sign or per_sign[ws][0] <= per_sign[opp][0] + 20:
                    _, _, cux, cuy, dc = per_sign[ws]
                    return cux, cuy, dc
            best_sign = min(per_sign, key=lambda sg: (per_sign[sg][0], -per_sign[sg][1]))
            _, _, cux, cuy, dc = per_sign[best_sign]
            self._wall_sign = best_sign
            return cux, cuy, dc

        return ux_raw, uy_raw, max(0.068, d_avail)

    def _choose_orbit_dir(
        self,
        ox: float,
        oy: float,
        phi_r: float,
        phi_s: float,
        radius: float,
    ) -> float:
        d_ccw = (phi_s - phi_r) % (2.0 * math.pi)
        d_cw = (phi_r - phi_s) % (2.0 * math.pi)

        def _arc_min_margin(direction: float, span: float) -> float:
            steps = max(4, int(math.ceil(span / 0.30)))
            worst = 999.0
            for k in range(1, steps):
                ang = phi_r + direction * span * (k / steps)
                worst = min(
                    worst,
                    self._margin(ox + radius * math.cos(ang), oy + radius * math.sin(ang)),
                )
            return worst

        m_ccw = _arc_min_margin(1.0, d_ccw)
        m_cw = _arc_min_margin(-1.0, d_cw)
        if min(m_ccw, m_cw) < 0.015 and abs(m_ccw - m_cw) > 0.015:
            return 1.0 if m_ccw > m_cw else -1.0
        return 1.0 if d_ccw <= d_cw else -1.0

    def _drive_to(
        self,
        rx: float,
        ry: float,
        yaw_deg: float,
        tx: float,
        ty: float,
        allow_reverse: bool,
    ) -> tuple[float, float]:
        max_spd = 0.55 if self._margin(rx, ry) < 0.025 else 0.90
        d = math.hypot(tx - rx, ty - ry)
        des_deg = math.degrees(math.atan2(ty - ry, tx - rx))
        err = _wrap_angle_deg(des_deg - yaw_deg)

        if allow_reverse and d < 0.16 and abs(err) > 138.0:
            rev_err = _wrap_angle_deg(err + 180.0)
            vl = -min(0.65, max(0.22, 3.2 * d)) * max(0.30, math.cos(math.radians(rev_err)))
            va = float(np.clip(2.0 * math.radians(rev_err), -0.45, 0.45))
            return float(np.clip(vl - va, -1.0, 1.0)), float(np.clip(vl + va, -1.0, 1.0))

        if abs(err) > 42.0:
            va = float(np.clip(2.4 * math.radians(err), -0.92, 0.92))
            if abs(va) < 0.22:
                va = math.copysign(0.22, err)
            return -va, va

        vl = min(max_spd, max(0.22, 3.4 * d)) * max(0.30, math.cos(math.radians(err)))
        va = float(np.clip(2.2 * math.radians(err), -0.65, 0.65))
        return float(np.clip(vl - va, -1.0, 1.0)), float(np.clip(vl + va, -1.0, 1.0))

    def _compute_staging_target(
        self,
        rx: float,
        ry: float,
        ox: float,
        oy: float,
        sx: float,
        sy: float,
        d_ro: float,
        d_st: float,
        stage_d: float,
        is_corner: bool,
    ) -> tuple[float, float, bool]:
        vx, vy = sx - rx, sy - ry
        v2 = vx * vx + vy * vy
        t = max(0.0, min(1.0, ((ox - rx) * vx + (oy - ry) * vy) / max(v2, 1e-9)))
        clr = math.hypot(ox - (rx + t * vx), oy - (ry + t * vy))
        clr_thresh = 0.062 if is_corner else min(0.115, max(0.075, stage_d - 0.010))
        if clr >= clr_thresh or d_st <= 0.045:
            self._orbit_dir = None
            return sx, sy, False

        phi_r = math.atan2(ry - oy, rx - ox)
        phi_s = math.atan2(sy - oy, sx - ox)
        if self._orbit_dir is None:
            self._orbit_dir = self._choose_orbit_dir(
                ox, oy, phi_r, phi_s, self._config.avoid_radius_m
            )

        span = (
            (phi_s - phi_r) % (2.0 * math.pi)
            if self._orbit_dir > 0.0
            else (phi_r - phi_s) % (2.0 * math.pi)
        )
        phi_t = phi_r + self._orbit_dir * min(span, math.radians(52.0))
        orbit_r = max(self._config.avoid_radius_m, min(d_ro, 0.160))
        tx, ty = self._clamp_pt(ox + orbit_r * math.cos(phi_t), oy + orbit_r * math.sin(phi_t))
        if math.hypot(tx - rx, ty - ry) < 0.025 and self._orbit_flip_cd == 0:
            self._orbit_dir = -self._orbit_dir
            self._orbit_flip_cd = 12
            phi_t = phi_r + self._orbit_dir * math.radians(55.0)
            tx, ty = self._clamp_pt(ox + orbit_r * math.cos(phi_t), oy + orbit_r * math.sin(phi_t))
        return tx, ty, True

    def act(
        self,
        obs: dict[str, np.ndarray],
        privileged: dict[str, Any],
        target_object_id: str | None = None,
    ) -> np.ndarray:
        """Compute normalized `(4,) float32` action in `[-1.0, 1.0]`."""
        if self._orbit_flip_cd > 0:
            self._orbit_flip_cd -= 1

        tilt_deg = float(
            np.clip(self._config.target_neck_tilt_deg, self._tilt_min_deg, self._tilt_max_deg)
        )
        objects = privileged.get("objects")
        goal_zone = privileged.get("goal_zone")
        robot_pos = privileged.get("robot_pos_xyz")
        yaw_raw = privileged.get("robot_yaw_deg")
        if (
            not isinstance(objects, dict)
            or not objects
            or goal_zone is None
            or robot_pos is None
            or yaw_raw is None
        ):
            return self._encode_action(0.0, 0.0, 0.0, tilt_deg)

        if target_object_id is not None and target_object_id in objects:
            obj_xyz = objects[target_object_id]
        else:
            obj_xyz = next(iter(objects.values()))

        rx, ry = float(robot_pos[0]), float(robot_pos[1])
        ox, oy = float(obj_xyz[0]), float(obj_xyz[1])
        gx, gy = float(goal_zone.pos_xy[0]), float(goal_zone.pos_xy[1])
        g_rad = float(getattr(goal_zone, "radius_m", self._default_goal_radius_m))
        yaw_deg = float(yaw_raw)
        if not all(math.isfinite(v) for v in (rx, ry, ox, oy, gx, gy, g_rad, yaw_deg)):
            return self._encode_action(0.0, 0.0, 0.0, tilt_deg)

        err_obj = _wrap_angle_deg(math.degrees(math.atan2(oy - ry, ox - rx)) - yaw_deg)
        pan_deg = float(np.clip(err_obj, self._pan_min_deg, self._pan_max_deg))

        state = np.asarray(obs.get("state", np.zeros(8, dtype=np.float32)), dtype=np.float32)
        recover_wheels = self._handle_edge_recovery(state)
        if recover_wheels is not None:
            return self._encode_action(recover_wheels[0], recover_wheels[1], pan_deg, tilt_deg)

        dg = math.hypot(gx - ox, gy - oy)
        if dg <= g_rad:
            return self._encode_action(0.0, 0.0, pan_deg, tilt_deg)

        ux, uy, stage_d = self._effective_push_dir_and_offset(
            ox, oy, (gx - ox) / dg, (gy - oy) / dg
        )
        nx, ny = -uy, ux
        u_yaw = math.degrees(math.atan2(uy, ux))

        rel_x, rel_y = rx - ox, ry - oy
        along = rel_x * ux + rel_y * uy
        cross = rel_x * nx + rel_y * ny
        d_ro = math.hypot(rel_x, rel_y)

        sx, sy = self._clamp_pt(ox - stage_d * ux, oy - stage_d * uy)
        d_st = math.hypot(sx - rx, sy - ry)
        is_wall = self._wall_sign is not None
        is_corner = stage_d < 0.088
        min_behind = -0.020 if is_corner else (-0.042 if stage_d < 0.105 else -0.055)
        st_tol = 0.055 if is_corner else (0.030 if (is_wall and stage_d >= 0.10) else 0.042)
        cr_tol = 0.055 if is_corner else (0.026 if (is_wall and stage_d >= 0.10) else 0.045)

        if self._phase == PushPhase.PUSH:
            edge_danger = (
                (ox > self._x_lim + 0.005 and ux > 0.1)
                or (ox < -self._x_lim - 0.005 and ux < -0.1)
                or (oy > self._y_lim + 0.005 and uy > 0.1)
                or (oy < -self._y_lim - 0.005 and uy < -0.1)
            )
            if (
                abs(cross) > self._config.max_cross_track_m
                or along > -0.015
                or d_ro > stage_d + 0.10
                or abs(_wrap_angle_deg(u_yaw - yaw_deg)) > 38.0
                or edge_danger
            ):
                self._phase = PushPhase.MOVE_TO_STAGING
                self._orbit_dir = None

        if self._phase == PushPhase.ALIGN_BEHIND and (
            along > min_behind + 0.015
            or abs(cross) > max(self._config.max_cross_track_m, cr_tol)
            or d_ro > stage_d + 0.08
        ):
            self._phase = PushPhase.MOVE_TO_STAGING
            self._orbit_dir = None

        if self._phase == PushPhase.MOVE_TO_STAGING and (
            (d_st <= st_tol and along < min_behind and abs(cross) <= cr_tol)
            or (not is_wall and -stage_d - 0.04 <= along <= -0.075 and abs(cross) <= 0.032)
        ):
            self._phase = PushPhase.ALIGN_BEHIND
            self._orbit_dir = None

        if self._phase == PushPhase.MOVE_TO_STAGING:
            if d_ro < 0.086 and along > -0.045 and abs(err_obj) < 65.0 and not is_corner:
                back_x = rx - 0.05 * math.cos(math.radians(yaw_deg))
                back_y = ry - 0.05 * math.sin(math.radians(yaw_deg))
                if self._margin(back_x, back_y) > -0.01:
                    return self._encode_action(-0.50, -0.50, pan_deg, tilt_deg)
            tx, ty, orbiting = self._compute_staging_target(
                rx, ry, ox, oy, sx, sy, d_ro, d_st, stage_d, is_corner
            )
            wl, wr = self._drive_to(rx, ry, yaw_deg, tx, ty, allow_reverse=(not orbiting))
            return self._encode_action(wl, wr, pan_deg, tilt_deg)

        if self._phase == PushPhase.ALIGN_BEHIND:
            aim_x, aim_y = ox + 0.04 * ux, oy + 0.04 * uy
            des_yaw = math.degrees(math.atan2(aim_y - ry, aim_x - rx))
            err = _wrap_angle_deg(des_yaw - yaw_deg)
            if abs(err) <= 16.0:
                self._phase = PushPhase.PUSH
                return self._encode_action(
                    self._config.push_speed, self._config.push_speed, pan_deg, tilt_deg
                )
            va = float(np.clip(1.8 * math.radians(err), -0.65, 0.65))
            if abs(va) < 0.13:
                va = math.copysign(0.13, err)
            return self._encode_action(-va, va, pan_deg, tilt_deg)

        # PUSH phase
        if d_ro <= 0.095:
            des_yaw = u_yaw - 140.0 * cross
        else:
            aim_x, aim_y = ox + 0.05 * ux, oy + 0.05 * uy
            des_yaw = math.degrees(math.atan2(aim_y - ry, aim_x - rx))
        err = _wrap_angle_deg(des_yaw - yaw_deg)
        spd = (
            self._config.push_speed
            if dg > 0.08
            else max(0.32, self._config.push_speed * (dg / 0.08))
        )
        va = float(np.clip(2.0 * math.radians(err), -0.45, 0.45))
        wl = float(np.clip(spd - va, -1.0, 1.0))
        wr = float(np.clip(spd + va, -1.0, 1.0))
        return self._encode_action(wl, wr, pan_deg, tilt_deg)
