"""Loader and Pydantic validator for `robot_spec.yaml` (single source of truth)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class JointSpec(StrictModel):
    name: str = Field(min_length=1)
    range_deg: tuple[float, float]
    max_speed_deg_s: float = Field(gt=0.0)
    max_torque_nm: float = Field(default=0.15, gt=0.0)

    @model_validator(mode="after")
    def _validate_range(self) -> JointSpec:
        if self.range_deg[0] >= self.range_deg[1]:
            lo, hi = self.range_deg
            raise ValueError(f"Joint '{self.name}' range_deg min ({lo}) must be < max ({hi})")
        return self


class BodySpec(StrictModel):
    """Envelope geometry and total assembled mass (`mass_kg`) at the active `scale`.

    Note: `mass_kg` represents total assembled robot mass (BOM + printed shell) at `scale`.
    Phase 1 MJCF generation must distribute link masses so their sum equals `mass_kg`
    (never double-count wheel/head masses on top of `body.mass_kg`). When changing `scale`,
    re-evaluate `cad/budget.py` and keep `mass_kg` synchronized.
    """

    length_m: float = Field(gt=0.0)
    width_m: float = Field(gt=0.0)
    height_m: float = Field(gt=0.0)
    mass_kg: float = Field(gt=0.0)
    com_offset_m: tuple[float, float, float]
    wall_thickness_m: float = Field(default=0.0025, gt=0.0)

    @model_validator(mode="after")
    def _validate_wall_thickness(self) -> BodySpec:
        min_dim = min(self.length_m, self.width_m, self.height_m)
        if 2.0 * self.wall_thickness_m >= min_dim:
            raise ValueError("wall_thickness_m must leave positive internal volume")
        return self


class BaseSpec(StrictModel):
    wheels: int = Field(ge=2)
    wheel_diameter_m: float = Field(gt=0.0)
    wheel_friction: float = Field(gt=0.0)
    motor: str = Field(min_length=1)
    max_wheel_speed_rad_s: float = Field(gt=0.0)
    drive: Literal["differential_4wd", "differential_2wd"] = "differential_4wd"


class NeckSpec(StrictModel):
    joints: tuple[JointSpec, ...]

    @model_validator(mode="after")
    def _validate_neck_joints(self) -> NeckSpec:
        names = {j.name for j in self.joints}
        required = {"neck_pan", "neck_tilt"}
        if not required.issubset(names):
            raise ValueError(f"Neck joints must include {required}, got {names}")
        return self


class ArmSpec(StrictModel):
    policy_enabled: Literal[False] = False
    joints: tuple[JointSpec, ...]


class CameraSpec(StrictModel):
    resolution: tuple[int, int]
    fov_deg: float = Field(gt=0.0, lt=180.0)
    fps: int = Field(gt=0)
    mount: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_resolution(self) -> CameraSpec:
        if self.resolution[0] <= 0 or self.resolution[1] <= 0:
            raise ValueError(f"Camera resolution must be positive, got {self.resolution}")
        return self


class EdgeTofSpec(StrictModel):
    count: Literal[4] = 4
    range_m: tuple[float, float]
    edge_threshold_m: float = Field(gt=0.0)
    noise_std_m: float = Field(ge=0.0)
    dropout_prob: float = Field(ge=0.0, le=1.0)
    inset_ratio: float = Field(default=0.85, gt=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_ranges(self) -> EdgeTofSpec:
        lo, hi = self.range_m
        if not (0.0 < lo < self.edge_threshold_m < hi):
            raise ValueError(
                f"Expected 0 < range_m[0] ({lo}) < edge_threshold_m "
                f"({self.edge_threshold_m}) < range_m[1] ({hi})"
            )
        return self


class SensorsSpec(StrictModel):
    head_camera: CameraSpec
    edge_tof: EdgeTofSpec
    imu: Literal["optional", "required", "none"] = "optional"


class ComputeSpec(StrictModel):
    mcu: str = Field(min_length=1)
    inference: str = Field(min_length=1)


class ControlSpec(StrictModel):
    policy_hz: int = Field(gt=0)
    chunk_len: int = Field(ge=1)
    mcu_loop_hz: int = Field(gt=0)
    comm_timeout_ms: int = Field(gt=0)


class LatencySpec(StrictModel):
    min: int = Field(ge=0)
    max: int = Field(ge=0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> LatencySpec:
        if self.min > self.max:
            raise ValueError(f"latency_ms.min ({self.min}) must be <= max ({self.max})")
        return self


class RobotSpec(StrictModel):
    name: str = Field(min_length=1)
    scale: float = Field(gt=0.0)
    body: BodySpec
    base: BaseSpec
    neck: NeckSpec
    arm: ArmSpec
    sensors: SensorsSpec
    compute: ComputeSpec
    control: ControlSpec
    latency_ms: LatencySpec

    def scaled_body(self) -> BodySpec:
        """Return body dimensions and CoM scaled by `self.scale` without mutating self."""
        s = self.scale
        cx, cy, cz = self.body.com_offset_m
        return self.body.model_copy(
            update={
                "length_m": self.body.length_m * s,
                "width_m": self.body.width_m * s,
                "height_m": self.body.height_m * s,
                "com_offset_m": (cx * s, cy * s, cz * s),
            }
        )

    def edge_sensor_positions_m(self) -> list[tuple[float, float, float]]:
        """Return 4 bottom-corner ToF sensor coordinates (FL, FR, RL, RR) in body frame."""
        sb = self.scaled_body()
        half_x = 0.5 * sb.length_m * self.sensors.edge_tof.inset_ratio
        half_y = 0.5 * sb.width_m * self.sensors.edge_tof.inset_ratio
        z_bottom = -0.5 * sb.height_m
        return [
            (half_x, half_y, z_bottom),    # FL
            (half_x, -half_y, z_bottom),   # FR
            (-half_x, half_y, z_bottom),   # RL
            (-half_x, -half_y, z_bottom),  # RR
        ]

    def policy_action_names(self) -> tuple[str, str, str, str]:
        """Policy v1 action dimensions (strictly excludes arm joints)."""
        return ("wheel_left", "wheel_right", "neck_pan", "neck_tilt")

    def joint_by_name(self, name: str) -> JointSpec:
        for joint in (*self.neck.joints, *self.arm.joints):
            if joint.name == name:
                return joint
        raise KeyError(f"Unknown joint: {name}")


def load_robot_spec(path: Path | str = "robot_spec.yaml") -> RobotSpec:
    """Load and validate RobotSpec from a YAML file."""
    spec_path = Path(path)
    raw = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "robot" not in raw:
        raise ValueError(f"Expected top-level 'robot' mapping in {spec_path}")
    return RobotSpec.model_validate(raw["robot"])
