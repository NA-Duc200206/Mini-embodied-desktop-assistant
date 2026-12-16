"""YAML domain randomization schema, loader, and per-episode parameter sampler."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _check_bounds(name: str, bounds: tuple[float, float] | tuple[int, int]) -> None:
    if bounds[0] > bounds[1]:
        raise ValueError(f"{name} min ({bounds[0]}) must be <= max ({bounds[1]})")


class ColorJitterConfig(StrictModel):
    brightness: float = Field(ge=0.0)
    contrast: float = Field(ge=0.0)
    saturation: float = Field(ge=0.0)
    hue: float = Field(ge=0.0, le=0.5)


class CameraRandomizationConfig(StrictModel):
    noise_std: tuple[float, float]
    blur_kernel: tuple[int, int]
    color_jitter: ColorJitterConfig
    exposure_shift: tuple[float, float]
    distortion: tuple[float, float]

    @model_validator(mode="after")
    def _validate(self) -> CameraRandomizationConfig:
        _check_bounds("camera.noise_std", self.noise_std)
        _check_bounds("camera.blur_kernel", self.blur_kernel)
        _check_bounds("camera.exposure_shift", self.exposure_shift)
        _check_bounds("camera.distortion", self.distortion)
        if self.blur_kernel[0] < 0:
            raise ValueError("camera.blur_kernel min must be >= 0")
        return self


class LightingRandomizationConfig(StrictModel):
    intensity: tuple[float, float]
    direction_jitter_deg: float = Field(ge=0.0)
    color_temp_k: tuple[float, float]

    @model_validator(mode="after")
    def _validate(self) -> LightingRandomizationConfig:
        _check_bounds("lighting.intensity", self.intensity)
        _check_bounds("lighting.color_temp_k", self.color_temp_k)
        return self


class TexturesRandomizationConfig(StrictModel):
    table: str = Field(min_length=1)
    objects: str = Field(min_length=1)


class PhysicsRandomizationConfig(StrictModel):
    wheel_friction: tuple[float, float]
    object_friction: tuple[float, float]
    object_mass_scale: tuple[float, float]
    robot_mass_scale: tuple[float, float]

    @model_validator(mode="after")
    def _validate(self) -> PhysicsRandomizationConfig:
        _check_bounds("physics.wheel_friction", self.wheel_friction)
        _check_bounds("physics.object_friction", self.object_friction)
        _check_bounds("physics.object_mass_scale", self.object_mass_scale)
        _check_bounds("physics.robot_mass_scale", self.robot_mass_scale)
        return self


class ActuationRandomizationConfig(StrictModel):
    servo_backlash_deg: tuple[float, float]
    servo_speed_scale: tuple[float, float]
    wheel_motor_gain: tuple[float, float]

    @model_validator(mode="after")
    def _validate(self) -> ActuationRandomizationConfig:
        _check_bounds("actuation.servo_backlash_deg", self.servo_backlash_deg)
        _check_bounds("actuation.servo_speed_scale", self.servo_speed_scale)
        _check_bounds("actuation.wheel_motor_gain", self.wheel_motor_gain)
        return self


class SensorsRandomizationConfig(StrictModel):
    tof_noise_std_m: tuple[float, float]
    tof_dropout_prob: tuple[float, float]

    @model_validator(mode="after")
    def _validate(self) -> SensorsRandomizationConfig:
        _check_bounds("sensors.tof_noise_std_m", self.tof_noise_std_m)
        _check_bounds("sensors.tof_dropout_prob", self.tof_dropout_prob)
        return self


class RandomizationConfig(StrictModel):
    preset: str = Field(min_length=1)
    camera: CameraRandomizationConfig
    lighting: LightingRandomizationConfig
    textures: TexturesRandomizationConfig
    physics: PhysicsRandomizationConfig
    actuation: ActuationRandomizationConfig
    latency_ms: tuple[float, float]
    sensors: SensorsRandomizationConfig

    @model_validator(mode="after")
    def _validate(self) -> RandomizationConfig:
        _check_bounds("latency_ms", self.latency_ms)
        if self.latency_ms[0] < 0.0:
            raise ValueError("latency_ms min must be >= 0")
        return self


@dataclass(frozen=True)
class EpisodeRandomization:
    """Concrete sampled domain randomization parameters for a single episode."""

    preset: str
    camera_noise_std: float
    camera_blur_kernel: int
    camera_brightness: float
    camera_contrast: float
    camera_saturation: float
    camera_hue: float
    camera_exposure_shift: float
    camera_distortion: float
    light_intensity: float
    light_dir_jitter_deg: float
    light_color_temp_k: float
    table_texture_pool: str
    objects_texture_pool: str
    wheel_friction: float
    object_friction: float
    object_mass_scale: float
    robot_mass_scale: float
    servo_backlash_deg: float
    servo_speed_scale: float
    wheel_motor_gain: float
    latency_ms: float
    tof_noise_std_m: float
    tof_dropout_prob: float


def load_randomization_config(path: Path | str) -> RandomizationConfig:
    """Load and validate a YAML domain randomization preset."""
    cfg_path = Path(path)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {cfg_path}")
    return RandomizationConfig.model_validate(raw)


def _sample_range(bounds: tuple[float, float], rng: np.random.Generator) -> float:
    lo, hi = float(bounds[0]), float(bounds[1])
    if lo == hi:
        return lo
    return float(rng.uniform(lo, hi))


def _sample_sym(magnitude: float, rng: np.random.Generator, center: float = 0.0) -> float:
    if magnitude == 0.0:
        return center
    return float(center + rng.uniform(-magnitude, magnitude))


class DomainRandomizer:
    """Samples concrete `EpisodeRandomization` realizations from a `RandomizationConfig`."""

    def __init__(self, config: RandomizationConfig) -> None:
        self.config = config

    def sample(self, rng: np.random.Generator) -> EpisodeRandomization:
        cfg = self.config
        blur_lo, blur_hi = cfg.camera.blur_kernel
        blur_choices = [k for k in range(blur_lo, blur_hi + 1) if k == 0 or (k >= 3 and k % 2 == 1)]
        if not blur_choices:
            blur_choices = [0]
        blur_kernel = blur_choices[0] if len(blur_choices) == 1 else int(rng.choice(blur_choices))

        cj = cfg.camera.color_jitter
        return EpisodeRandomization(
            preset=cfg.preset,
            camera_noise_std=_sample_range(cfg.camera.noise_std, rng),
            camera_blur_kernel=blur_kernel,
            camera_brightness=_sample_sym(cj.brightness, rng, center=1.0),
            camera_contrast=_sample_sym(cj.contrast, rng, center=1.0),
            camera_saturation=_sample_sym(cj.saturation, rng, center=1.0),
            camera_hue=_sample_sym(cj.hue, rng, center=0.0),
            camera_exposure_shift=_sample_range(cfg.camera.exposure_shift, rng),
            camera_distortion=_sample_range(cfg.camera.distortion, rng),
            light_intensity=_sample_range(cfg.lighting.intensity, rng),
            light_dir_jitter_deg=_sample_sym(cfg.lighting.direction_jitter_deg, rng, center=0.0),
            light_color_temp_k=_sample_range(cfg.lighting.color_temp_k, rng),
            table_texture_pool=cfg.textures.table,
            objects_texture_pool=cfg.textures.objects,
            wheel_friction=_sample_range(cfg.physics.wheel_friction, rng),
            object_friction=_sample_range(cfg.physics.object_friction, rng),
            object_mass_scale=_sample_range(cfg.physics.object_mass_scale, rng),
            robot_mass_scale=_sample_range(cfg.physics.robot_mass_scale, rng),
            servo_backlash_deg=_sample_range(cfg.actuation.servo_backlash_deg, rng),
            servo_speed_scale=_sample_range(cfg.actuation.servo_speed_scale, rng),
            wheel_motor_gain=_sample_range(cfg.actuation.wheel_motor_gain, rng),
            latency_ms=_sample_range(cfg.latency_ms, rng),
            tof_noise_std_m=_sample_range(cfg.sensors.tof_noise_std_m, rng),
            tof_dropout_prob=_sample_range(cfg.sensors.tof_dropout_prob, rng),
        )
