"""Policy execution via RobotInterface and measurable Sim-to-Real promotion gate."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal, Protocol

import numpy as np

from interface.robot_interface import RobotInterface
from interface.spec import RobotSpec
from interface.types import ActionChunk, Observation


class SkillPolicy(Protocol):
    """Contract for learned or scripted skill policies consuming only `Observation`."""

    def reset(self) -> None:
        """Reset any internal policy/chunk buffer state before starting a skill."""

    def predict_chunk(self, obs: Observation) -> ActionChunk:
        """Return a normalized `(T, 4)` `ActionChunk` from an `Observation`."""


class CallablePolicyAdapter:
    """Adapt a simple `(Observation) -> ndarray` callable to `SkillPolicy`."""

    def __init__(
        self,
        fn: Callable[[Observation], np.ndarray],
        spec: RobotSpec,
        *,
        hz: float | None = None,
        reset_fn: Callable[[], None] | None = None,
    ) -> None:
        self._fn = fn
        self._spec = spec
        self._hz = float(spec.control.policy_hz) if hz is None else float(hz)
        self._reset_fn = reset_fn
        self._chunk_id = 0

    def reset(self) -> None:
        self._chunk_id = 0
        if self._reset_fn is not None:
            self._reset_fn()

    def predict_chunk(self, obs: Observation) -> ActionChunk:
        raw = np.asarray(self._fn(obs), dtype=np.float32)
        if raw.ndim == 1:
            raw = raw.reshape(1, -1)
        if raw.ndim != 2 or raw.shape[1] != len(self._spec.policy_action_names()):
            raise ValueError(f"Expected policy output shape (4,) or (T, 4), got {raw.shape}")
        clipped = np.clip(raw, -1.0, 1.0).astype(np.float32, copy=False)
        chunk = ActionChunk(actions=clipped, hz=self._hz, chunk_id=self._chunk_id)
        chunk.validate(self._spec)
        self._chunk_id += 1
        return chunk


class SkillExecutionStatus(StrEnum):
    """Outcome status of running a skill or high-level command."""

    COMPLETED = "completed"
    STOPPED_BY_SAFETY = "stopped_by_safety"
    TIMEOUT = "timeout"
    REJECTED = "rejected"
    ERROR = "error"


@dataclass(frozen=True)
class SkillExecutionResult:
    """Structured result from executing a skill via `RobotInterface`."""

    skill: str
    target: str | None
    zone: str | None
    status: SkillExecutionStatus
    success: bool
    steps: int
    duration_s: float
    reflex_triggered: bool
    edge_events: int
    detail: str


def _has_edge_or_fault(obs: Observation, spec: RobotSpec) -> bool:
    tof = np.asarray(obs.edge_distances_m, dtype=np.float32)
    min_m = float(spec.sensors.edge_tof.range_m[0])
    threshold_m = float(spec.sensors.edge_tof.edge_threshold_m)
    return bool(
        np.any(~np.isfinite(tof)) or np.any(tof < min_m) or np.any(tof > threshold_m)
    )


class PolicySkillRunner:
    """Executes a `SkillPolicy` through `RobotInterface` without backend bypass."""

    def __init__(self, robot: RobotInterface) -> None:
        self._robot = robot

    def run_skill(
        self,
        skill: str,
        policy: SkillPolicy,
        *,
        target: str | None = None,
        zone: str | None = None,
        max_steps: int = 30,
        is_done: Callable[[Observation, int], bool] | None = None,
        abort_on_edge: bool = False,
    ) -> SkillExecutionResult:
        """Run `policy` up to `max_steps` through `RobotInterface`."""
        if max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")

        spec = self._robot.spec()
        policy.reset()
        start_obs = self._robot.get_observation()
        end_obs = start_obs
        edge_events = 0
        steps = 0

        try:
            for step in range(max_steps):
                obs = self._robot.get_observation()
                end_obs = obs
                if _has_edge_or_fault(obs, spec):
                    edge_events += 1

                if is_done is not None and is_done(obs, step):
                    duration_s = max(0.0, float(obs.timestamp_s - start_obs.timestamp_s))
                    return SkillExecutionResult(
                        skill=skill,
                        target=target,
                        zone=zone,
                        status=SkillExecutionStatus.COMPLETED,
                        success=True,
                        steps=steps,
                        duration_s=duration_s,
                        reflex_triggered=edge_events > 0,
                        edge_events=edge_events,
                        detail=f"Skill '{skill}' reached completion condition at step {step}.",
                    )

                chunk = policy.predict_chunk(obs)
                chunk.validate(spec)
                self._robot.send_action_chunk(chunk)
                steps += 1

                obs_after = self._robot.get_observation()
                end_obs = obs_after
                if _has_edge_or_fault(obs_after, spec):
                    edge_events += 1
                    if abort_on_edge:
                        self._robot.emergency_stop()
                        duration_s = max(
                            0.0, float(obs_after.timestamp_s - start_obs.timestamp_s)
                        )
                        return SkillExecutionResult(
                            skill=skill,
                            target=target,
                            zone=zone,
                            status=SkillExecutionStatus.STOPPED_BY_SAFETY,
                            success=False,
                            steps=steps,
                            duration_s=duration_s,
                            reflex_triggered=True,
                            edge_events=edge_events,
                            detail=(
                                f"Skill '{skill}' halted by safety edge guard at step {steps}."
                            ),
                        )

                if is_done is not None and is_done(obs_after, steps):
                    duration_s = max(0.0, float(obs_after.timestamp_s - start_obs.timestamp_s))
                    return SkillExecutionResult(
                        skill=skill,
                        target=target,
                        zone=zone,
                        status=SkillExecutionStatus.COMPLETED,
                        success=True,
                        steps=steps,
                        duration_s=duration_s,
                        reflex_triggered=edge_events > 0,
                        edge_events=edge_events,
                        detail=f"Skill '{skill}' completed after {steps} steps.",
                    )
        except Exception as exc:
            self._robot.emergency_stop()
            duration_s = max(0.0, float(end_obs.timestamp_s - start_obs.timestamp_s))
            return SkillExecutionResult(
                skill=skill,
                target=target,
                zone=zone,
                status=SkillExecutionStatus.ERROR,
                success=False,
                steps=steps,
                duration_s=duration_s,
                reflex_triggered=True,
                edge_events=edge_events,
                detail=f"Skill '{skill}' aborted due to runtime error: {exc}",
            )

        duration_s = max(0.0, float(end_obs.timestamp_s - start_obs.timestamp_s))
        if is_done is None:
            return SkillExecutionResult(
                skill=skill,
                target=target,
                zone=zone,
                status=SkillExecutionStatus.COMPLETED,
                success=True,
                steps=steps,
                duration_s=duration_s,
                reflex_triggered=edge_events > 0,
                edge_events=edge_events,
                detail=f"Skill '{skill}' finished {steps} policy steps.",
            )

        return SkillExecutionResult(
            skill=skill,
            target=target,
            zone=zone,
            status=SkillExecutionStatus.TIMEOUT,
            success=False,
            steps=steps,
            duration_s=duration_s,
            reflex_triggered=edge_events > 0,
            edge_events=edge_events,
            detail=f"Skill '{skill}' timed out after {steps} steps.",
        )


@dataclass(frozen=True)
class SimToRealGateThresholds:
    """Measurable criteria required before deploying a sim-trained policy to hardware."""

    min_unseen_success_rate: float = 0.80
    min_episodes_per_split: int = 100
    max_robot_falls: int = 0
    max_reflex_conflict_rate: float = 0.05
    require_noise_and_latency: bool = True
    require_reflex_enabled: bool = True

    @classmethod
    def for_task(cls, task: Literal["approach", "push_to"]) -> SimToRealGateThresholds:
        """Return Phase 3 DoD thresholds per skill (`approach` >= 80%, `push_to` >= 60%)."""
        min_rate = 0.80 if task == "approach" else 0.60
        return cls(min_unseen_success_rate=min_rate)


@dataclass(frozen=True)
class PolicyEvalEvidence:
    """Reproducible evaluation evidence bundle for Sim-to-Real promotion checking."""

    task: Literal["approach", "push_to"]
    git_commit: str
    config_hash: str
    frozen_checksums_verified: bool
    has_reproducible_logs: bool
    seen_episodes: int
    seen_success_rate: float
    unseen_episodes: int
    unseen_success_rate: float
    robot_falls: int
    reflex_conflict_rate: float
    noise_and_latency_enabled: bool
    reflex_enabled: bool
    tested_max_latency_ms: float


@dataclass(frozen=True)
class GateCheckResult:
    """Pass/fail verdict with explicit unmet criteria reasons."""

    passed: bool
    reasons: tuple[str, ...]


def evaluate_sim_to_real_gate(
    evidence: PolicyEvalEvidence,
    spec: RobotSpec,
    thresholds: SimToRealGateThresholds | None = None,
) -> GateCheckResult:
    """Verify reproducible evidence before promoting a sim policy to `RealRobotBackend`."""
    cfg = thresholds or SimToRealGateThresholds.for_task(evidence.task)
    reasons: list[str] = []

    commit = evidence.git_commit.strip()
    if len(commit) < 4 or commit.lower() == "nogit":
        reasons.append("Missing valid git_commit for reproducibility")
    if len(evidence.config_hash.strip()) < 4:
        reasons.append("Missing valid config_hash for reproducibility")
    if not evidence.frozen_checksums_verified:
        reasons.append("Frozen test set checksums were not verified")
    if not evidence.has_reproducible_logs:
        reasons.append("Reproducible JSONL evaluation logs are missing (report-only not accepted)")

    if evidence.seen_episodes < cfg.min_episodes_per_split:
        reasons.append(
            f"seen_episodes ({evidence.seen_episodes}) < {cfg.min_episodes_per_split}"
        )
    if evidence.unseen_episodes < cfg.min_episodes_per_split:
        reasons.append(
            f"unseen_episodes ({evidence.unseen_episodes}) < {cfg.min_episodes_per_split}"
        )
    if evidence.unseen_success_rate < cfg.min_unseen_success_rate:
        reasons.append(
            f"unseen_success_rate ({evidence.unseen_success_rate:.2%}) < "
            f"{cfg.min_unseen_success_rate:.2%}"
        )
    if evidence.robot_falls > cfg.max_robot_falls:
        reasons.append(
            f"robot_falls ({evidence.robot_falls}) > {cfg.max_robot_falls}"
        )
    if evidence.reflex_conflict_rate > cfg.max_reflex_conflict_rate:
        reasons.append(
            f"reflex_conflict_rate ({evidence.reflex_conflict_rate:.2%}) > "
            f"{cfg.max_reflex_conflict_rate:.2%}"
        )
    if cfg.require_noise_and_latency and not evidence.noise_and_latency_enabled:
        reasons.append("Evaluation must run with sensor noise and latency enabled")
    if cfg.require_reflex_enabled and not evidence.reflex_enabled:
        reasons.append("Evaluation must run with SafetyReflex enabled")
    if evidence.tested_max_latency_ms < float(spec.latency_ms.max):
        reasons.append(
            f"tested_max_latency_ms ({evidence.tested_max_latency_ms:.1f} ms) < "
            f"spec.latency_ms.max ({spec.latency_ms.max} ms)"
        )

    return GateCheckResult(passed=len(reasons) == 0, reasons=tuple(reasons))
