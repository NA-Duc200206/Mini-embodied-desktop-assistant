"""End-to-end integration tests for audio -> VLM -> planner -> RobotInterface & gate."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from brain import (
    AssistantOrchestrator,
    AudioPipeline,
    AudioSegment,
    DeskContext,
    DialogManager,
    RuleBasedVLMClient,
    SkillPlanner,
    StructuredVLMInterpreter,
)
from interface.sim_backend import SimRobotBackend
from interface.spec import load_robot_spec
from interface.types import ActionChunk
from motion.learned import (
    CallablePolicyAdapter,
    PolicyEvalEvidence,
    SkillExecutionStatus,
    evaluate_sim_to_real_gate,
)
from sim.scenes.desk import DeskConfig, GoalZoneSpec, TableObjectSpec

ROOT = Path(__file__).resolve().parent.parent


def _speech_segment(text: str, language: str = "vi") -> AudioSegment:
    t = np.arange(1600, dtype=np.float32) / 16000.0
    samples = (0.2 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    return AudioSegment(
        samples=samples,
        sample_rate_hz=16000,
        language_hint=language,
        transcript_hint=text,
    )


def _make_orchestrator(
    backend: SimRobotBackend,
    *,
    render_context: tuple[str, ...] = ("mug_red", "block_blue"),
    goal_zones: tuple[str, ...] = ("goal_center",),
    emotions_log: list[str] | None = None,
) -> AssistantOrchestrator:
    spec = backend.spec()
    drive_fwd = CallablePolicyAdapter(
        lambda _obs: np.array([0.4, 0.4, 0.0, 0.2], dtype=np.float32),
        spec,
    )
    push_fwd = CallablePolicyAdapter(
        lambda _obs: np.array([0.35, 0.35, 0.0, 0.25], dtype=np.float32),
        spec,
    )
    dialog = DialogManager(
        desk_context=DeskContext(
            visible_objects=render_context,
            goal_zones=goal_zones,
        )
    )
    planner = SkillPlanner(
        backend,
        skill_policies={"approach": drive_fwd, "push_to": push_fwd},
        on_emotion=(emotions_log.append if emotions_log is not None else None),
    )
    return AssistantOrchestrator(
        audio=AudioPipeline(),
        vlm=StructuredVLMInterpreter(RuleBasedVLMClient()),
        dialog=dialog,
        planner=planner,
        robot=backend,
    )


def _make_sim_backend(*, render_camera: bool = False) -> SimRobotBackend:
    spec = load_robot_spec(ROOT / "robot_spec.yaml")
    backend = SimRobotBackend(
        spec,
        desk=DeskConfig(),
        objects=[
            TableObjectSpec(id="mug_red", kind="mug", pos_xy=(0.12, 0.0)),
            TableObjectSpec(
                id="block_blue",
                kind="block",
                pos_xy=(0.06, -0.06),
                rgba=(0.15, 0.35, 0.88, 1.0),
            ),
        ],
        goal_zone=GoalZoneSpec(pos_xy=(0.24, 0.0), radius_m=0.04),
        render_camera=render_camera,
    )
    backend.reset(seed=42)
    return backend


def test_end_to_end_voice_approach_on_mujoco() -> None:
    for render_cam in (False, True):
        backend = _make_sim_backend(render_camera=render_cam)
        emotions: list[str] = []
        try:
            orch = _make_orchestrator(backend, emotions_log=emotions)
            start_x = float(backend.get_privileged_state()["robot_pos_xyz"][0])

            result = orch.handle_audio(_speech_segment("tiến lại gần cốc đỏ"), max_steps=6)

            end_x = float(backend.get_privileged_state()["robot_pos_xyz"][0])
            assert result.vlm_response.skill == "approach"
            assert result.vlm_response.target == "mug_red"
            assert result.execution.status == SkillExecutionStatus.COMPLETED
            assert result.execution.success is True
            assert result.execution.steps == 6
            assert end_x > start_x
            assert result.tts_audio.samples.size > 0
            assert result.tts_audio.sample_rate_hz == 16000
            assert result.latencies.total_ms >= 0.0
            assert math.isfinite(result.latencies.total_ms)
            assert emotions
        finally:
            backend.close()


def test_end_to_end_voice_push_to_on_mujoco() -> None:
    backend = _make_sim_backend(render_camera=False)
    try:
        orch = _make_orchestrator(backend)
        result = orch.handle_audio(
            _speech_segment("đẩy block_blue vào goal_center"),
            max_steps=5,
        )
        assert result.vlm_response.skill == "push_to"
        assert result.vlm_response.target == "block_blue"
        assert result.vlm_response.zone == "goal_center"
        assert result.execution.status == SkillExecutionStatus.COMPLETED
        assert result.execution.success is True
        assert result.execution.steps == 5
        assert result.tts_audio.samples.size > 0
    finally:
        backend.close()


def test_planner_rejects_invalid_target_without_moving_robot() -> None:
    backend = _make_sim_backend(render_camera=False)
    try:
        orch = _make_orchestrator(backend)
        before_pos = backend.get_privileged_state()["robot_pos_xyz"].copy()
        before_obs = backend.get_observation()
        result = orch.handle_text("tiến lại gần unicorn_99", max_steps=5)

        after_pos = backend.get_privileged_state()["robot_pos_xyz"].copy()
        obs = backend.get_observation()
        assert result.vlm_response.skill == "approach"
        assert result.vlm_response.target == "unicorn_99"
        assert result.execution.status == SkillExecutionStatus.REJECTED
        assert result.execution.success is False
        assert result.execution.steps == 0
        assert obs.timestamp_s == before_obs.timestamp_s == 0.0
        assert np.allclose(obs.wheel_velocities_rad_s, before_obs.wheel_velocities_rad_s)
        assert np.allclose(obs.wheel_velocities_rad_s, 0.0, atol=1e-2)
        assert np.allclose(before_pos, after_pos)
        assert "unicorn_99" in result.spoken_text
        assert result.emotion == "alert"
    finally:
        backend.close()


def test_safety_reflex_overrides_forward_policy_at_table_edge() -> None:
    backend = _make_sim_backend(render_camera=False)
    try:
        orch = _make_orchestrator(backend)
        backend.set_stub_edge_distances(np.array([0.12, 0.02, 0.02, 0.02], dtype=np.float32))
        result = orch.handle_text("tiến lại gần mug_red", max_steps=4)

        obs = backend.get_observation()
        assert np.all(obs.wheel_velocities_rad_s <= 0.0)
        assert result.execution.reflex_triggered is True
        assert result.execution.edge_events > 0
    finally:
        backend.close()


def test_voice_emergency_stop_latches_robot() -> None:
    backend = _make_sim_backend(render_camera=False)
    try:
        orch = _make_orchestrator(backend)
        result = orch.handle_audio(_speech_segment("dừng lại ngay"))
        assert result.vlm_response.skill == "stop"
        assert result.execution.status == SkillExecutionStatus.STOPPED_BY_SAFETY
        assert result.emotion == "alert"

        backend.send_action_chunk(
            ActionChunk(actions=np.ones((3, 4), dtype=np.float32) * 0.5, hz=15.0)
        )
        obs = backend.get_observation()
        assert np.allclose(obs.wheel_velocities_rad_s, 0.0)
    finally:
        backend.close()


class _FlakyVLMClient:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def generate_json(
        self,
        user_text: str,
        scene_context: dict[str, Any],
        history: list[dict[str, str]],
        image: np.ndarray | None = None,
        feedback: str | None = None,
    ) -> str:
        _ = (user_text, scene_context, history, image, feedback)
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        return self._responses[idx]


def test_vlm_retry_and_safe_fallback() -> None:
    valid_json = json.dumps(
        {
            "speech": "Đang tiến lại gần cốc đỏ.",
            "emotion": "happy",
            "skill": "approach",
            "target": "mug_red",
            "zone": None,
        }
    )
    retry_interp = StructuredVLMInterpreter(
        _FlakyVLMClient(["not json at all", valid_json]),
        max_retries=2,
    )
    ok_res = retry_interp.interpret("tiến lại gần cốc đỏ", {"visible_objects": ["mug_red"]}, [])
    assert ok_res.attempts == 2
    assert ok_res.used_fallback is False
    assert ok_res.response.skill == "approach"

    bad_interp = StructuredVLMInterpreter(
        _FlakyVLMClient(['{"speech": "x", "skill": "approach"}']),
        max_retries=2,
    )
    fb_res = bad_interp.interpret("tiến lại gần", {"visible_objects": ["mug_red"]}, [])
    assert fb_res.attempts == 3
    assert fb_res.used_fallback is True
    assert fb_res.response.skill == "none"
    assert fb_res.response.emotion == "alert"


def test_sim_to_real_gate_distinguishes_reproducible_and_unverified_evidence() -> None:
    spec = load_robot_spec(ROOT / "robot_spec.yaml")
    good = PolicyEvalEvidence(
        task="approach",
        git_commit="be408a0",
        config_hash="a1b2c3d4e5f6",
        frozen_checksums_verified=True,
        has_reproducible_logs=True,
        seen_episodes=200,
        seen_success_rate=0.92,
        unseen_episodes=200,
        unseen_success_rate=0.84,
        robot_falls=0,
        reflex_conflict_rate=0.01,
        noise_and_latency_enabled=True,
        reflex_enabled=True,
        tested_max_latency_ms=150.0,
    )
    assert evaluate_sim_to_real_gate(good, spec).passed is True

    from dataclasses import replace

    for bad_case in (
        replace(good, has_reproducible_logs=False),
        replace(good, frozen_checksums_verified=False),
        replace(good, robot_falls=1),
        replace(good, unseen_success_rate=0.75),
        replace(good, tested_max_latency_ms=80.0),
        replace(good, noise_and_latency_enabled=False),
    ):
        verdict = evaluate_sim_to_real_gate(bad_case, spec)
        assert verdict.passed is False
        assert len(verdict.reasons) >= 1
