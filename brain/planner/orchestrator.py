"""End-to-end voice -> VLM -> planner -> RobotInterface -> TTS orchestrator."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from brain.audio.pipeline import AudioPipeline, AudioSegment, SpeechAudio, TranscriptResult
from brain.dialog.manager import DialogManager
from brain.planner.planner import SkillPlanner
from brain.vlm.schema import AssistantActionResponse, StructuredVLMInterpreter
from interface.robot_interface import RobotInterface
from interface.types import Observation
from motion.learned.policy_runner import SkillExecutionResult, SkillExecutionStatus


@dataclass(frozen=True)
class TurnLatencyBreakdown:
    """Per-stage latencies measured in milliseconds for one assistant turn."""

    vad_ms: float
    stt_ms: float
    vlm_ms: float
    plan_and_exec_ms: float
    tts_ms: float
    total_ms: float


@dataclass(frozen=True)
class AssistantTurnResult:
    """Full end-to-end result of handling a single spoken or text request."""

    transcript: TranscriptResult | None
    vlm_response: AssistantActionResponse
    vlm_attempts: int
    vlm_used_fallback: bool
    execution: SkillExecutionResult
    spoken_text: str
    tts_audio: SpeechAudio
    emotion: str
    latencies: TurnLatencyBreakdown


def _compose_spoken_reply(
    vlm_resp: AssistantActionResponse,
    execution: SkillExecutionResult,
) -> tuple[str, str]:
    if execution.status == SkillExecutionStatus.REJECTED:
        return (f"Không thể thực hiện yêu cầu: {execution.detail}", "alert")
    if execution.status == SkillExecutionStatus.STOPPED_BY_SAFETY:
        if vlm_resp.skill == "stop":
            return (vlm_resp.speech, "alert")
        return (f"Đã dừng lại vì lớp an toàn: {execution.detail}", "alert")
    if execution.status == SkillExecutionStatus.ERROR:
        return (f"Gặp lỗi khi thực thi kỹ năng: {execution.detail}", "alert")
    if execution.status == SkillExecutionStatus.TIMEOUT:
        return (f"Chưa hoàn thành kỹ năng trong thời gian cho phép: {execution.detail}", "alert")
    if vlm_resp.skill in ("approach", "push_to", "look_at"):
        suffix = " (đã có cảnh báo mép bàn)." if execution.reflex_triggered else "."
        return (f"{vlm_resp.speech} Hoàn tất sau {execution.steps} bước{suffix}", vlm_resp.emotion)
    return (vlm_resp.speech, vlm_resp.emotion)


class AssistantOrchestrator:
    """Wires AudioPipeline, DialogManager, StructuredVLMInterpreter, SkillPlanner & Robot."""

    def __init__(
        self,
        audio: AudioPipeline,
        vlm: StructuredVLMInterpreter,
        dialog: DialogManager,
        planner: SkillPlanner,
        robot: RobotInterface,
    ) -> None:
        self._audio = audio
        self._vlm = vlm
        self._dialog = dialog
        self._planner = planner
        self._robot = robot

    def handle_audio(
        self,
        segment: AudioSegment,
        *,
        max_steps: int = 15,
        is_done: Callable[[Observation, int], bool] | None = None,
        abort_on_edge: bool = False,
    ) -> AssistantTurnResult:
        """Process spoken `AudioSegment` through the complete assistant pipeline."""
        turn_t0 = time.perf_counter()
        obs = self._robot.get_observation()

        speech_ok, transcript, vad_ms = self._audio.listen_and_transcribe(segment)
        if not speech_ok or transcript is None:
            idle_resp = AssistantActionResponse(
                speech="Tôi chưa nghe thấy lời nói rõ ràng.",
                emotion="listening",
                skill="none",
            )
            idle_exec = SkillExecutionResult(
                skill="none",
                target=None,
                zone=None,
                status=SkillExecutionStatus.COMPLETED,
                success=True,
                steps=0,
                duration_s=0.0,
                reflex_triggered=False,
                edge_events=0,
                detail="No active speech detected by VAD/STT.",
            )
            tts_t0 = time.perf_counter()
            tts_audio = self._audio.speak(idle_resp.speech, language=segment.language_hint)
            tts_ms = (time.perf_counter() - tts_t0) * 1000.0
            total_ms = (time.perf_counter() - turn_t0) * 1000.0
            return AssistantTurnResult(
                transcript=None,
                vlm_response=idle_resp,
                vlm_attempts=0,
                vlm_used_fallback=False,
                execution=idle_exec,
                spoken_text=idle_resp.speech,
                tts_audio=tts_audio,
                emotion=idle_resp.emotion,
                latencies=TurnLatencyBreakdown(
                    vad_ms=vad_ms,
                    stt_ms=0.0,
                    vlm_ms=0.0,
                    plan_and_exec_ms=0.0,
                    tts_ms=tts_ms,
                    total_ms=total_ms,
                ),
            )

        self._dialog.add_user_turn(transcript.text, timestamp_s=obs.timestamp_s)

        vlm_result = self._vlm.interpret(
            user_text=transcript.text,
            scene_context=self._dialog.scene_context_dict(),
            history=self._dialog.history_dicts(),
            image=obs.image,
        )

        exec_t0 = time.perf_counter()
        execution = self._planner.execute(
            vlm_result.response,
            self._dialog.desk_context,
            max_steps=max_steps,
            is_done=is_done,
            abort_on_edge=abort_on_edge,
        )
        plan_and_exec_ms = (time.perf_counter() - exec_t0) * 1000.0

        spoken_text, final_emotion = _compose_spoken_reply(vlm_result.response, execution)

        tts_t0 = time.perf_counter()
        tts_audio = self._audio.speak(spoken_text, language=transcript.language)
        tts_ms = (time.perf_counter() - tts_t0) * 1000.0

        latest_obs = self._robot.get_observation()
        self._dialog.update_desk_context(last_robot_status=str(execution.status))
        self._dialog.add_assistant_turn(
            spoken_text,
            timestamp_s=latest_obs.timestamp_s,
            skill=execution.skill,
            emotion=final_emotion,
        )
        total_ms = (time.perf_counter() - turn_t0) * 1000.0

        return AssistantTurnResult(
            transcript=transcript,
            vlm_response=vlm_result.response,
            vlm_attempts=vlm_result.attempts,
            vlm_used_fallback=vlm_result.used_fallback,
            execution=execution,
            spoken_text=spoken_text,
            tts_audio=tts_audio,
            emotion=final_emotion,
            latencies=TurnLatencyBreakdown(
                vad_ms=vad_ms,
                stt_ms=transcript.latency_ms,
                vlm_ms=vlm_result.latency_ms,
                plan_and_exec_ms=plan_and_exec_ms,
                tts_ms=tts_ms,
                total_ms=total_ms,
            ),
        )

    def handle_text(
        self,
        text: str,
        language: str = "vi",
        *,
        max_steps: int = 15,
        is_done: Callable[[Observation, int], bool] | None = None,
        abort_on_edge: bool = False,
    ) -> AssistantTurnResult:
        """Convenience wrapper routing a text utterance through the full audio/planner flow."""
        t = np.arange(1600, dtype=np.float32) / 16000.0
        samples = (0.2 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
        segment = AudioSegment(
            samples=samples,
            sample_rate_hz=16000,
            language_hint=language,
            transcript_hint=text,
        )
        return self.handle_audio(
            segment,
            max_steps=max_steps,
            is_done=is_done,
            abort_on_edge=abort_on_edge,
        )
