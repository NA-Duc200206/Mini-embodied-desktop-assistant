"""Strict JSON schema, retry interpreter, and deterministic rule-based VLM client."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

VALID_EMOTIONS: tuple[str, ...] = (
    "neutral",
    "happy",
    "thinking",
    "listening",
    "alert",
    "sleepy",
)
VALID_SKILLS: tuple[str, ...] = (
    "none",
    "look_at",
    "approach",
    "push_to",
    "emote",
    "gesture",
    "stop",
)

EmotionLiteral = Literal["neutral", "happy", "thinking", "listening", "alert", "sleepy"]
SkillLiteral = Literal["none", "look_at", "approach", "push_to", "emote", "gesture", "stop"]

_OBJECT_ALIASES: dict[str, str] = {
    "mug_red": "mug_red",
    "red mug": "mug_red",
    "cốc đỏ": "mug_red",
    "ly đỏ": "mug_red",
    "block_blue": "block_blue",
    "blue block": "block_blue",
    "khối xanh": "block_blue",
    "pen_black": "pen_black",
    "black pen": "pen_black",
    "bút đen": "pen_black",
    "cây bút": "pen_black",
    "sticky_note_yellow": "sticky_note_yellow",
    "sticky note": "sticky_note_yellow",
    "giấy note": "sticky_note_yellow",
    "bottle_green": "bottle_green",
    "chai xanh": "bottle_green",
    "can_silver": "can_silver",
    "lon bạc": "can_silver",
    "cube_orange": "cube_orange",
    "khối cam": "cube_orange",
    "eraser_white": "eraser_white",
    "cục tẩy": "eraser_white",
}

_ZONE_ALIASES: dict[str, str] = {
    "goal_center": "goal_center",
    "goal_zone": "goal_center",
    "vùng đích": "goal_center",
    "ô đích": "goal_center",
    "goal": "goal_center",
}


class AssistantActionResponse(BaseModel):
    """Validated JSON schema emitted by the VLM layer."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    speech: str = Field(min_length=1)
    emotion: EmotionLiteral = "neutral"
    skill: SkillLiteral = "none"
    target: str | None = None
    zone: str | None = None

    @model_validator(mode="after")
    def _validate_skill_arguments(self) -> AssistantActionResponse:
        if self.skill in ("look_at", "approach") and not self.target:
            raise ValueError(f"Skill '{self.skill}' requires a non-empty target")
        if self.skill == "push_to" and (not self.target or not self.zone):
            raise ValueError("Skill 'push_to' requires both non-empty target and zone")
        return self


class VLMClient(Protocol):
    """Language/vision-language client returning a raw JSON string."""

    def generate_json(
        self,
        user_text: str,
        scene_context: dict[str, Any],
        history: list[dict[str, str]],
        image: np.ndarray | None = None,
        feedback: str | None = None,
    ) -> str:
        """Produce a JSON response string matching `AssistantActionResponse`."""


@dataclass(frozen=True)
class VLMInterpretResult:
    """Result from `StructuredVLMInterpreter.interpret`."""

    response: AssistantActionResponse
    attempts: int
    used_fallback: bool
    latency_ms: float


def _strip_code_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _safe_fallback_response() -> AssistantActionResponse:
    return AssistantActionResponse(
        speech="Xin lỗi, tôi chưa hiểu rõ yêu cầu nên sẽ giữ nguyên vị trí an toàn.",
        emotion="alert",
        skill="none",
        target=None,
        zone=None,
    )


class StructuredVLMInterpreter:
    """Validates VLM JSON output with bounded retry and safe fallback."""

    def __init__(self, client: VLMClient, max_retries: int = 2) -> None:
        if max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {max_retries}")
        self._client = client
        self._max_retries = int(max_retries)

    def interpret(
        self,
        user_text: str,
        scene_context: dict[str, Any],
        history: list[dict[str, str]],
        image: np.ndarray | None = None,
    ) -> VLMInterpretResult:
        t0 = time.perf_counter()
        feedback: str | None = None
        total_attempts = 1 + self._max_retries

        for attempt in range(1, total_attempts + 1):
            raw = self._client.generate_json(
                user_text=user_text,
                scene_context=scene_context,
                history=history,
                image=image,
                feedback=feedback,
            )
            cleaned = _strip_code_fences(raw)
            try:
                parsed = json.loads(cleaned)
                validated = AssistantActionResponse.model_validate(parsed)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                return VLMInterpretResult(
                    response=validated,
                    attempts=attempt,
                    used_fallback=False,
                    latency_ms=latency_ms,
                )
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                feedback = f"Invalid JSON or schema: {exc}"

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return VLMInterpretResult(
            response=_safe_fallback_response(),
            attempts=total_attempts,
            used_fallback=True,
            latency_ms=latency_ms,
        )


def _extract_target(text_lower: str, visible_objects: list[str]) -> str | None:
    for alias, canonical in _OBJECT_ALIASES.items():
        if alias in text_lower:
            return canonical
    for obj_id in visible_objects:
        if obj_id.lower() in text_lower:
            return obj_id
    id_match = re.search(r"\b([a-z]+_[a-z0-9_]+)\b", text_lower)
    if id_match:
        return id_match.group(1)
    return visible_objects[0] if visible_objects else None


def _extract_zone(text_lower: str, goal_zones: list[str]) -> str | None:
    for zone_id in goal_zones:
        if zone_id.lower() in text_lower:
            return zone_id
    for alias, canonical in _ZONE_ALIASES.items():
        if alias in text_lower:
            if canonical in goal_zones:
                return canonical
            return goal_zones[0] if goal_zones else canonical
    return goal_zones[0] if goal_zones else None


class RuleBasedVLMClient:
    """Deterministic Vietnamese/English VLM client for sim & integration testing."""

    def generate_json(
        self,
        user_text: str,
        scene_context: dict[str, Any],
        history: list[dict[str, str]],
        image: np.ndarray | None = None,
        feedback: str | None = None,
    ) -> str:
        _ = (history, image, feedback)
        text_lower = user_text.strip().lower()
        visible = [str(x) for x in scene_context.get("visible_objects", ())]
        zones = [str(x) for x in scene_context.get("goal_zones", ())]

        if any(k in text_lower for k in ("dừng", "stop", "halt", "khẩn cấp")):
            payload = {
                "speech": "Đã kích hoạt dừng khẩn cấp ngay lập tức.",
                "emotion": "alert",
                "skill": "stop",
                "target": None,
                "zone": None,
            }
            return json.dumps(payload, ensure_ascii=False)

        if any(k in text_lower for k in ("thấy gì", "what do you see", "trên bàn có gì")):
            items = ", ".join(visible) if visible else "chưa phát hiện vật nào"
            payload = {
                "speech": f"Tôi đang thấy trên bàn: {items}.",
                "emotion": "happy",
                "skill": "none",
                "target": None,
                "zone": None,
            }
            return json.dumps(payload, ensure_ascii=False)

        if any(k in text_lower for k in ("đẩy", "push")):
            target = _extract_target(text_lower, visible)
            zone = _extract_zone(text_lower, zones) or "goal_center"
            if target is not None:
                payload = {
                    "speech": f"Tôi sẽ đẩy {target} vào {zone}.",
                    "emotion": "thinking",
                    "skill": "push_to",
                    "target": target,
                    "zone": zone,
                }
                return json.dumps(payload, ensure_ascii=False)

        if any(
            k in text_lower
            for k in ("tiến", "lại gần", "đến gần", "approach", "go to", "move to")
        ):
            target = _extract_target(text_lower, visible)
            if target is not None:
                payload = {
                    "speech": f"Tôi đang tiến lại gần {target}.",
                    "emotion": "happy",
                    "skill": "approach",
                    "target": target,
                    "zone": None,
                }
                return json.dumps(payload, ensure_ascii=False)

        if any(k in text_lower for k in ("nhìn", "quay sang", "look at")):
            target = _extract_target(text_lower, visible)
            if target is not None:
                payload = {
                    "speech": f"Tôi đang hướng đầu nhìn về phía {target}.",
                    "emotion": "listening",
                    "skill": "look_at",
                    "target": target,
                    "zone": None,
                }
                return json.dumps(payload, ensure_ascii=False)

        payload = {
            "speech": "Tôi đã nghe rõ và sẵn sàng hỗ trợ bạn trên bàn làm việc.",
            "emotion": "happy",
            "skill": "none",
            "target": None,
            "zone": None,
        }
        return json.dumps(payload, ensure_ascii=False)
