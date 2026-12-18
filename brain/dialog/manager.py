"""Dialog history, tabletop context, reminders, and Pomodoro state."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Literal


@dataclass(frozen=True)
class DialogTurn:
    """Single user or assistant turn in conversation history."""

    role: Literal["user", "assistant"]
    text: str
    timestamp_s: float
    skill: str | None = None
    emotion: str | None = None


@dataclass(frozen=True)
class DeskContext:
    """Current non-privileged tabletop scene summary exposed to VLM and Planner."""

    visible_objects: tuple[str, ...] = ()
    goal_zones: tuple[str, ...] = ()
    last_robot_status: str = "idle"


class DialogManager:
    """Tracks bounded conversation history, desk context, reminders, and Pomodoro."""

    def __init__(
        self,
        max_turns: int = 20,
        desk_context: DeskContext | None = None,
    ) -> None:
        if max_turns < 1:
            raise ValueError(f"max_turns must be >= 1, got {max_turns}")
        self._turns: deque[DialogTurn] = deque(maxlen=max_turns)
        self._desk_context = desk_context or DeskContext()
        self.reminders: list[str] = []
        self.pomodoro_minutes: int | None = None

    @property
    def desk_context(self) -> DeskContext:
        return self._desk_context

    @property
    def history(self) -> tuple[DialogTurn, ...]:
        return tuple(self._turns)

    def update_desk_context(
        self,
        *,
        visible_objects: tuple[str, ...] | list[str] | None = None,
        goal_zones: tuple[str, ...] | list[str] | None = None,
        last_robot_status: str | None = None,
    ) -> DeskContext:
        self._desk_context = DeskContext(
            visible_objects=(
                tuple(visible_objects)
                if visible_objects is not None
                else self._desk_context.visible_objects
            ),
            goal_zones=(
                tuple(goal_zones) if goal_zones is not None else self._desk_context.goal_zones
            ),
            last_robot_status=(
                last_robot_status
                if last_robot_status is not None
                else self._desk_context.last_robot_status
            ),
        )
        return self._desk_context

    def add_user_turn(self, text: str, timestamp_s: float = 0.0) -> None:
        self._turns.append(DialogTurn(role="user", text=text, timestamp_s=float(timestamp_s)))

    def add_assistant_turn(
        self,
        text: str,
        timestamp_s: float = 0.0,
        *,
        skill: str | None = None,
        emotion: str | None = None,
    ) -> None:
        self._turns.append(
            DialogTurn(
                role="assistant",
                text=text,
                timestamp_s=float(timestamp_s),
                skill=skill,
                emotion=emotion,
            )
        )

    def add_reminder(self, text: str) -> None:
        cleaned = text.strip()
        if cleaned:
            self.reminders.append(cleaned)

    def start_pomodoro(self, minutes: int = 25) -> None:
        if minutes < 1:
            raise ValueError(f"Pomodoro minutes must be >= 1, got {minutes}")
        self.pomodoro_minutes = int(minutes)

    def history_dicts(self) -> list[dict[str, str]]:
        return [{"role": t.role, "text": t.text} for t in self._turns]

    def scene_context_dict(self) -> dict[str, Any]:
        return {
            "visible_objects": list(self._desk_context.visible_objects),
            "goal_zones": list(self._desk_context.goal_zones),
            "last_robot_status": self._desk_context.last_robot_status,
            "reminders": list(self.reminders),
            "pomodoro_minutes": self.pomodoro_minutes,
        }
