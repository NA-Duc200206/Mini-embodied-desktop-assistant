"""High-level skill validation and safe execution through RobotInterface."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from brain.dialog.manager import DeskContext
from brain.vlm.schema import AssistantActionResponse
from interface.robot_interface import RobotInterface
from interface.types import Observation
from motion.learned.policy_runner import (
    PolicySkillRunner,
    SkillExecutionResult,
    SkillExecutionStatus,
    SkillPolicy,
)


@dataclass(frozen=True)
class PlanValidationResult:
    """Result of validating a VLM action against scene context and available skills."""

    valid: bool
    reason: str
    response: AssistantActionResponse


class SkillPlanner:
    """Validates VLM JSON actions and executes skills strictly via `RobotInterface`."""

    def __init__(
        self,
        robot: RobotInterface,
        skill_policies: dict[str, SkillPolicy] | None = None,
        on_emotion: Callable[[str], None] | None = None,
    ) -> None:
        self._robot = robot
        self._policies: dict[str, SkillPolicy] = dict(skill_policies or {})
        self._on_emotion = on_emotion
        self._runner = PolicySkillRunner(robot)

    def register_policy(self, skill: str, policy: SkillPolicy) -> None:
        """Register or update the policy executed for `skill`."""
        self._policies[skill] = policy

    def _emit_emotion(self, emotion: str) -> None:
        if self._on_emotion is not None:
            self._on_emotion(emotion)

    def validate(
        self,
        action: AssistantActionResponse,
        context: DeskContext,
    ) -> PlanValidationResult:
        """Check whether `action` targets valid scene entities and registered skills."""
        skill = action.skill
        if skill in ("stop", "none", "emote", "gesture"):
            return PlanValidationResult(valid=True, reason="ok", response=action)

        if skill in ("approach", "look_at"):
            if not action.target:
                return PlanValidationResult(
                    valid=False,
                    reason=f"Thiếu mục tiêu cho kỹ năng '{skill}'.",
                    response=action,
                )
            if action.target not in context.visible_objects:
                return PlanValidationResult(
                    valid=False,
                    reason=f"Không tìm thấy mục tiêu '{action.target}' trên bàn.",
                    response=action,
                )
            if skill not in self._policies:
                return PlanValidationResult(
                    valid=False,
                    reason=f"Chưa có policy đăng ký cho kỹ năng '{skill}'.",
                    response=action,
                )
            return PlanValidationResult(valid=True, reason="ok", response=action)

        if skill == "push_to":
            if not action.target or action.target not in context.visible_objects:
                return PlanValidationResult(
                    valid=False,
                    reason=f"Không tìm thấy mục tiêu '{action.target}' trên bàn.",
                    response=action,
                )
            if not action.zone or action.zone not in context.goal_zones:
                return PlanValidationResult(
                    valid=False,
                    reason=f"Vùng đích '{action.zone}' không hợp lệ.",
                    response=action,
                )
            if "push_to" not in self._policies:
                return PlanValidationResult(
                    valid=False,
                    reason="Chưa có policy đăng ký cho kỹ năng 'push_to'.",
                    response=action,
                )
            return PlanValidationResult(valid=True, reason="ok", response=action)

        return PlanValidationResult(
            valid=False,
            reason=f"Kỹ năng '{skill}' không được hỗ trợ.",
            response=action,
        )

    def execute(
        self,
        action: AssistantActionResponse,
        context: DeskContext,
        *,
        max_steps: int = 20,
        is_done: Callable[[Observation, int], bool] | None = None,
        abort_on_edge: bool = False,
    ) -> SkillExecutionResult:
        """Validate `action` and run it through `RobotInterface`."""
        check = self.validate(action, context)
        if not check.valid:
            self._emit_emotion("alert")
            return SkillExecutionResult(
                skill=action.skill,
                target=action.target,
                zone=action.zone,
                status=SkillExecutionStatus.REJECTED,
                success=False,
                steps=0,
                duration_s=0.0,
                reflex_triggered=False,
                edge_events=0,
                detail=check.reason,
            )

        if action.skill == "stop":
            self._robot.emergency_stop()
            self._emit_emotion("alert")
            return SkillExecutionResult(
                skill="stop",
                target=None,
                zone=None,
                status=SkillExecutionStatus.STOPPED_BY_SAFETY,
                success=True,
                steps=0,
                duration_s=0.0,
                reflex_triggered=True,
                edge_events=0,
                detail="Đã gọi emergency_stop() qua RobotInterface.",
            )

        if action.skill in ("none", "emote", "gesture"):
            self._emit_emotion(action.emotion)
            return SkillExecutionResult(
                skill=action.skill,
                target=action.target,
                zone=action.zone,
                status=SkillExecutionStatus.COMPLETED,
                success=True,
                steps=0,
                duration_s=0.0,
                reflex_triggered=False,
                edge_events=0,
                detail=f"Thực hiện phản hồi '{action.skill}' không cần di chuyển bánh xe.",
            )

        self._emit_emotion(action.emotion)
        policy = self._policies[action.skill]
        result = self._runner.run_skill(
            action.skill,
            policy,
            target=action.target,
            zone=action.zone,
            max_steps=max_steps,
            is_done=is_done,
            abort_on_edge=abort_on_edge,
        )
        if not result.success:
            self._emit_emotion("alert")
        return result
