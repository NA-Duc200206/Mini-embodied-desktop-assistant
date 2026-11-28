"""Abstract hardware-agnostic RobotInterface (Rule 3)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from interface.spec import RobotSpec
from interface.types import ActionChunk, Observation


class RobotInterface(ABC):
    """Unified interface implemented by both SimRobotBackend and RealRobotBackend."""

    @abstractmethod
    def get_observation(self) -> Observation:
        """Return the latest sensor observation (no privileged state)."""

    @abstractmethod
    def send_action_chunk(self, chunk: ActionChunk) -> None:
        """Validate and queue a normalized [T, 4] policy action chunk."""

    @abstractmethod
    def emergency_stop(self) -> None:
        """Immediately halt all wheel/neck actuation until reset()."""

    @abstractmethod
    def reset(self, seed: int | None = None) -> Observation:
        """Reset robot state (and clear emergency stop), returning initial Observation."""

    @abstractmethod
    def spec(self) -> RobotSpec:
        """Return the active RobotSpec."""

    @abstractmethod
    def close(self) -> None:
        """Release any backend resources (simulation context, sockets, threads)."""
