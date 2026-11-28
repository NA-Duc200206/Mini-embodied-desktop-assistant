"""Phase 0 skeleton RealRobotBackend (Wi-Fi -> ESP32-S3 transport implemented in Phase 5)."""

from __future__ import annotations

from interface.robot_interface import RobotInterface
from interface.spec import RobotSpec
from interface.types import ActionChunk, Observation


class RealRobotBackend(RobotInterface):
    """Hardware backend placeholder enforcing RobotSpec and ActionChunk contracts."""

    def __init__(self, spec: RobotSpec, host: str = "192.168.4.1", port: int = 8765) -> None:
        self._spec = spec
        self._host = host
        self._port = port

    def get_observation(self) -> Observation:
        raise NotImplementedError("RealRobotBackend hardware transport is implemented in Phase 5")

    def send_action_chunk(self, chunk: ActionChunk) -> None:
        chunk.validate(self._spec)
        raise NotImplementedError("RealRobotBackend hardware transport is implemented in Phase 5")

    def emergency_stop(self) -> None:
        raise NotImplementedError("RealRobotBackend hardware transport is implemented in Phase 5")

    def reset(self, seed: int | None = None) -> Observation:
        raise NotImplementedError("RealRobotBackend hardware transport is implemented in Phase 5")

    def spec(self) -> RobotSpec:
        return self._spec

    def close(self) -> None:
        return None
