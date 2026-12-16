"""Fixed-step FIFO delay queue for simulating PC-MCU communication latency."""

from __future__ import annotations

from collections import deque

import numpy as np


def delay_steps_from_ms(latency_ms: float, loop_hz: float) -> int:
    """Convert latency in milliseconds to integer control ticks at `loop_hz`."""
    if latency_ms < 0.0:
        raise ValueError(f"latency_ms must be >= 0, got {latency_ms}")
    if loop_hz <= 0.0:
        raise ValueError(f"loop_hz must be > 0, got {loop_hz}")
    return int(round((latency_ms / 1000.0) * loop_hz))


class LatencyQueue:
    """Delays vector commands/observations by `delay_steps` steps when enabled."""

    def __init__(self, delay_steps: int, enabled: bool = True) -> None:
        if delay_steps < 0:
            raise ValueError(f"delay_steps must be >= 0, got {delay_steps}")
        self.delay_steps = delay_steps
        self.enabled = enabled
        self._queue: deque[np.ndarray] | None = None

    def reset(self) -> None:
        self._queue = None

    def push_and_pop(self, item: np.ndarray) -> np.ndarray:
        arr = np.asarray(item).copy()
        if not self.enabled or self.delay_steps == 0:
            return arr

        if self._queue is None:
            self._queue = deque(
                (np.zeros_like(arr) for _ in range(self.delay_steps)),
                maxlen=self.delay_steps + 1,
            )

        self._queue.append(arr)
        return self._queue.popleft().copy()
