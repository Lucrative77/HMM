from __future__ import annotations

import time
from typing import Any


class Timer:
    """基于 monotonic clock (time.perf_counter) 的阶段计时器。"""

    def __init__(self) -> None:
        self._start: float = 0.0
        self._end: float = 0.0
        self._running: bool = False

    def start(self) -> Timer:
        self._start = time.perf_counter()
        self._running = True
        return self

    def stop(self) -> float:
        if self._running:
            self._end = time.perf_counter()
            self._running = False
        return self.elapsed()

    def elapsed(self) -> float:
        return (time.perf_counter() if self._running else self._end) - self._start

    def __enter__(self) -> Timer:
        return self.start()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()
