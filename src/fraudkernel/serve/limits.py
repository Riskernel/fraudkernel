"""Request limits and latency reporting. Clocks are injectable so tests need no sleeping."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable

import numpy as np

__all__ = ["LatencyWindow", "RateLimiter"]


class RateLimiter:
    """Sliding-window limiter: at most ``limit`` hits per ``window`` seconds per key."""

    def __init__(self, limit: int, window: float = 60.0, clock: Callable[[], float] = time.monotonic) -> None:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        self.limit, self.window, self._clock = int(limit), float(window), clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> tuple[bool, float]:
        """Record a hit for ``key``. Returns (allowed, seconds to wait before the next hit would be allowed)."""
        now = self._clock()
        with self._lock:
            q = self._hits.setdefault(key, deque())
            while q and q[0] <= now - self.window:
                q.popleft()
            if len(q) >= self.limit:
                return False, max(0.0, q[0] + self.window - now)
            q.append(now)
            if len(self._hits) > 10_000:  # bound memory under key or address churn
                for k in [k for k, v in self._hits.items() if not v or v[-1] <= now - self.window]:
                    del self._hits[k]
            return True, 0.0


class LatencyWindow:
    """The last ``size`` latencies (microseconds) with percentiles."""

    def __init__(self, size: int = 10_000) -> None:
        self._values: deque[float] = deque(maxlen=size)
        self._lock = threading.Lock()

    def add(self, microseconds: float) -> None:
        """Record one latency."""
        with self._lock:
            self._values.append(float(microseconds))

    def summary(self) -> dict[str, float | int | None]:
        """Count, median and 99th percentile of the window (None when empty)."""
        with self._lock:
            v = np.asarray(self._values, dtype="float64")
        if v.size == 0:
            return {"n": 0, "p50_us": None, "p99_us": None}
        return {"n": int(v.size), "p50_us": float(np.percentile(v, 50)), "p99_us": float(np.percentile(v, 99))}
