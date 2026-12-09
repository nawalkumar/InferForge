"""Monotonic clock implementations for the benchmark engine (FR-14)."""

from __future__ import annotations

import time


class PerfCounterClock:
    """Production monotonic clock backed by ``time.perf_counter_ns``."""

    def now_ns(self) -> int:
        return time.perf_counter_ns()
