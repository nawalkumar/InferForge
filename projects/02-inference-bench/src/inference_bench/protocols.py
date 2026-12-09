"""Framework-independent protocols (M02).

Implementations of backends/workloads/telemetry belong in later milestones.
Domain models must not import optional GPU libraries; these protocols stay pure.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from inference_bench.domain import (
    BackendCapabilities,
    BackendKind,
    BenchmarkConfig,
    TelemetrySample,
    WorkloadSpec,
)


@runtime_checkable
class Clock(Protocol):
    """Monotonic high-resolution clock injectable for tests (FR-14)."""

    def now_ns(self) -> int:
        """Return a monotonic timestamp in nanoseconds."""
        ...


@runtime_checkable
class Workload(Protocol):
    """Benchmark unit of work.

    Concurrent safety (DEC-M06-11): workloads used with ``concurrency>1`` must
    set ``supports_concurrent_invokes=True`` and ensure ``invoke`` /
    ``synchronize`` are safe under concurrent host threads. The engine rejects
    ``concurrency>1`` when the attribute is missing or false. Declaring support
    does **not** claim GPU kernel parallelism.
    """

    @property
    def spec(self) -> WorkloadSpec: ...

    def prepare(self, batch_size: int, device: str, seed: int) -> None: ...

    def invoke(self) -> Any: ...

    def synchronize(self) -> None:
        """Backend-specific sync boundary; may be a no-op on CPU."""
        ...

    def cleanup(self) -> None: ...


@runtime_checkable
class BackendAdapter(Protocol):
    @property
    def kind(self) -> BackendKind: ...

    def capabilities(self) -> BackendCapabilities: ...

    def create_workload(self, spec: WorkloadSpec, config: BenchmarkConfig) -> Workload: ...


@runtime_checkable
class TelemetryProvider(Protocol):
    @property
    def name(self) -> str: ...

    def is_available(self) -> tuple[bool, str | None]: ...

    def sample(self, device: str) -> TelemetrySample: ...

    def close(self) -> None: ...
