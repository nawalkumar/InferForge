"""Protocol structural conformance with fakes (no GPU)."""

from __future__ import annotations

from datetime import UTC, datetime

from inference_bench.domain import (
    BackendCapabilities,
    BackendKind,
    BenchmarkConfig,
    MetricAvailability,
    TelemetrySample,
    WorkloadSpec,
)
from inference_bench.protocols import BackendAdapter, Clock, TelemetryProvider, Workload


class FakeClock:
    def __init__(self) -> None:
        self._t = 0

    def now_ns(self) -> int:
        self._t += 1_000_000
        return self._t


class FakeWorkload:
    def __init__(self, spec: WorkloadSpec) -> None:
        self._spec = spec
        self.prepared = False
        self.cleaned = False

    @property
    def spec(self) -> WorkloadSpec:
        return self._spec

    def prepare(self, batch_size: int, device: str, seed: int) -> None:
        self.prepared = True

    def invoke(self):
        return None

    def synchronize(self) -> None:
        return None

    def cleanup(self) -> None:
        self.cleaned = True


class FakeBackend:
    kind = BackendKind.CPU

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(kind=self.kind, available=True, devices=("cpu",))

    def create_workload(self, spec: WorkloadSpec, config: BenchmarkConfig) -> Workload:
        return FakeWorkload(spec)


class FakeTelemetry:
    name = "fake"

    def is_available(self) -> tuple[bool, str | None]:
        return True, None

    def sample(self, device: str) -> TelemetrySample:
        return TelemetrySample(
            timestamp_utc=datetime.now(tz=UTC),
            elapsed_ms=0.0,
            provider=self.name,
            availability=MetricAvailability.AVAILABLE,
            gpu_utilization_percent=0.0,
        )

    def close(self) -> None:
        return None


def test_fake_types_satisfy_protocols():
    assert isinstance(FakeClock(), Clock)
    spec = WorkloadSpec(
        workload_id="w",
        display_name="W",
        workload_version="1",
        input_shape=[1],
        batch_size=1,
        precision=None,
        seed=0,
    )
    workload = FakeWorkload(spec)
    assert isinstance(workload, Workload)
    assert isinstance(FakeBackend(), BackendAdapter)
    assert isinstance(FakeTelemetry(), TelemetryProvider)
