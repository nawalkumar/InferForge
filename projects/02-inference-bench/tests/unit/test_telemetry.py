"""Telemetry collector and unavailable-provider tests (FR-06, AC-FR-06)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from tests.unit.fakes import FakeClock

from inference_bench.backends import create_workload_for_config
from inference_bench.domain import (
    BackendKind,
    BenchmarkConfig,
    MetricAvailability,
    TimingMethod,
)
from inference_bench.engine import BenchmarkEngine
from inference_bench.telemetry import (
    DEFAULT_TELEMETRY_INTERVAL_MS,
    TelemetryCollector,
    UnavailableTelemetryProvider,
    effective_telemetry_interval_ms,
    resolve_telemetry_provider,
)
from inference_bench.workloads import SYNTHETIC_MATMUL_ID, build_synthetic_matmul_spec


def test_default_interval():
    assert effective_telemetry_interval_ms(None) == DEFAULT_TELEMETRY_INTERVAL_MS
    assert effective_telemetry_interval_ms(250) == 250


def test_unavailable_provider_cpu_resolve():
    provider = resolve_telemetry_provider("cpu")
    ok, reason = provider.is_available()
    assert ok is False
    assert reason == "cpu_device_no_gpu_telemetry"
    sample = provider.sample("cpu")
    assert sample.availability is MetricAvailability.UNSUPPORTED
    assert sample.gpu_utilization_percent is None
    assert sample.unavailable_reason == "cpu_device_no_gpu_telemetry"
    provider.close()


def test_collector_interval_gating_no_busy_loop():
    provider = UnavailableTelemetryProvider("test", availability=MetricAvailability.UNAVAILABLE)
    # step 10ms per now_ns call; interval 50ms
    clock = FakeClock(start_ns=0, step_ns=10_000_000)
    stamps = iter(
        [
            datetime(2026, 1, 1, tzinfo=UTC),
            datetime(2026, 1, 1, microsecond=1, tzinfo=UTC),
            datetime(2026, 1, 1, microsecond=2, tzinfo=UTC),
        ]
    )
    collector = TelemetryCollector(
        provider,
        device="cpu",
        interval_ms=50,
        clock=clock,
        utc_now=lambda: next(stamps),
    )
    collector.start()  # sample 1
    collector.tick()  # too soon
    collector.tick()  # too soon
    # Advance enough via clock calls inside tick/start already; force by stop
    collector.stop()  # force sample 2
    assert len(collector.samples) == 2
    assert collector.samples[0].elapsed_ms == pytest.approx(0.0)
    assert collector.active is False
    collector.close()
    assert collector.active is False


def test_collector_rejects_duplicate_start():
    provider = UnavailableTelemetryProvider("x")
    collector = TelemetryCollector(provider, device="cpu", interval_ms=100, clock=FakeClock())
    collector.start()
    with pytest.raises(Exception, match="already active"):
        collector.start()
    collector.stop()
    collector.close()


def test_engine_cpu_telemetry_unavailable_does_not_break_benchmark():
    config = BenchmarkConfig(
        workload_id=SYNTHETIC_MATMUL_ID,
        backend=BackendKind.CPU,
        device="cpu",
        batch_size=1,
        warmup_iterations=1,
        measurement_iterations=3,
        seed=1,
        telemetry_enabled=True,
        telemetry_interval_ms=50,
        timing_method=TimingMethod.HOST_WALL,
    )
    spec = build_synthetic_matmul_spec(matrix_size=4, seed=1)
    workload = create_workload_for_config(config, spec)
    result = BenchmarkEngine(clock=FakeClock(step_ns=20_000_000)).run(config, workload)
    assert result.accounting.completed == 3
    assert result.telemetry_interval_ms == 50
    assert result.telemetry_provider == "unavailable"
    assert any(w.code == "telemetry_unavailable" for w in result.warnings)
    assert len(result.telemetry_samples) >= 1
    assert all(s.gpu_utilization_percent is None for s in result.telemetry_samples)
    # latency still present — telemetry did not erase samples
    assert result.latency.sample_count == 3


def test_telemetry_disabled_has_no_samples():
    config = BenchmarkConfig(
        workload_id=SYNTHETIC_MATMUL_ID,
        backend=BackendKind.CPU,
        device="cpu",
        batch_size=1,
        warmup_iterations=0,
        measurement_iterations=2,
        seed=0,
        telemetry_enabled=False,
        timing_method=TimingMethod.HOST_WALL,
    )
    workload = create_workload_for_config(config, build_synthetic_matmul_spec(matrix_size=4))
    result = BenchmarkEngine(clock=FakeClock()).run(config, workload)
    assert result.telemetry_samples == ()
    assert result.telemetry_interval_ms is None
    assert result.telemetry_provider is None


def test_collector_records_sample_exceptions():
    class BoomProvider:
        name = "boom"

        def is_available(self) -> tuple[bool, str | None]:
            return True, None

        def sample(self, device: str):
            raise RuntimeError("sample blew up")

        def close(self) -> None:
            return None

    collector = TelemetryCollector(
        BoomProvider(),  # type: ignore[arg-type]
        device="cuda:0",
        interval_ms=1,
        clock=FakeClock(),
    )
    collector.start()
    assert collector.samples[0].availability is MetricAvailability.ERROR
    assert any(w.code == "telemetry_sample_failed" for w in collector.warnings)
    collector.stop()
    collector.close()


def test_collector_close_failure_becomes_warning():
    class CloseFail(UnavailableTelemetryProvider):
        def close(self) -> None:
            raise RuntimeError("close failed")

    collector = TelemetryCollector(
        CloseFail("x"),
        device="cpu",
        interval_ms=10,
        clock=FakeClock(),
    )
    collector.start()
    collector.stop()
    collector.close()
    assert any(w.code == "telemetry_close_failed" for w in collector.warnings)
