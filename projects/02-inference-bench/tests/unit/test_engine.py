"""Deterministic M03 benchmark engine tests (no sleeps, no GPU)."""

from __future__ import annotations

import statistics

import pytest
from tests.unit.fakes import FakeClock, FakeWorkload

from inference_bench.domain import (
    BackendKind,
    BenchmarkConfig,
    MetricAvailability,
    RequestTerminalStatus,
    RunStatus,
    TimingMethod,
    WorkloadSpec,
)
from inference_bench.engine import BenchmarkEngine, run_benchmark
from inference_bench.errors import ConfigurationError
from inference_bench.statistics import LATENCY_SMALL_SAMPLE_SET


def _spec(**overrides: object) -> WorkloadSpec:
    base = {
        "workload_id": "synthetic-cpu",
        "display_name": "Synthetic CPU",
        "workload_version": "1.0",
        "input_shape": [1, 3, 8, 8],
        "batch_size": 1,
        "precision": None,
        "seed": 0,
        "parameters": {"mode": "noop"},
    }
    base.update(overrides)
    return WorkloadSpec(**base)  # type: ignore[arg-type]


def _config(**overrides: object) -> BenchmarkConfig:
    base = {
        "workload_id": "synthetic-cpu",
        "backend": BackendKind.CPU,
        "device": "cpu",
        "batch_size": 2,
        "warmup_iterations": 1,
        "measurement_iterations": 5,
        "concurrency": 1,
        "timing_method": TimingMethod.HOST_WALL,
    }
    base.update(overrides)
    return BenchmarkConfig(**base)  # type: ignore[arg-type]


def test_successful_lifecycle_ordering_and_cleanup():
    clock = FakeClock(step_ns=2_000_000)  # 2 ms per tick
    workload = FakeWorkload(_spec())
    result = BenchmarkEngine(clock=clock).run(_config(), workload)

    assert result.status is RunStatus.COMPLETED
    assert workload.prepare_calls == 1
    assert workload.cleanup_calls == 1
    assert workload.invoke_calls == 1 + 5  # warmup + measurement
    assert workload.sync_calls == 1 + 5 + 1  # warmup syncs + measurement syncs + pre-window
    assert workload.lifecycle[0] == "prepare"
    assert workload.lifecycle[-1] == "cleanup"
    assert "prepare" in workload.lifecycle
    assert workload.lifecycle.count("invoke") == 6
    assert result.accounting.offered == 5
    assert result.accounting.completed == 5
    assert result.accounting.failed == 0
    assert len(result.samples) == 5
    assert len(result.outcomes) == 5
    assert all(o.status is RequestTerminalStatus.COMPLETED for o in result.outcomes)
    assert result.latency.availability is MetricAvailability.AVAILABLE
    assert result.throughput.availability is MetricAvailability.AVAILABLE
    assert result.measurement_window_seconds is not None
    assert result.measurement_window_seconds > 0


def test_warmup_samples_excluded_from_statistics():
    # Preload timestamps so warmup work does not affect measurement durations.
    # Calls: prepare path uses: pre-window sync is after warmup.
    # Per measurement request: 1 now (submit/start) + 1 now (complete) = 2
    # Window open + window close = 2
    # warmup 2 invokes → 0 clock reads during warmup in our engine
    # So: 1 window_open + 5*2 measurement + 1 window_close = 12
    timestamps = [1000]
    for i in range(5):
        timestamps.append(10_000 + i * 10_000_000)  # submit
        timestamps.append(10_000 + i * 10_000_000 + 5_000_000)  # complete (+5ms)
    timestamps.append(100_000_000)  # window close
    clock = FakeClock(timestamps=timestamps)
    workload = FakeWorkload(_spec())
    result = BenchmarkEngine(clock=clock).run(
        _config(warmup_iterations=2, measurement_iterations=5), workload
    )
    assert workload.invoke_calls == 7
    assert result.accounting.offered == 5
    assert len(result.samples) == 5
    assert all(s.duration_ms == pytest.approx(5.0) for s in result.samples)
    assert result.latency.mean_ms == pytest.approx(5.0)


def test_measurement_budget_not_multiplied_by_concurrency():
    # concurrency must be 1 in M03; offered == measurement_iterations exactly.
    workload = FakeWorkload(_spec())
    result = BenchmarkEngine(clock=FakeClock()).run(
        _config(measurement_iterations=7, concurrency=1), workload
    )
    assert result.accounting.offered == 7
    assert workload.invoke_calls == 1 + 7  # default warmup 1


def test_cleanup_after_prepare_failure():
    workload = FakeWorkload(_spec(), prepare_error=RuntimeError("boom"))
    result = BenchmarkEngine(clock=FakeClock()).run(_config(), workload)
    assert result.status is RunStatus.FAILED
    assert workload.cleanup_calls == 0  # never prepared successfully
    assert workload.invoke_calls == 0
    assert result.accounting.offered == 0
    assert any("prepare failed" in e for e in result.errors)
    assert result.latency.availability is MetricAvailability.UNAVAILABLE


def test_cleanup_after_warmup_failure():
    workload = FakeWorkload(
        _spec(),
        sync_errors={1: RuntimeError("warmup sync failed")},
    )
    result = BenchmarkEngine(clock=FakeClock()).run(_config(warmup_iterations=1), workload)
    assert result.status is RunStatus.FAILED
    assert workload.cleanup_calls == 1
    assert any("warmup failed" in e for e in result.errors)


def test_cleanup_after_pre_window_sync_failure():
    # warmup_iterations=0 → first sync is the pre-window sync
    workload = FakeWorkload(
        _spec(),
        sync_errors={1: RuntimeError("pre-window sync")},
    )
    result = BenchmarkEngine(clock=FakeClock()).run(
        _config(warmup_iterations=0, measurement_iterations=3), workload
    )
    assert result.status is RunStatus.FAILED
    assert workload.cleanup_calls == 1
    assert any("pre-measurement synchronize failed" in e for e in result.errors)
    assert workload.invoke_calls == 0


def test_cleanup_after_invocation_failure_continues_remaining():
    # Fail the first measurement invoke (invoke call #2 after 1 warmup).
    workload = FakeWorkload(
        _spec(),
        invoke_errors={2: RuntimeError("invoke blew up")},
    )
    result = BenchmarkEngine(clock=FakeClock()).run(
        _config(warmup_iterations=1, measurement_iterations=3), workload
    )
    assert result.status is RunStatus.PARTIAL
    assert workload.cleanup_calls == 1
    assert result.accounting.offered == 3
    assert result.accounting.failed == 1
    assert result.accounting.completed == 2
    assert result.outcomes[0].status is RequestTerminalStatus.FAILED
    assert result.outcomes[0].error_type == "RuntimeError"


def test_cleanup_after_measurement_sync_failure():
    # warmup=0 → sync#1 pre-window; sync#2 first measurement
    workload = FakeWorkload(
        _spec(),
        sync_errors={2: RuntimeError("measurement sync")},
    )
    result = BenchmarkEngine(clock=FakeClock()).run(
        _config(warmup_iterations=0, measurement_iterations=2), workload
    )
    assert workload.cleanup_calls == 1
    assert result.accounting.failed >= 1
    assert result.status in {RunStatus.PARTIAL, RunStatus.FAILED}


def test_cleanup_failure_recorded_without_erasing_samples():
    workload = FakeWorkload(_spec(), cleanup_error=RuntimeError("cleanup nope"))
    result = BenchmarkEngine(clock=FakeClock()).run(
        _config(warmup_iterations=0, measurement_iterations=4), workload
    )
    assert result.status is RunStatus.COMPLETED
    assert len(result.samples) == 4
    assert any("cleanup failed" in e for e in result.errors)


def test_concurrency_greater_than_one_runs():
    from inference_bench.clock import PerfCounterClock

    workload = FakeWorkload(_spec())
    result = BenchmarkEngine(clock=PerfCounterClock()).run(
        _config(concurrency=2, warmup_iterations=0, measurement_iterations=4),
        workload,
    )
    assert result.accounting.offered == 4
    assert result.accounting.completed == 4
    assert any(w.code == "concurrency_not_gpu_parallelism" for w in result.warnings)


def test_reject_device_event_timing():
    with pytest.raises(ConfigurationError, match="host_wall"):
        BenchmarkEngine(clock=FakeClock()).run(
            _config(timing_method=TimingMethod.DEVICE_EVENT),
            FakeWorkload(_spec()),
        )


def test_workload_id_mismatch():
    with pytest.raises(ConfigurationError, match="workload_id"):
        BenchmarkEngine(clock=FakeClock()).run(
            _config(workload_id="other"),
            FakeWorkload(_spec()),
        )


def test_timeout_classifies_without_claiming_cancellation():
    # Each request: submit at T, complete at T+3_000_000_000 ns (3s) > timeout 1s
    # window_open, then for each of 2 reqs: submit, complete, then window_close
    timestamps = [
        0,  # window open
        1_000_000_000,  # submit 0
        4_000_000_000,  # complete 0 (3s later)
        5_000_000_000,  # submit 1
        8_000_000_000,  # complete 1
        9_000_000_000,  # window close
    ]
    clock = FakeClock(timestamps=timestamps)
    result = BenchmarkEngine(clock=clock).run(
        _config(
            warmup_iterations=0,
            measurement_iterations=2,
            timeout_seconds=1.0,
        ),
        FakeWorkload(_spec()),
    )
    assert result.accounting.timed_out == 2
    assert result.accounting.completed == 0
    assert result.accounting.cancelled == 0
    assert all(o.status is RequestTerminalStatus.TIMED_OUT for o in result.outcomes)
    assert all(o.error_type == "TimeoutDeadlineExceeded" for o in result.outcomes)
    assert result.samples == ()
    assert result.status is RunStatus.FAILED
    assert result.latency.availability is MetricAvailability.UNAVAILABLE


def test_timeout_none_never_times_out():
    timestamps = [
        0,
        0,
        10_000_000_000,  # 10s duration
        10_000_000_000,
        20_000_000_000,
        20_000_000_000,
    ]
    result = BenchmarkEngine(clock=FakeClock(timestamps=timestamps)).run(
        _config(warmup_iterations=0, measurement_iterations=2, timeout_seconds=None),
        FakeWorkload(_spec()),
    )
    assert result.accounting.timed_out == 0
    assert result.accounting.completed == 2
    assert result.status is RunStatus.COMPLETED


def test_invalid_negative_duration_marked_failed():
    # Clock goes backwards between submit and complete.
    timestamps = [
        100,  # window open
        1_000_000,  # submit
        500_000,  # complete earlier → negative duration
        2_000_000,  # window close
    ]
    result = BenchmarkEngine(clock=FakeClock(timestamps=timestamps)).run(
        _config(warmup_iterations=0, measurement_iterations=1),
        FakeWorkload(_spec()),
    )
    assert result.accounting.failed == 1
    assert result.outcomes[0].error_type == "InvalidDuration"
    assert result.samples == ()


def test_throughput_not_one_over_mean():
    # 4 completes, each 10ms execution; window deliberately 2.0s via timestamps.
    # Misderived 1/mean would be 100 req/s; correct is 4/2 = 2 req/s.
    timestamps = [0]  # window open
    t = 100
    for _ in range(4):
        timestamps.append(t)
        timestamps.append(t + 10_000_000)  # +10ms
        t += 20_000_000
    timestamps.append(2_000_000_000)  # window close at 2s from open (open was 0)
    result = BenchmarkEngine(clock=FakeClock(timestamps=timestamps)).run(
        _config(warmup_iterations=0, measurement_iterations=4, batch_size=3),
        FakeWorkload(_spec(batch_size=3)),
    )
    assert result.throughput.requests_per_second == pytest.approx(2.0)
    assert result.throughput.items_per_second == pytest.approx(6.0)
    assert result.throughput.requests_per_second != pytest.approx(100.0)


def test_request_ids_and_accounting_invariant():
    result = BenchmarkEngine(clock=FakeClock()).run(
        _config(warmup_iterations=0, measurement_iterations=3),
        FakeWorkload(_spec()),
    )
    ids = [o.request_id for o in result.outcomes]
    assert ids == ["m-0000", "m-0001", "m-0002"]
    acc = result.accounting
    assert acc.offered == acc.completed + acc.failed + acc.timed_out + acc.cancelled
    assert acc.started == acc.offered


def test_empty_valid_sample_set_from_all_failures():
    workload = FakeWorkload(
        _spec(),
        invoke_errors={1: RuntimeError("a"), 2: RuntimeError("b")},
    )
    result = BenchmarkEngine(clock=FakeClock()).run(
        _config(warmup_iterations=0, measurement_iterations=2), workload
    )
    assert result.status is RunStatus.FAILED
    assert result.latency.sample_count == 0
    assert result.latency.availability is MetricAvailability.UNAVAILABLE
    assert any(w.code == "latency_no_samples" for w in result.warnings)


def test_small_sample_warning_propagated():
    result = BenchmarkEngine(clock=FakeClock()).run(
        _config(warmup_iterations=0, measurement_iterations=3),
        FakeWorkload(_spec()),
    )
    assert any(w.code == LATENCY_SMALL_SAMPLE_SET for w in result.warnings)


def test_engine_does_not_mutate_nested_mappings():
    params = {"mode": "noop"}
    metadata = {"owner": "test"}
    spec = _spec(parameters=params)
    config = _config(metadata=metadata, warmup_iterations=0, measurement_iterations=2)
    BenchmarkEngine(clock=FakeClock()).run(config, FakeWorkload(spec))
    assert params == {"mode": "noop"}
    assert dict(config.metadata) == {"owner": "test"}
    assert dict(spec.parameters) == {"mode": "noop"}


def test_telemetry_enabled_on_cpu_is_unavailable_not_skipped():
    result = BenchmarkEngine(clock=FakeClock()).run(
        _config(telemetry_enabled=True, warmup_iterations=0, measurement_iterations=2),
        FakeWorkload(_spec()),
    )
    assert any(w.code == "telemetry_unavailable" for w in result.warnings)
    assert result.telemetry_interval_ms == 100  # default when omitted
    assert result.telemetry_provider == "unavailable"
    assert len(result.telemetry_samples) >= 1
    assert result.status is RunStatus.COMPLETED
    assert result.latency.sample_count == 2


def test_run_benchmark_convenience():
    result = run_benchmark(
        _config(warmup_iterations=0, measurement_iterations=2),
        FakeWorkload(_spec()),
        clock=FakeClock(),
    )
    assert result.status is RunStatus.COMPLETED


def test_percentiles_from_engine_match_oracle():
    # Force distinct durations via scripted timestamps.
    timestamps = [0]
    durations_ms = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    t = 1000
    for d in durations_ms:
        timestamps.append(t)
        timestamps.append(t + int(d * 1_000_000))
        t += 20_000_000
    timestamps.append(t + 1)
    result = BenchmarkEngine(clock=FakeClock(timestamps=timestamps)).run(
        _config(warmup_iterations=0, measurement_iterations=10),
        FakeWorkload(_spec()),
    )
    oracle = statistics.quantiles(durations_ms, n=100, method="inclusive")
    assert result.latency.p50_ms == pytest.approx(oracle[49])
    assert result.latency.p95_ms == pytest.approx(oracle[94])
    assert result.latency.p99_ms == pytest.approx(oracle[98])
    assert result.latency.stddev_ms == pytest.approx(statistics.pstdev(durations_ms))


def test_prepare_receives_config_fields():
    workload = FakeWorkload(_spec())
    BenchmarkEngine(clock=FakeClock()).run(
        _config(batch_size=4, device="cpu", seed=42, warmup_iterations=0, measurement_iterations=1),
        workload,
    )
    assert workload.last_prepare == (4, "cpu", 42)


def test_queue_wait_zero_for_sequential():
    result = BenchmarkEngine(clock=FakeClock()).run(
        _config(warmup_iterations=0, measurement_iterations=2),
        FakeWorkload(_spec()),
    )
    assert all(o.queue_wait_ms == 0.0 for o in result.outcomes)


def test_mixed_timing_rejected():
    with pytest.raises(ConfigurationError, match="host_wall"):
        BenchmarkEngine(clock=FakeClock()).run(
            _config(timing_method=TimingMethod.MIXED),
            FakeWorkload(_spec()),
        )


def test_unexpected_clock_exhaustion_during_measurement():
    # Window open consumes the only timestamp; measurement then fails open.
    workload = FakeWorkload(_spec())
    result = BenchmarkEngine(clock=FakeClock(timestamps=[1])).run(
        _config(warmup_iterations=0, measurement_iterations=1),
        workload,
    )
    assert result.status is RunStatus.FAILED
    assert any("measurement failed" in e for e in result.errors)
    assert any("measurement window close failed" in e for e in result.errors)
    assert workload.cleanup_calls == 1
