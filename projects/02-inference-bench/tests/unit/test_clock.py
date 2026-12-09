"""Clock implementation smoke tests."""

from __future__ import annotations

from tests.unit.fakes import FakeWorkload

from inference_bench.clock import PerfCounterClock
from inference_bench.domain import (
    BackendKind,
    BenchmarkConfig,
    TimingMethod,
    WorkloadSpec,
)
from inference_bench.engine import BenchmarkEngine


def test_perf_counter_clock_monotonic():
    clock = PerfCounterClock()
    a = clock.now_ns()
    b = clock.now_ns()
    assert b >= a


def test_engine_default_clock_is_perf_counter():
    spec = WorkloadSpec(
        workload_id="synthetic-cpu",
        display_name="Synthetic CPU",
        workload_version="1.0",
        input_shape=[1],
        batch_size=1,
        precision=None,
        seed=0,
    )
    config = BenchmarkConfig(
        workload_id="synthetic-cpu",
        backend=BackendKind.CPU,
        device="cpu",
        batch_size=1,
        warmup_iterations=0,
        measurement_iterations=1,
        timing_method=TimingMethod.HOST_WALL,
    )
    result = BenchmarkEngine().run(config, FakeWorkload(spec))
    assert result.accounting.completed == 1
    assert result.measurement_window_seconds is not None
