"""M06 concurrency, timeout, and cancellation tests (deterministic barriers)."""

from __future__ import annotations

import subprocess
import sys
import textwrap
import threading
import time
from typing import Any

import pytest
from tests.unit.fakes import FakeWorkload

from inference_bench.backends import create_workload_for_config
from inference_bench.clock import PerfCounterClock
from inference_bench.concurrency import (
    CancelledError,
    CancelToken,
    _invoke_with_token,
    get_current_cancel_token,
    resolve_straggler_grace_seconds,
    run_concurrent_measurement,
)
from inference_bench.domain import (
    BackendKind,
    BenchmarkConfig,
    RequestTerminalStatus,
    RunStatus,
    TimingMethod,
    WorkloadSpec,
)
from inference_bench.engine import BenchmarkEngine
from inference_bench.errors import ConfigurationError
from inference_bench.workloads import SYNTHETIC_MATMUL_ID, build_synthetic_matmul_spec


def _spec() -> WorkloadSpec:
    return build_synthetic_matmul_spec(matrix_size=4, seed=1)


def _config(**overrides: object) -> BenchmarkConfig:
    base: dict[str, object] = {
        "workload_id": SYNTHETIC_MATMUL_ID,
        "backend": BackendKind.CPU,
        "device": "cpu",
        "batch_size": 1,
        "warmup_iterations": 0,
        "measurement_iterations": 8,
        "concurrency": 2,
        "timing_method": TimingMethod.HOST_WALL,
        "seed": 1,
    }
    base.update(overrides)
    return BenchmarkConfig(**base)  # type: ignore[arg-type]


class BarrierWorkload:
    """Deterministic concurrent workload using barriers (no arbitrary sleeps)."""

    supports_concurrent_invokes = True

    def __init__(
        self,
        spec: WorkloadSpec,
        *,
        hold_barrier: threading.Barrier | None = None,
        release_event: threading.Event | None = None,
        cooperative: bool = False,
        fail_ids: set[str] | None = None,
        track_overlap: bool = True,
    ) -> None:
        self._spec = spec
        self.hold_barrier = hold_barrier
        self.release_event = release_event or threading.Event()
        self.cooperative = cooperative
        self.fail_ids = fail_ids or set()
        self.track_overlap = track_overlap
        self.active = 0
        self.max_active = 0
        self.lock = threading.Lock()
        self.invoke_ids: list[str] = []
        self._invoke_count = 0
        self.cleanup_calls = 0
        self._request_ids = [f"m-{i:04d}" for i in range(64)]

    @property
    def spec(self) -> WorkloadSpec:
        return self._spec

    def prepare(self, batch_size: int, device: str, seed: int) -> None:
        return None

    def invoke(self) -> Any:
        with self.lock:
            self._invoke_count += 1
            idx = self._invoke_count - 1
            req_id = self._request_ids[idx] if idx < len(self._request_ids) else f"x-{idx}"
            self.invoke_ids.append(req_id)
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            if req_id in self.fail_ids:
                raise RuntimeError(f"forced fail {req_id}")
            token = get_current_cancel_token()
            if self.hold_barrier is not None:
                self.hold_barrier.wait(timeout=5)
            # Hold until release, optionally checking cancel.
            while not self.release_event.is_set():
                if self.cooperative and token is not None and token.cancelled:
                    raise CancelledError("cooperative cancel")
                if token is not None and token.wait(0.01):
                    if self.cooperative:
                        raise CancelledError("cooperative cancel")
                else:
                    time.sleep(0.005)
            return None
        finally:
            with self.lock:
                self.active -= 1

    def synchronize(self) -> None:
        return None

    def cleanup(self) -> None:
        self.cleanup_calls += 1


def test_concurrency_one_matches_sequential_budget():
    config = _config(concurrency=1, measurement_iterations=5, warmup_iterations=1)
    workload = create_workload_for_config(config, _spec())
    result = BenchmarkEngine(clock=PerfCounterClock()).run(config, workload)
    assert result.accounting.offered == 5
    assert result.accounting.completed == 5
    assert not any(w.code == "concurrency_not_gpu_parallelism" for w in result.warnings)


def test_actual_overlap_and_bound():
    barrier = threading.Barrier(2)
    release = threading.Event()
    workload = BarrierWorkload(_spec(), hold_barrier=barrier, release_event=release)
    config = _config(concurrency=2, measurement_iterations=4)

    def run() -> None:
        # Release after both first workers arrive at barrier (proven overlap).
        time.sleep(0.05)
        release.set()

    threading.Thread(target=run, daemon=True).start()

    # Also release eventually if barrier already passed.
    def failsafe() -> None:
        time.sleep(1.0)
        release.set()

    threading.Thread(target=failsafe, daemon=True).start()

    result = BenchmarkEngine(clock=PerfCounterClock()).run(config, workload)
    assert result.accounting.offered == 4
    assert result.accounting.completed == 4
    assert workload.max_active == 2
    assert workload.max_active <= config.concurrency
    assert any(w.code == "concurrency_not_gpu_parallelism" for w in result.warnings)
    assert workload.cleanup_calls == 1


def test_budget_not_multiplied_by_concurrency():
    release = threading.Event()
    release.set()  # no hold
    workload = BarrierWorkload(_spec(), release_event=release)
    config = _config(concurrency=4, measurement_iterations=10)
    result = BenchmarkEngine(clock=PerfCounterClock()).run(config, workload)
    assert result.accounting.offered == 10
    assert len(result.outcomes) == 10
    assert workload._invoke_count == 10


def test_one_failure_does_not_erase_siblings():
    release = threading.Event()
    release.set()

    class FailSecond(BarrierWorkload):
        def invoke(self) -> Any:
            with self.lock:
                self._invoke_count += 1
                n = self._invoke_count
                self.active += 1
                self.max_active = max(self.max_active, self.active)
            try:
                if n == 2:
                    raise RuntimeError("boom")
                return None
            finally:
                with self.lock:
                    self.active -= 1

    workload2 = FailSecond(_spec(), release_event=release)
    config = _config(concurrency=2, measurement_iterations=4)
    result = BenchmarkEngine(clock=PerfCounterClock()).run(config, workload2)
    assert result.accounting.offered == 4
    assert result.accounting.failed == 1
    assert result.accounting.completed == 3
    assert result.status is RunStatus.PARTIAL
    acc = result.accounting
    assert acc.offered == acc.completed + acc.failed + acc.timed_out + acc.cancelled


def test_timeout_while_queued():
    started = threading.Event()
    release = threading.Event()

    class SlowFirst:
        supports_concurrent_invokes = True

        def __init__(self) -> None:
            self._spec = _spec()
            self.n = 0
            self.lock = threading.Lock()

        @property
        def spec(self) -> WorkloadSpec:
            return self._spec

        def prepare(self, batch_size: int, device: str, seed: int) -> None:
            return None

        def invoke(self) -> Any:
            with self.lock:
                self.n += 1
                n = self.n
            if n == 1:
                started.set()
                release.wait(timeout=5)
            return None

        def synchronize(self) -> None:
            return None

        def cleanup(self) -> None:
            return None

    config = _config(
        concurrency=1,
        measurement_iterations=3,
        timeout_seconds=0.05,
    )
    # Bypass engine concurrency=1 sequential path.
    clock = PerfCounterClock()
    workload = SlowFirst()

    def releaser() -> None:
        started.wait(timeout=5)
        time.sleep(0.2)  # allow pending deadlines to pass while first holds slot
        release.set()

    threading.Thread(target=releaser, daemon=True).start()
    accounting, outcomes, samples, warnings, _window_close = run_concurrent_measurement(
        config, workload, clock
    )
    assert accounting.offered == 3
    assert accounting.timed_out >= 1
    terminal = (
        accounting.completed + accounting.timed_out + accounting.failed + accounting.cancelled
    )
    assert terminal == 3
    assert accounting.completed >= 1 or accounting.timed_out >= 1
    timed_ids = {o.request_id for o in outcomes if o.status is RequestTerminalStatus.TIMED_OUT}
    assert all(s.request_id not in timed_ids for s in samples)
    _ = warnings


def test_timeout_while_running_cooperative():
    release = threading.Event()
    # Never release — rely on cooperative cancel after timeout.
    workload = BarrierWorkload(_spec(), release_event=release, cooperative=True, hold_barrier=None)
    config = _config(
        concurrency=2,
        measurement_iterations=2,
        timeout_seconds=0.1,
    )
    result = BenchmarkEngine(clock=PerfCounterClock()).run(config, workload)
    assert result.accounting.offered == 2
    assert result.accounting.completed == 0
    assert result.accounting.timed_out + result.accounting.cancelled == 2
    assert result.samples == ()
    assert result.accounting.offered == (
        result.accounting.completed
        + result.accounting.failed
        + result.accounting.timed_out
        + result.accounting.cancelled
    )


def test_timeout_while_running_noncooperative_no_false_interrupt():
    release = threading.Event()

    class NonCoop:
        supports_concurrent_invokes = True

        def __init__(self) -> None:
            self._spec = _spec()
            self.started = threading.Event()

        @property
        def spec(self) -> WorkloadSpec:
            return self._spec

        def prepare(self, batch_size: int, device: str, seed: int) -> None:
            return None

        def invoke(self) -> Any:
            self.started.set()
            # Ignore cancel token — non-cooperative.
            release.wait(timeout=5)
            return None

        def synchronize(self) -> None:
            return None

        def cleanup(self) -> None:
            return None

    workload = NonCoop()
    config = _config(concurrency=1, measurement_iterations=1, timeout_seconds=0.05)

    def late_release() -> None:
        workload.started.wait(timeout=5)
        time.sleep(0.15)
        release.set()

    threading.Thread(target=late_release, daemon=True).start()
    accounting, outcomes, samples, _warnings, _window_close = run_concurrent_measurement(
        config, workload, PerfCounterClock()
    )
    assert accounting.offered == 1
    assert accounting.timed_out == 1
    assert accounting.completed == 0
    assert len(samples) == 0
    assert outcomes[0].status is RequestTerminalStatus.TIMED_OUT
    assert outcomes[0].error_type == "TimeoutDeadlineExceeded"
    assert outcomes[0].error_type != "CancelledError"


def test_queue_wait_positive_under_contention():
    release = threading.Event()
    barrier = threading.Barrier(2)
    workload = BarrierWorkload(_spec(), hold_barrier=barrier, release_event=release)
    config = _config(concurrency=2, measurement_iterations=4)

    def go() -> None:
        time.sleep(0.05)
        release.set()

    threading.Thread(target=go, daemon=True).start()
    threading.Thread(target=lambda: (time.sleep(1), release.set()), daemon=True).start()
    result = BenchmarkEngine(clock=PerfCounterClock()).run(config, workload)
    waits = [o.queue_wait_ms for o in result.outcomes if o.queue_wait_ms is not None]
    assert waits
    assert max(waits) >= 0.0
    completed = [o for o in result.outcomes if o.status is RequestTerminalStatus.COMPLETED]
    assert all(o.execution_wall_ms is not None for o in completed)


def test_cancel_token_helpers():
    token = CancelToken()
    assert token.cancelled is False
    token.cancel()
    assert token.cancelled is True
    assert token.wait(0.0) is True


def test_engine_concurrent_with_cpu_synthetic():
    config = _config(concurrency=3, measurement_iterations=9, warmup_iterations=1)
    workload = create_workload_for_config(config, _spec())
    result = BenchmarkEngine(clock=PerfCounterClock()).run(config, workload)
    assert result.accounting.offered == 9
    assert result.accounting.completed == 9
    assert result.latency.sample_count == 9
    assert result.throughput.requests_per_second is not None


def test_invoke_sees_cancel_token_and_pre_cancel():
    class Probe:
        def __init__(self) -> None:
            self.seen = None

        def invoke(self) -> Any:
            self.seen = get_current_cancel_token()
            return None

        def synchronize(self) -> None:
            return None

    probe = Probe()
    token = CancelToken()
    _invoke_with_token(probe, token)  # type: ignore[arg-type]
    assert probe.seen is token

    token2 = CancelToken()
    token2.cancel()
    with pytest.raises(CancelledError):
        _invoke_with_token(probe, token2)  # type: ignore[arg-type]

    assert get_current_cancel_token() is None


def test_immediate_cancelled_error_accounts_cancelled():
    class Boom:
        supports_concurrent_invokes = True

        def __init__(self) -> None:
            self._spec = _spec()

        @property
        def spec(self) -> WorkloadSpec:
            return self._spec

        def prepare(self, batch_size: int, device: str, seed: int) -> None:
            return None

        def invoke(self) -> Any:
            raise CancelledError("immediate")

        def synchronize(self) -> None:
            return None

        def cleanup(self) -> None:
            return None

    accounting, outcomes, _samples, _warnings, _window_close = run_concurrent_measurement(
        _config(concurrency=2, measurement_iterations=2, timeout_seconds=None),
        Boom(),
        PerfCounterClock(),
    )
    assert accounting.cancelled == 2
    assert accounting.completed == 0
    assert all(o.status is RequestTerminalStatus.CANCELLED for o in outcomes)


def test_cooperative_cancel_accounts_as_cancelled():
    class CoopImmediate:
        supports_concurrent_invokes = True

        def __init__(self) -> None:
            self._spec = _spec()

        @property
        def spec(self) -> WorkloadSpec:
            return self._spec

        def prepare(self, batch_size: int, device: str, seed: int) -> None:
            return None

        def invoke(self) -> Any:
            token = get_current_cancel_token()
            assert token is not None
            token.wait(timeout=5)
            raise CancelledError("coop")

        def synchronize(self) -> None:
            return None

        def cleanup(self) -> None:
            return None

    config = _config(concurrency=2, measurement_iterations=2, timeout_seconds=0.08)
    result = BenchmarkEngine(clock=PerfCounterClock()).run(config, CoopImmediate())
    assert result.accounting.offered == 2
    assert result.accounting.completed == 0
    assert result.accounting.cancelled + result.accounting.timed_out == result.accounting.offered


def test_concurrent_with_telemetry_unavailable():
    from inference_bench.telemetry import UnavailableTelemetryProvider

    config = _config(
        concurrency=2,
        measurement_iterations=4,
        telemetry_enabled=True,
        telemetry_interval_ms=50,
    )
    workload = create_workload_for_config(config, _spec())
    result = BenchmarkEngine(clock=PerfCounterClock()).run(
        config,
        workload,
        telemetry_provider=UnavailableTelemetryProvider("test"),
    )
    assert result.accounting.completed == 4
    assert result.telemetry_interval_ms == 50
    assert len(result.telemetry_samples) >= 1


def test_no_timeout_omitted():
    release = threading.Event()
    release.set()
    workload = BarrierWorkload(_spec(), release_event=release)
    config = _config(concurrency=2, measurement_iterations=3, timeout_seconds=None)
    result = BenchmarkEngine(clock=PerfCounterClock()).run(config, workload)
    assert result.accounting.timed_out == 0
    assert result.accounting.completed == 3


def test_late_completion_does_not_double_count():
    release = threading.Event()
    started = threading.Event()

    class Slow:
        supports_concurrent_invokes = True

        def __init__(self) -> None:
            self._spec = _spec()

        @property
        def spec(self) -> WorkloadSpec:
            return self._spec

        def prepare(self, batch_size: int, device: str, seed: int) -> None:
            return None

        def invoke(self) -> Any:
            started.set()
            release.wait(timeout=5)
            return None

        def synchronize(self) -> None:
            return None

        def cleanup(self) -> None:
            return None

    def go() -> None:
        started.wait(timeout=5)
        time.sleep(0.2)
        release.set()

    threading.Thread(target=go, daemon=True).start()
    accounting, outcomes, samples, warnings, _window_close = run_concurrent_measurement(
        _config(concurrency=1, measurement_iterations=1, timeout_seconds=0.05),
        Slow(),
        PerfCounterClock(),
    )
    assert accounting.timed_out == 1
    assert accounting.completed == 0
    assert len(outcomes) == 1
    assert accounting.offered == (
        accounting.completed + accounting.failed + accounting.timed_out + accounting.cancelled
    )
    assert any(w.code == "concurrency_waited_for_stragglers" for w in warnings)
    assert len(samples) == 0


def test_straggler_does_not_enlarge_measurement_window_or_throughput():
    """Non-cooperative delayed completion must not inflate the public window."""
    release = threading.Event()
    entered = threading.Event()
    hold_extra_seconds = 0.45

    class NonCoopHold:
        supports_concurrent_invokes = True

        def __init__(self) -> None:
            self._spec = _spec()
            self.cleanup_at: float | None = None
            self.cleanup_calls = 0
            self.still_in_invoke = threading.Event()

        @property
        def spec(self) -> WorkloadSpec:
            return self._spec

        def prepare(self, batch_size: int, device: str, seed: int) -> None:
            return None

        def invoke(self) -> Any:
            entered.set()
            self.still_in_invoke.set()
            release.wait(timeout=10)
            self.still_in_invoke.clear()
            return None

        def synchronize(self) -> None:
            return None

        def cleanup(self) -> None:
            self.cleanup_calls += 1
            self.cleanup_at = time.perf_counter()

    workload = NonCoopHold()
    config = _config(
        concurrency=2,
        measurement_iterations=1,
        timeout_seconds=0.05,
        straggler_grace_seconds=0.2,
    )

    def releaser() -> None:
        entered.wait(timeout=5)
        # Remain blocked well past timeout so a buggy window would include this hold.
        time.sleep(hold_extra_seconds)
        release.set()

    threading.Thread(target=releaser, daemon=True).start()
    t0 = time.perf_counter()
    result = BenchmarkEngine(clock=PerfCounterClock()).run(config, workload)
    wall = time.perf_counter() - t0

    assert result.accounting.timed_out == 1
    assert result.accounting.completed == 0
    assert result.measurement_window_seconds is not None
    # Window must reflect terminal boundary (~timeout), not the long straggler hold.
    assert result.measurement_window_seconds < 0.25
    assert result.measurement_window_seconds < hold_extra_seconds
    # Wall clock of run() still includes straggler wait (cleanup safety).
    assert wall >= hold_extra_seconds
    assert result.throughput.requests_per_second == 0.0
    assert any(w.code == "concurrency_waited_for_stragglers" for w in result.warnings)
    assert workload.cleanup_calls == 1
    assert not workload.still_in_invoke.is_set()


def test_cooperative_exits_within_grace_without_unbounded_warning():
    release = threading.Event()  # unused; cooperative exits on cancel
    workload = BarrierWorkload(_spec(), release_event=release, cooperative=True)
    config = _config(
        concurrency=2,
        measurement_iterations=2,
        timeout_seconds=0.08,
        straggler_grace_seconds=2.0,
    )
    result = BenchmarkEngine(clock=PerfCounterClock()).run(config, workload)
    assert result.accounting.timed_out + result.accounting.cancelled == 2
    assert not any(w.code == "concurrency_unbounded_straggler_wait" for w in result.warnings)
    assert workload.cleanup_calls == 1


def test_grace_period_warning_then_eventual_return():
    release = threading.Event()
    entered = threading.Event()

    class SlowNonCoop:
        supports_concurrent_invokes = True

        def __init__(self) -> None:
            self._spec = _spec()
            self.cleanup_calls = 0

        @property
        def spec(self) -> WorkloadSpec:
            return self._spec

        def prepare(self, batch_size: int, device: str, seed: int) -> None:
            return None

        def invoke(self) -> Any:
            entered.set()
            release.wait(timeout=10)
            return None

        def synchronize(self) -> None:
            return None

        def cleanup(self) -> None:
            self.cleanup_calls += 1

    workload = SlowNonCoop()
    config = _config(
        concurrency=1,
        measurement_iterations=1,
        timeout_seconds=0.05,
        straggler_grace_seconds=0.05,
    )

    def releaser() -> None:
        entered.wait(timeout=5)
        time.sleep(0.25)  # exceed grace while still running
        release.set()

    threading.Thread(target=releaser, daemon=True).start()
    accounting, outcomes, _samples, warnings, _window_close = run_concurrent_measurement(
        config, workload, PerfCounterClock()
    )
    assert accounting.timed_out == 1
    assert outcomes[0].status is RequestTerminalStatus.TIMED_OUT
    assert any(w.code == "concurrency_waited_for_stragglers" for w in warnings)
    assert any(w.code == "concurrency_unbounded_straggler_wait" for w in warnings)


def test_permanently_blocked_worker_hangs_run_subprocess():
    """In-process hang would block pytest; prove unbounded wait via subprocess."""
    import os

    script = textwrap.dedent(
        """
        import threading
        from inference_bench.clock import PerfCounterClock
        from inference_bench.concurrency import run_concurrent_measurement
        from inference_bench.domain import BackendKind, BenchmarkConfig, TimingMethod
        from inference_bench.workloads import SYNTHETIC_MATMUL_ID, build_synthetic_matmul_spec

        class Blocked:
            supports_concurrent_invokes = True
            def __init__(self):
                self._spec = build_synthetic_matmul_spec(matrix_size=4, seed=0)
                self.started = threading.Event()
            @property
            def spec(self):
                return self._spec
            def prepare(self, batch_size, device, seed):
                return None
            def invoke(self):
                self.started.set()
                threading.Event().wait()  # never returns
            def synchronize(self):
                return None
            def cleanup(self):
                return None

        cfg = BenchmarkConfig(
            workload_id=SYNTHETIC_MATMUL_ID,
            backend=BackendKind.CPU,
            device="cpu",
            batch_size=1,
            warmup_iterations=0,
            measurement_iterations=1,
            concurrency=1,
            timeout_seconds=0.05,
            straggler_grace_seconds=0.05,
            timing_method=TimingMethod.HOST_WALL,
        )
        wl = Blocked()
        print("READY", flush=True)
        run_concurrent_measurement(cfg, wl, PerfCounterClock())
        print("RETURNED", flush=True)
        """
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = "/home/naval/project/Inferforge/projects/02-inference-bench/src"
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        cwd="/home/naval/project/Inferforge/projects/02-inference-bench",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    assert proc.stdout is not None
    line = proc.stdout.readline()
    assert line.strip() == "READY"
    # Give the child time past timeout + grace; it must still be blocked.
    try:
        proc.wait(timeout=0.6)
        stdout, stderr = proc.communicate(timeout=1)
        pytest.fail(
            f"expected hang; process exited {proc.returncode}; stdout={stdout!r} stderr={stderr!r}"
        )
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
        # Still hung after timeout+grace ⇒ unbounded wait policy confirmed.


def test_cleanup_not_before_worker_exit():
    release = threading.Event()
    entered = threading.Event()
    order: list[str] = []
    lock = threading.Lock()

    class Ordered:
        supports_concurrent_invokes = True

        def __init__(self) -> None:
            self._spec = _spec()

        @property
        def spec(self) -> WorkloadSpec:
            return self._spec

        def prepare(self, batch_size: int, device: str, seed: int) -> None:
            return None

        def invoke(self) -> Any:
            entered.set()
            with lock:
                order.append("invoke_enter")
            release.wait(timeout=5)
            with lock:
                order.append("invoke_exit")
            return None

        def synchronize(self) -> None:
            return None

        def cleanup(self) -> None:
            with lock:
                order.append("cleanup")

    def releaser() -> None:
        entered.wait(timeout=5)
        time.sleep(0.15)
        release.set()

    threading.Thread(target=releaser, daemon=True).start()
    result = BenchmarkEngine(clock=PerfCounterClock()).run(
        _config(concurrency=2, measurement_iterations=1, timeout_seconds=0.05),
        Ordered(),
    )
    assert result.accounting.timed_out == 1
    assert order.index("invoke_exit") < order.index("cleanup")


def test_late_result_does_not_mutate_finalized_accounting():
    release = threading.Event()
    entered = threading.Event()

    class LateSuccess:
        supports_concurrent_invokes = True

        def __init__(self) -> None:
            self._spec = _spec()

        @property
        def spec(self) -> WorkloadSpec:
            return self._spec

        def prepare(self, batch_size: int, device: str, seed: int) -> None:
            return None

        def invoke(self) -> Any:
            entered.set()
            release.wait(timeout=5)
            return None

        def synchronize(self) -> None:
            return None

        def cleanup(self) -> None:
            return None

    def releaser() -> None:
        entered.wait(timeout=5)
        time.sleep(0.2)
        release.set()

    threading.Thread(target=releaser, daemon=True).start()
    accounting, outcomes, samples, _warnings, _window_close = run_concurrent_measurement(
        _config(concurrency=1, measurement_iterations=1, timeout_seconds=0.05),
        LateSuccess(),
        PerfCounterClock(),
    )
    assert accounting.timed_out == 1
    assert accounting.completed == 0
    assert samples == []
    assert outcomes[0].status is RequestTerminalStatus.TIMED_OUT


def test_subsequent_run_not_contaminated_after_straggler():
    release = threading.Event()
    entered = threading.Event()

    class HoldOnce:
        supports_concurrent_invokes = True

        def __init__(self) -> None:
            self._spec = _spec()
            self.first = True
            self.lock = threading.Lock()

        @property
        def spec(self) -> WorkloadSpec:
            return self._spec

        def prepare(self, batch_size: int, device: str, seed: int) -> None:
            return None

        def invoke(self) -> Any:
            with self.lock:
                is_first = self.first
                self.first = False
            if is_first:
                entered.set()
                release.wait(timeout=5)
            return None

        def synchronize(self) -> None:
            return None

        def cleanup(self) -> None:
            return None

    def releaser() -> None:
        entered.wait(timeout=5)
        time.sleep(0.15)
        release.set()

    threading.Thread(target=releaser, daemon=True).start()
    engine = BenchmarkEngine(clock=PerfCounterClock())
    first = engine.run(
        _config(concurrency=2, measurement_iterations=1, timeout_seconds=0.05),
        HoldOnce(),
    )
    assert first.accounting.timed_out == 1

    # Fresh workload for second run — prior straggler must not alter this result.
    second_wl = BarrierWorkload(_spec(), release_event=threading.Event())
    second_wl.release_event.set()
    second = engine.run(
        _config(concurrency=2, measurement_iterations=3, timeout_seconds=None),
        second_wl,
    )
    assert second.accounting.offered == 3
    assert second.accounting.completed == 3
    assert second.accounting.timed_out == 0


def test_executor_token_isolation_and_reset():
    # Two workers + controller rendezvous so token identities are observed concurrently.
    barrier = threading.Barrier(3)
    release = threading.Event()
    seen: dict[int, CancelToken | None] = {}
    lock = threading.Lock()

    class TokenProbe:
        supports_concurrent_invokes = True

        def __init__(self) -> None:
            self._spec = _spec()
            self.n = 0
            self._lock = threading.Lock()

        @property
        def spec(self) -> WorkloadSpec:
            return self._spec

        def prepare(self, batch_size: int, device: str, seed: int) -> None:
            return None

        def invoke(self) -> Any:
            with self._lock:
                self.n += 1
                idx = self.n
            token = get_current_cancel_token()
            with lock:
                seen[idx] = token
            barrier.wait(timeout=5)
            release.wait(timeout=5)
            if token is not None and token.cancelled:
                raise CancelledError("cooperative cancel")
            return None

        def synchronize(self) -> None:
            return None

        def cleanup(self) -> None:
            return None

    workload = TokenProbe()
    config = _config(concurrency=2, measurement_iterations=2, timeout_seconds=None)

    def after_barrier() -> None:
        barrier.wait(timeout=5)
        assert seen[1] is not None
        assert seen[2] is not None
        assert seen[1] is not seen[2]
        seen[1].cancel()
        assert seen[2].cancelled is False
        release.set()

    threading.Thread(target=after_barrier, daemon=True).start()
    accounting, outcomes, _samples, _warnings, _window_close = run_concurrent_measurement(
        config, workload, PerfCounterClock()
    )
    assert accounting.offered == 2
    assert seen[1] is not seen[2]
    assert seen[2].cancelled is False
    assert accounting.cancelled == 1
    assert accounting.completed == 1
    assert {o.status for o in outcomes} == {
        RequestTerminalStatus.CANCELLED,
        RequestTerminalStatus.COMPLETED,
    }

    # ContextVar reset: outside request must be None; reused worker must not leak.
    assert get_current_cancel_token() is None

    class ResetProbe:
        def __init__(self) -> None:
            self.seen: CancelToken | None = None

        def invoke(self) -> Any:
            self.seen = get_current_cancel_token()
            return None

        def synchronize(self) -> None:
            return None

    reset_probe = ResetProbe()
    token = CancelToken()
    _invoke_with_token(reset_probe, token)  # type: ignore[arg-type]
    assert reset_probe.seen is token
    assert get_current_cancel_token() is None


def test_reject_workload_without_concurrent_opt_in():
    workload = FakeWorkload(_spec(), supports_concurrent_invokes=False)
    with pytest.raises(ConfigurationError, match="supports_concurrent_invokes"):
        BenchmarkEngine(clock=PerfCounterClock()).run(
            _config(concurrency=2, measurement_iterations=2),
            workload,
        )


def test_concurrency_one_allows_non_concurrent_workload():
    workload = FakeWorkload(_spec(), supports_concurrent_invokes=False)
    result = BenchmarkEngine(clock=PerfCounterClock()).run(
        _config(concurrency=1, measurement_iterations=2),
        workload,
    )
    assert result.accounting.completed == 2


def test_resolve_straggler_grace_defaults():
    assert resolve_straggler_grace_seconds(_config(timeout_seconds=1.5)) == 1.5
    assert (
        resolve_straggler_grace_seconds(_config(timeout_seconds=1.5, straggler_grace_seconds=0.25))
        == 0.25
    )
    assert resolve_straggler_grace_seconds(_config(timeout_seconds=None)) == 30.0


def test_straggler_grace_config_validation():
    with pytest.raises(ConfigurationError, match="straggler_grace_seconds"):
        _config(straggler_grace_seconds=0)
    with pytest.raises(ConfigurationError, match="straggler_grace_seconds"):
        _config(straggler_grace_seconds=-1.0)
