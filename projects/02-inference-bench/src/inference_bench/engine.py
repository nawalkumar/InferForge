"""Host-wall benchmark engine (M03 sequential / M06 concurrent) with telemetry (M05).

Lifecycle (methodology §1, subset):
preflight → prepare → warmup → window open → measurement → window close →
cleanup (finally) → aggregation → validation warnings.

Telemetry (DEC-M05): when enabled, samples only during the measurement window
via a synchronous interval-gated collector. Failures become warnings and never
erase completed latency samples.

Concurrency (DEC-M06): ``concurrency=1`` uses the sequential path; ``concurrency>1``
uses :func:`inference_bench.concurrency.run_concurrent_measurement`. Concurrent
measurement returns ``window_close_ns`` at the terminal-accounting boundary;
post-window straggler waiting does not enlarge ``measurement_window_seconds``.
Cleanup still waits for outstanding workers (unbounded if they never return).
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime

from inference_bench.clock import PerfCounterClock
from inference_bench.concurrency import (
    run_concurrent_measurement,
    workload_supports_concurrent_invokes,
)
from inference_bench.domain import (
    BenchmarkConfig,
    BenchmarkResult,
    BenchmarkWarning,
    LatencySample,
    MetricAvailability,
    RequestAccounting,
    RequestOutcome,
    RequestTerminalStatus,
    RunStatus,
    TelemetrySample,
    TimingMethod,
    WorkloadSpec,
)
from inference_bench.errors import ConfigurationError
from inference_bench.protocols import Clock, TelemetryProvider, Workload
from inference_bench.statistics import (
    is_valid_duration_ms,
    ns_to_ms,
    summarize_latency,
    summarize_throughput,
)
from inference_bench.telemetry import (
    TelemetryCollector,
    effective_telemetry_interval_ms,
    resolve_telemetry_provider,
)


def _empty_accounting() -> RequestAccounting:
    return RequestAccounting(
        offered=0,
        started=0,
        completed=0,
        failed=0,
        timed_out=0,
        cancelled=0,
        rejected=0,
    )


def _run_status(accounting: RequestAccounting) -> RunStatus:
    if accounting.offered == 0 or accounting.completed == 0:
        return RunStatus.FAILED
    if accounting.completed == accounting.offered:
        return RunStatus.COMPLETED
    return RunStatus.PARTIAL


def _validate_engine_config(config: BenchmarkConfig) -> None:
    """Reject configurations the engine cannot execute honestly."""
    if config.concurrency < 1:
        raise ConfigurationError(f"concurrency must be >= 1, got {config.concurrency}")
    if config.timing_method is not TimingMethod.HOST_WALL:
        raise ConfigurationError(
            "Engine supports timing_method=host_wall only; "
            f"got {config.timing_method.value!r}. Device-event timing requires a later milestone."
        )


def _validate_workload_alignment(config: BenchmarkConfig, spec: WorkloadSpec) -> None:
    if spec.workload_id != config.workload_id:
        raise ConfigurationError(
            "workload.spec.workload_id does not match config.workload_id: "
            f"{spec.workload_id!r} != {config.workload_id!r}"
        )


def _validate_concurrency_contract(config: BenchmarkConfig, workload: Workload) -> None:
    """Require an explicit concurrent-invoke opt-in when concurrency > 1."""
    if config.concurrency <= 1:
        return
    if not workload_supports_concurrent_invokes(workload):
        raise ConfigurationError(
            "concurrency>1 requires workload.supports_concurrent_invokes=True. "
            "This workload does not declare concurrent invoke/synchronize safety "
            "(DEC-M06-11). Use concurrency=1 or provide a concurrent-safe workload."
        )


class BenchmarkEngine:
    """Deterministic sequential benchmark runner over a :class:`Workload`."""

    def __init__(self, clock: Clock | None = None) -> None:
        self._clock: Clock = clock if clock is not None else PerfCounterClock()

    def run(
        self,
        config: BenchmarkConfig,
        workload: Workload,
        *,
        telemetry_provider: TelemetryProvider | None = None,
        utc_now: Callable[[], datetime] | None = None,
    ) -> BenchmarkResult:
        """Execute one benchmark run and return a structured result.

        Raises:
            ConfigurationError: when the configuration is outside M03 support
                or fails domain validation already enforced by ``BenchmarkConfig``.
        """
        _validate_engine_config(config)
        _validate_workload_alignment(config, workload.spec)
        _validate_concurrency_contract(config, workload)

        warnings: list[BenchmarkWarning] = []
        errors: list[str] = []
        outcomes: list[RequestOutcome] = []
        samples: list[LatencySample] = []

        prepared = False
        measurement_window_seconds: float | None = None
        accounting = _empty_accounting()
        collector: TelemetryCollector | None = None
        telemetry_interval_ms: int | None = None
        telemetry_provider_name: str | None = None
        telemetry_samples: tuple[TelemetrySample, ...] = ()
        window_close_override_ns: int | None = None

        if config.telemetry_enabled:
            telemetry_interval_ms = effective_telemetry_interval_ms(config.telemetry_interval_ms)
            provider = telemetry_provider or resolve_telemetry_provider(config.device)
            telemetry_provider_name = provider.name
            available, reason = provider.is_available()
            if not available:
                warnings.append(
                    BenchmarkWarning(
                        code="telemetry_unavailable",
                        message=(f"Telemetry provider unavailable: {reason or 'unknown reason'}"),
                    )
                )
                # Keep an inactive collector only if we still want disclosed interval;
                # unavailable providers still get a collector that records unavailable samples
                # at window boundaries so results carry an explicit sample.
                collector = TelemetryCollector(
                    provider,
                    device=config.device,
                    interval_ms=telemetry_interval_ms,
                    clock=self._clock,
                    utc_now=utc_now,
                )
            else:
                collector = TelemetryCollector(
                    provider,
                    device=config.device,
                    interval_ms=telemetry_interval_ms,
                    clock=self._clock,
                    utc_now=utc_now,
                )

        try:
            try:
                workload.prepare(
                    batch_size=config.batch_size,
                    device=config.device,
                    seed=config.seed,
                )
                prepared = True
            except Exception as exc:
                errors.append(f"prepare failed: {type(exc).__name__}: {exc}")
            else:
                try:
                    self._run_warmup(config, workload)
                except Exception as exc:
                    errors.append(f"warmup failed: {type(exc).__name__}: {exc}")
                else:
                    try:
                        # Optional synchronize before measurement window open (§1 / §9).
                        workload.synchronize()
                    except Exception as exc:
                        errors.append(
                            f"pre-measurement synchronize failed: {type(exc).__name__}: {exc}"
                        )
                    else:
                        window_open_ns = self._clock.now_ns()
                        if collector is not None:
                            try:
                                collector.start()
                            except Exception as exc:
                                warnings.append(
                                    BenchmarkWarning(
                                        code="telemetry_start_failed",
                                        message=(
                                            f"telemetry start failed: {type(exc).__name__}: {exc}"
                                        ),
                                    )
                                )
                        try:
                            (
                                accounting,
                                outcomes,
                                samples,
                                extra_warnings,
                                window_close_override_ns,
                            ) = self._run_measurement(config, workload, collector=collector)
                            warnings.extend(extra_warnings)
                        except Exception as exc:
                            errors.append(f"measurement failed: {type(exc).__name__}: {exc}")
                            accounting = _empty_accounting()
                            outcomes = []
                            samples = []
                            window_close_override_ns = None
                        if collector is not None:
                            try:
                                collector.stop()
                            except Exception as exc:
                                warnings.append(
                                    BenchmarkWarning(
                                        code="telemetry_stop_failed",
                                        message=(
                                            f"telemetry stop failed: {type(exc).__name__}: {exc}"
                                        ),
                                    )
                                )
                        try:
                            window_close_ns = (
                                window_close_override_ns
                                if window_close_override_ns is not None
                                else self._clock.now_ns()
                            )
                            measurement_window_seconds = (
                                ns_to_ms(window_close_ns - window_open_ns) / 1000.0
                            )
                        except Exception as exc:
                            errors.append(
                                f"measurement window close failed: {type(exc).__name__}: {exc}"
                            )
                            measurement_window_seconds = None

        finally:
            if collector is not None:
                collector.close()
                warnings.extend(collector.warnings)
                telemetry_samples = collector.samples
            if prepared:
                try:
                    workload.cleanup()
                except Exception as exc:
                    errors.append(f"cleanup failed: {type(exc).__name__}: {exc}")

        return self._finalize(
            config=config,
            workload_spec=workload.spec,
            accounting=accounting,
            outcomes=outcomes,
            samples=samples,
            warnings=warnings,
            errors=errors,
            measurement_window_seconds=measurement_window_seconds,
            telemetry_samples=telemetry_samples,
            telemetry_interval_ms=telemetry_interval_ms,
            telemetry_provider=telemetry_provider_name,
        )

    def _run_warmup(self, config: BenchmarkConfig, workload: Workload) -> None:
        for _ in range(config.warmup_iterations):
            workload.invoke()
            workload.synchronize()

    def _run_measurement(
        self,
        config: BenchmarkConfig,
        workload: Workload,
        *,
        collector: TelemetryCollector | None = None,
    ) -> tuple[
        RequestAccounting,
        list[RequestOutcome],
        list[LatencySample],
        list[BenchmarkWarning],
        int | None,
    ]:
        if config.concurrency > 1:
            return run_concurrent_measurement(config, workload, self._clock, collector=collector)
        accounting, outcomes, samples, warnings = self._run_sequential_measurement(
            config, workload, collector=collector
        )
        return accounting, outcomes, samples, warnings, None

    def _run_sequential_measurement(
        self,
        config: BenchmarkConfig,
        workload: Workload,
        *,
        collector: TelemetryCollector | None = None,
    ) -> tuple[
        RequestAccounting,
        list[RequestOutcome],
        list[LatencySample],
        list[BenchmarkWarning],
    ]:
        outcomes: list[RequestOutcome] = []
        samples: list[LatencySample] = []
        completed = failed = timed_out = cancelled = 0
        started = 0
        offered = config.measurement_iterations

        for index in range(offered):
            request_id = f"m-{index:04d}"
            submitted_at_ns = self._clock.now_ns()
            # Sequential: no host queue; start immediately after offer.
            started_at_ns = submitted_at_ns
            started += 1
            queue_wait_ms = 0.0

            try:
                workload.invoke()
                workload.synchronize()
            except Exception as exc:
                completed_at_ns = self._clock.now_ns()
                execution_wall_ms = ns_to_ms(completed_at_ns - started_at_ns)
                if not is_valid_duration_ms(execution_wall_ms):
                    execution_wall_ms = None
                outcomes.append(
                    RequestOutcome(
                        request_id=request_id,
                        status=RequestTerminalStatus.FAILED,
                        submitted_at_ns=submitted_at_ns,
                        started_at_ns=started_at_ns,
                        completed_at_ns=completed_at_ns,
                        queue_wait_ms=queue_wait_ms,
                        execution_wall_ms=execution_wall_ms,
                        error_type=type(exc).__name__,
                    )
                )
                failed += 1
                if collector is not None:
                    collector.tick()
                continue

            completed_at_ns = self._clock.now_ns()
            execution_wall_ms = ns_to_ms(completed_at_ns - started_at_ns)

            if config.timeout_seconds is not None:
                elapsed_s = (completed_at_ns - submitted_at_ns) / 1_000_000_000.0
                if elapsed_s > config.timeout_seconds:
                    # DEC-M03-04: classify as timed_out; do not claim cancellation.
                    outcomes.append(
                        RequestOutcome(
                            request_id=request_id,
                            status=RequestTerminalStatus.TIMED_OUT,
                            submitted_at_ns=submitted_at_ns,
                            started_at_ns=started_at_ns,
                            completed_at_ns=completed_at_ns,
                            queue_wait_ms=queue_wait_ms,
                            execution_wall_ms=(
                                execution_wall_ms
                                if is_valid_duration_ms(execution_wall_ms)
                                else None
                            ),
                            error_type="TimeoutDeadlineExceeded",
                        )
                    )
                    timed_out += 1
                    if collector is not None:
                        collector.tick()
                    continue

            if not is_valid_duration_ms(execution_wall_ms):
                outcomes.append(
                    RequestOutcome(
                        request_id=request_id,
                        status=RequestTerminalStatus.FAILED,
                        submitted_at_ns=submitted_at_ns,
                        started_at_ns=started_at_ns,
                        completed_at_ns=completed_at_ns,
                        queue_wait_ms=queue_wait_ms,
                        execution_wall_ms=None,
                        error_type="InvalidDuration",
                    )
                )
                failed += 1
                if collector is not None:
                    collector.tick()
                continue

            outcomes.append(
                RequestOutcome(
                    request_id=request_id,
                    status=RequestTerminalStatus.COMPLETED,
                    submitted_at_ns=submitted_at_ns,
                    started_at_ns=started_at_ns,
                    completed_at_ns=completed_at_ns,
                    queue_wait_ms=queue_wait_ms,
                    execution_wall_ms=execution_wall_ms,
                    error_type=None,
                )
            )
            samples.append(
                LatencySample(
                    duration_ms=execution_wall_ms,
                    timing_method=TimingMethod.HOST_WALL,
                    request_id=request_id,
                )
            )
            completed += 1
            if collector is not None:
                collector.tick()

        accounting = RequestAccounting(
            offered=offered,
            started=started,
            completed=completed,
            failed=failed,
            timed_out=timed_out,
            cancelled=cancelled,
            rejected=0,
        )
        return accounting, outcomes, samples, []

    def _finalize(
        self,
        *,
        config: BenchmarkConfig,
        workload_spec: WorkloadSpec,
        accounting: RequestAccounting,
        outcomes: list[RequestOutcome],
        samples: list[LatencySample],
        warnings: list[BenchmarkWarning],
        errors: list[str],
        measurement_window_seconds: float | None,
        telemetry_samples: tuple[TelemetrySample, ...] = (),
        telemetry_interval_ms: int | None = None,
        telemetry_provider: str | None = None,
    ) -> BenchmarkResult:
        durations = [sample.duration_ms for sample in samples]
        latency, latency_warnings = summarize_latency(durations)
        warnings.extend(latency_warnings)

        throughput = summarize_throughput(
            completed_requests=accounting.completed,
            batch_size=config.batch_size,
            measurement_window_seconds=measurement_window_seconds,
        )
        if throughput.availability is not MetricAvailability.AVAILABLE:
            reason = throughput.unavailable_reason or "invalid_measurement_window"
            warnings.append(
                BenchmarkWarning(
                    code="invalid_measurement_window",
                    message=f"Throughput unavailable: {reason}.",
                )
            )
            if reason == "invalid_measurement_window" and measurement_window_seconds is not None:
                errors.append(f"invalid measurement window: {measurement_window_seconds!r} seconds")

        status = _run_status(accounting)
        if errors and status is RunStatus.COMPLETED:
            # Cleanup-only failures after a fully successful measurement stay completed
            # but retain error diagnostics (DEC-M03 / methodology: do not swallow).
            pass
        if accounting.offered == 0 and errors:
            status = RunStatus.FAILED

        return BenchmarkResult(
            status=status,
            config=config,
            workload=workload_spec,
            timing_method=TimingMethod.HOST_WALL,
            latency=latency,
            throughput=throughput,
            accounting=accounting,
            outcomes=tuple(outcomes),
            samples=tuple(samples),
            warnings=tuple(warnings),
            errors=tuple(errors),
            measurement_window_seconds=measurement_window_seconds,
            telemetry_samples=telemetry_samples,
            telemetry_interval_ms=telemetry_interval_ms,
            telemetry_provider=telemetry_provider,
        )


def run_benchmark(
    config: BenchmarkConfig,
    workload: Workload,
    *,
    clock: Clock | None = None,
    telemetry_provider: TelemetryProvider | None = None,
    utc_now: Callable[[], datetime] | None = None,
) -> BenchmarkResult:
    """Convenience wrapper around :class:`BenchmarkEngine`."""
    return BenchmarkEngine(clock=clock).run(
        config,
        workload,
        telemetry_provider=telemetry_provider,
        utc_now=utc_now,
    )
