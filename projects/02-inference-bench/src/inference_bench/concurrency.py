"""Bounded concurrent measurement scheduling (M06).

Uses ``ThreadPoolExecutor`` (DEC-M06-01). Python threads are not force-killed;
cancellation is cooperative via :class:`CancelToken` (DEC-M06-05/06).

Measurement-window close is independent of post-window straggler waiting
(DEC-M06-08). Cleanup still waits for outstanding workers; that wait is
unbounded if a worker never returns (DEC-M06-12).
"""

from __future__ import annotations

import contextvars
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from inference_bench.domain import (
    BenchmarkConfig,
    BenchmarkWarning,
    LatencySample,
    RequestAccounting,
    RequestOutcome,
    RequestTerminalStatus,
    TimingMethod,
)
from inference_bench.protocols import Clock, Workload
from inference_bench.statistics import is_valid_duration_ms, ns_to_ms
from inference_bench.telemetry import TelemetryCollector

DEFAULT_STRAGGLER_GRACE_SECONDS = 30.0

_CONCURRENCY_WARNING = BenchmarkWarning(
    code="concurrency_not_gpu_parallelism",
    message=(
        "Host-side concurrency does not prove overlapping GPU kernels "
        "(methodology §4.5 / DEC-M06-09)."
    ),
)


class CancelToken:
    """Cooperative cancellation signal for a single in-flight request."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def wait(self, timeout: float | None = None) -> bool:
        """Block until cancelled or timeout; returns True if cancelled."""
        return self._event.wait(timeout)


_cancel_token_var: contextvars.ContextVar[CancelToken | None] = contextvars.ContextVar(
    "inference_bench_cancel_token", default=None
)


def get_current_cancel_token() -> CancelToken | None:
    """Return the cancel token bound to the current worker context, if any."""
    return _cancel_token_var.get()


class InternalRequestState(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    TIMED_OUT = "timed_out"
    CANCELLED = "cancelled"


@dataclass
class _Request:
    request_id: str
    submitted_at_ns: int
    state: InternalRequestState = InternalRequestState.PENDING
    started_at_ns: int | None = None
    completed_at_ns: int | None = None
    queue_wait_ms: float | None = None
    execution_wall_ms: float | None = None
    error_type: str | None = None
    terminal: RequestTerminalStatus | None = None
    cancel_token: CancelToken = field(default_factory=CancelToken)
    future: Future[Any] | None = None
    outcome_recorded: bool = False


class CancelledError(Exception):
    """Raised by cooperative workloads that observe a cancel token."""


def _deadline_ns(submitted_at_ns: int, timeout_seconds: float | None) -> int | None:
    if timeout_seconds is None:
        return None
    return submitted_at_ns + int(timeout_seconds * 1_000_000_000)


def resolve_straggler_grace_seconds(config: BenchmarkConfig) -> float:
    """Grace before emitting the unbounded-straggler warning (not a hard cutoff)."""
    if config.straggler_grace_seconds is not None:
        return float(config.straggler_grace_seconds)
    if config.timeout_seconds is not None:
        return float(config.timeout_seconds)
    return DEFAULT_STRAGGLER_GRACE_SECONDS


def workload_supports_concurrent_invokes(workload: Workload) -> bool:
    """Return whether *workload* opts into concurrent invoke/synchronize."""
    return bool(getattr(workload, "supports_concurrent_invokes", False))


def _invoke_with_token(workload: Workload, token: CancelToken) -> Any:
    reset = _cancel_token_var.set(token)
    try:
        if token.cancelled:
            raise CancelledError("cancelled before invoke")
        result = workload.invoke()
        if token.cancelled:
            raise CancelledError("cancelled during invoke")
        workload.synchronize()
        if token.cancelled:
            raise CancelledError("cancelled during synchronize")
        return result
    finally:
        _cancel_token_var.reset(reset)


def _await_outstanding_futures(
    futures: list[Future[Any]],
    *,
    grace_seconds: float,
    warnings: list[BenchmarkWarning],
) -> None:
    """Wait for outstanding workers before cleanup.

    After ``grace_seconds``, emit ``concurrency_unbounded_straggler_wait`` and
    continue waiting. Python cannot force-stop a running thread; abandoning
    workers would make ``workload.cleanup()`` unsafe. Therefore this wait is
    unbounded when a worker never returns (DEC-M06-12).
    """
    live = [future for future in futures if not future.done()]
    if not live:
        return

    warnings.append(
        BenchmarkWarning(
            code="concurrency_waited_for_stragglers",
            message=(
                "Scheduler waited for timed-out or unfinished worker threads after "
                "measurement-window close; late results did not alter accounting. "
                "Cleanup is deferred until those workers finish."
            ),
        )
    )

    grace_deadline = time.monotonic() + max(0.0, grace_seconds)
    grace_warned = False

    while live:
        if not grace_warned:
            remaining = grace_deadline - time.monotonic()
            if remaining <= 0:
                warnings.append(
                    BenchmarkWarning(
                        code="concurrency_unbounded_straggler_wait",
                        message=(
                            f"Straggler grace ({grace_seconds:g}s) elapsed with workers "
                            "still running. BenchmarkEngine.run() remains blocked until "
                            "those threads finish; threads are not force-killed and "
                            "cleanup cannot run safely beforehand (DEC-M06-12)."
                        ),
                    )
                )
                grace_warned = True
                timeout: float | None = None
            else:
                timeout = remaining
        else:
            timeout = None

        done, not_done = wait(
            tuple(live),
            timeout=timeout,
            return_when=FIRST_COMPLETED,
        )
        if not done and not grace_warned:
            # Grace expired with no completions.
            warnings.append(
                BenchmarkWarning(
                    code="concurrency_unbounded_straggler_wait",
                    message=(
                        f"Straggler grace ({grace_seconds:g}s) elapsed with workers "
                        "still running. BenchmarkEngine.run() remains blocked until "
                        "those threads finish; threads are not force-killed and "
                        "cleanup cannot run safely beforehand (DEC-M06-12)."
                    ),
                )
            )
            grace_warned = True
            live = list(not_done)
            continue

        for future in done:
            try:
                future.result()
            except Exception:
                pass
        live = list(not_done)


def run_concurrent_measurement(
    config: BenchmarkConfig,
    workload: Workload,
    clock: Clock,
    *,
    collector: TelemetryCollector | None = None,
) -> tuple[
    RequestAccounting,
    list[RequestOutcome],
    list[LatencySample],
    list[BenchmarkWarning],
    int,
]:
    """Execute the measurement phase with bounded host concurrency.

    Returns accounting, outcomes, latency samples, scheduler warnings, and the
    monotonic ``window_close_ns`` stamped when every offered request has a
    terminal accounting decision (before post-window straggler waiting).
    """
    warnings: list[BenchmarkWarning] = [_CONCURRENCY_WARNING]
    offered = config.measurement_iterations
    concurrency = config.concurrency
    timeout_seconds = config.timeout_seconds
    grace_seconds = resolve_straggler_grace_seconds(config)

    window_open_ns = clock.now_ns()
    pending: list[_Request] = []
    for index in range(offered):
        pending.append(
            _Request(
                request_id=f"m-{index:04d}",
                submitted_at_ns=window_open_ns,
            )
        )

    in_flight: dict[Future[Any], _Request] = {}
    terminal_order: list[_Request] = []
    started_count = 0

    def _record_terminal(req: _Request, status: RequestTerminalStatus) -> None:
        if req.outcome_recorded:
            return
        req.outcome_recorded = True
        req.terminal = status
        if status is RequestTerminalStatus.COMPLETED:
            req.state = InternalRequestState.COMPLETED
        elif status is RequestTerminalStatus.FAILED:
            req.state = InternalRequestState.FAILED
        elif status is RequestTerminalStatus.TIMED_OUT:
            req.state = InternalRequestState.TIMED_OUT
        else:
            req.state = InternalRequestState.CANCELLED
        terminal_order.append(req)

    def _finalize_success(req: _Request, completed_at_ns: int) -> None:
        assert req.started_at_ns is not None
        execution_wall_ms = ns_to_ms(completed_at_ns - req.started_at_ns)
        req.completed_at_ns = completed_at_ns
        if not is_valid_duration_ms(execution_wall_ms):  # pragma: no cover - defensive
            req.execution_wall_ms = None
            req.error_type = "InvalidDuration"
            _record_terminal(req, RequestTerminalStatus.FAILED)
            return
        # Post-hoc deadline check if still unmarked (race with waiter).
        deadline = _deadline_ns(req.submitted_at_ns, timeout_seconds)
        if deadline is not None and completed_at_ns > deadline:
            req.execution_wall_ms = execution_wall_ms
            req.error_type = "TimeoutDeadlineExceeded"
            _record_terminal(req, RequestTerminalStatus.TIMED_OUT)
            return
        req.execution_wall_ms = execution_wall_ms
        _record_terminal(req, RequestTerminalStatus.COMPLETED)

    def _finalize_failure(req: _Request, completed_at_ns: int, exc: BaseException) -> None:
        req.completed_at_ns = completed_at_ns
        if req.started_at_ns is not None:
            execution_wall_ms = ns_to_ms(completed_at_ns - req.started_at_ns)
            req.execution_wall_ms = (
                execution_wall_ms if is_valid_duration_ms(execution_wall_ms) else None
            )
        if isinstance(exc, CancelledError):
            req.error_type = "CancelledError"
            _record_terminal(req, RequestTerminalStatus.CANCELLED)
            return
        req.error_type = type(exc).__name__
        _record_terminal(req, RequestTerminalStatus.FAILED)

    def _all_offered_terminal() -> bool:
        return len(terminal_order) == offered

    executor = ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="ib-m06")
    window_close_ns: int | None = None
    try:
        # Active measurement: offer / complete / time out until every offered
        # request has a terminal accounting decision.
        while not _all_offered_terminal():
            now_ns = clock.now_ns()

            # Expire pending requests that passed their deadline before start.
            still_pending: list[_Request] = []
            for req in pending:
                deadline = _deadline_ns(req.submitted_at_ns, timeout_seconds)
                if deadline is not None and now_ns > deadline:
                    req.completed_at_ns = now_ns
                    req.error_type = "TimeoutDeadlineExceeded"
                    _record_terminal(req, RequestTerminalStatus.TIMED_OUT)
                else:
                    still_pending.append(req)
            pending = still_pending

            # Dispatch up to concurrency.
            while pending and len(in_flight) < concurrency and not _all_offered_terminal():
                req = pending.pop(0)
                now_ns = clock.now_ns()
                deadline = _deadline_ns(req.submitted_at_ns, timeout_seconds)
                if deadline is not None and now_ns > deadline:
                    req.completed_at_ns = now_ns
                    req.error_type = "TimeoutDeadlineExceeded"
                    _record_terminal(req, RequestTerminalStatus.TIMED_OUT)
                    continue
                req.started_at_ns = now_ns
                req.queue_wait_ms = ns_to_ms(now_ns - req.submitted_at_ns)
                req.state = InternalRequestState.RUNNING
                started_count += 1
                future = executor.submit(_invoke_with_token, workload, req.cancel_token)
                req.future = future
                in_flight[future] = req

            if collector is not None:
                collector.tick()

            if _all_offered_terminal():
                break

            if not in_flight:
                # Pending may still exist with no timeout; keep dispatching.
                continue

            # Wait for any completion, but wake periodically for deadline checks.
            timeout_wait = 0.05
            if timeout_seconds is not None:
                soonest: float | None = None
                now_ns = clock.now_ns()
                for req in in_flight.values():
                    if req.outcome_recorded:
                        continue
                    deadline = _deadline_ns(req.submitted_at_ns, timeout_seconds)
                    if deadline is None:
                        continue
                    remaining = (deadline - now_ns) / 1_000_000_000.0
                    if soonest is None or remaining < soonest:
                        soonest = remaining
                if soonest is not None:
                    timeout_wait = max(0.0, min(timeout_wait, soonest))

            done, _ = wait(
                tuple(in_flight.keys()),
                timeout=timeout_wait,
                return_when=FIRST_COMPLETED,
            )

            now_ns = clock.now_ns()
            # Time out running requests that exceeded deadline.
            for future, req in list(in_flight.items()):
                if req.outcome_recorded:
                    continue
                deadline = _deadline_ns(req.submitted_at_ns, timeout_seconds)
                if deadline is not None and now_ns > deadline and future not in done:
                    req.cancel_token.cancel()
                    req.completed_at_ns = now_ns
                    if req.started_at_ns is not None:
                        req.execution_wall_ms = ns_to_ms(now_ns - req.started_at_ns)
                    req.error_type = "TimeoutDeadlineExceeded"
                    _record_terminal(req, RequestTerminalStatus.TIMED_OUT)
                    # Keep future in in_flight until drained post-window.

            for future in done:
                req = in_flight.pop(future)
                completed_at_ns = clock.now_ns()
                try:
                    future.result()
                    if req.outcome_recorded:
                        # Late completion after timeout/cancel — ignore.
                        continue
                    _finalize_success(req, completed_at_ns)
                except Exception as exc:
                    if req.outcome_recorded:
                        continue
                    _finalize_failure(req, completed_at_ns, exc)

            if collector is not None:
                collector.tick()

        window_close_ns = clock.now_ns()

        # Post-window: drain finished futures without mutating terminals; then
        # await remaining stragglers (unbounded after grace warning).
        for future in list(in_flight.keys()):
            if future.done():
                req = in_flight.pop(future)
                try:
                    future.result()
                except Exception:
                    pass
                # Late result: accounting already terminal; do not reclassify.

        outstanding = [future for future in in_flight.keys() if not future.done()]
        # Also include any terminal-order futures still live (should be subset).
        for req in terminal_order:
            if req.future is not None and not req.future.done() and req.future not in outstanding:
                outstanding.append(req.future)

        _await_outstanding_futures(
            outstanding,
            grace_seconds=grace_seconds,
            warnings=warnings,
        )
        for future in list(in_flight.keys()):
            in_flight.pop(future, None)
            try:
                future.result()
            except Exception:
                pass
    finally:
        executor.shutdown(wait=True, cancel_futures=False)

    # Any pending left (shouldn't happen once all offered are terminal).
    for req in pending:  # pragma: no cover - loop drains pending
        if not req.outcome_recorded:
            req.completed_at_ns = clock.now_ns()
            req.error_type = "SchedulerShutdown"
            _record_terminal(req, RequestTerminalStatus.CANCELLED)
        if window_close_ns is None:
            window_close_ns = clock.now_ns()

    assert window_close_ns is not None

    completed = failed = timed_out = cancelled = 0
    outcomes: list[RequestOutcome] = []
    samples: list[LatencySample] = []
    for req in terminal_order:
        assert req.terminal is not None
        if req.terminal is RequestTerminalStatus.COMPLETED:
            completed += 1
        elif req.terminal is RequestTerminalStatus.FAILED:
            failed += 1
        elif req.terminal is RequestTerminalStatus.TIMED_OUT:
            timed_out += 1
        else:
            cancelled += 1
        outcomes.append(
            RequestOutcome(
                request_id=req.request_id,
                status=req.terminal,
                submitted_at_ns=req.submitted_at_ns,
                started_at_ns=req.started_at_ns,
                completed_at_ns=req.completed_at_ns,
                queue_wait_ms=req.queue_wait_ms,
                execution_wall_ms=req.execution_wall_ms,
                error_type=req.error_type,
            )
        )
        if (
            req.terminal is RequestTerminalStatus.COMPLETED
            and req.execution_wall_ms is not None
            and is_valid_duration_ms(req.execution_wall_ms)
        ):
            samples.append(
                LatencySample(
                    duration_ms=req.execution_wall_ms,
                    timing_method=TimingMethod.HOST_WALL,
                    request_id=req.request_id,
                )
            )

    accounting = RequestAccounting(
        offered=offered,
        started=started_count,
        completed=completed,
        failed=failed,
        timed_out=timed_out,
        cancelled=cancelled,
        rejected=0,
    )
    return accounting, outcomes, samples, warnings, window_close_ns
