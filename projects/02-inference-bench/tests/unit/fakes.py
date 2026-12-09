"""Deterministic fakes for M03 engine tests (no real sleeps, no GPU)."""

from __future__ import annotations

from typing import Any

from inference_bench.domain import WorkloadSpec


class FakeClock:
    """Injectable monotonic clock.

    Either returns a preloaded sequence of timestamps, or advances by ``step_ns``
    on every ``now_ns`` call starting from ``start_ns``.
    """

    def __init__(
        self,
        *,
        timestamps: list[int] | None = None,
        start_ns: int = 0,
        step_ns: int = 1_000_000,
    ) -> None:
        self._timestamps = list(timestamps) if timestamps is not None else None
        self._t = start_ns
        self._step = step_ns
        self.calls = 0

    def now_ns(self) -> int:
        self.calls += 1
        if self._timestamps is not None:
            if not self._timestamps:
                raise RuntimeError("FakeClock timestamp sequence exhausted")
            return self._timestamps.pop(0)
        self._t += self._step
        return self._t


class FakeWorkload:
    """Controllable workload implementing the M02 ``Workload`` protocol."""

    def __init__(
        self,
        spec: WorkloadSpec,
        *,
        prepare_error: BaseException | None = None,
        invoke_errors: dict[int, BaseException] | None = None,
        sync_errors: dict[int, BaseException] | None = None,
        warmup_sync_error: BaseException | None = None,
        pre_window_sync_error: BaseException | None = None,
        cleanup_error: BaseException | None = None,
        mutate_metadata: bool = False,
        supports_concurrent_invokes: bool = True,
    ) -> None:
        self._spec = spec
        self.prepare_error = prepare_error
        self.invoke_errors = dict(invoke_errors or {})
        self.sync_errors = dict(sync_errors or {})
        self.warmup_sync_error = warmup_sync_error
        self.pre_window_sync_error = pre_window_sync_error
        self.cleanup_error = cleanup_error
        self.mutate_metadata = mutate_metadata
        self.supports_concurrent_invokes = supports_concurrent_invokes

        self.prepare_calls = 0
        self.invoke_calls = 0
        self.sync_calls = 0
        self.cleanup_calls = 0
        self.lifecycle: list[str] = []
        self.last_prepare: tuple[int, str, int] | None = None

    @property
    def spec(self) -> WorkloadSpec:
        return self._spec

    def prepare(self, batch_size: int, device: str, seed: int) -> None:
        self.prepare_calls += 1
        self.lifecycle.append("prepare")
        self.last_prepare = (batch_size, device, seed)
        if self.mutate_metadata:
            # Attempt mutation of frozen nested mapping if it is a plain dict.
            try:
                self._spec.parameters["mutated"] = True  # type: ignore[index]
            except (TypeError, AttributeError):
                pass
        if self.prepare_error is not None:
            raise self.prepare_error

    def invoke(self) -> Any:
        self.invoke_calls += 1
        self.lifecycle.append("invoke")
        err = self.invoke_errors.get(self.invoke_calls)
        if err is not None:
            raise err
        return None

    def synchronize(self) -> None:
        self.sync_calls += 1
        self.lifecycle.append("sync")
        # First syncs may be warmup; engine does warmup invoke+sync pairs then one
        # pre-window sync. Callers configure errors by absolute sync call index.
        if self.sync_calls in self.sync_errors:
            raise self.sync_errors[self.sync_calls]
        return None

    def cleanup(self) -> None:
        self.cleanup_calls += 1
        self.lifecycle.append("cleanup")
        if self.cleanup_error is not None:
            raise self.cleanup_error
