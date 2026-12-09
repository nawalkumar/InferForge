"""Telemetry providers and measurement-window sampler (M05).

NVML is never imported here; CUDA devices resolve the optional provider via
``importlib`` (DEC-M05-05). Sampling is synchronous and interval-gated (DEC-M05-03).
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from inference_bench.domain import (
    BenchmarkWarning,
    DeviceClass,
    MetricAvailability,
    TelemetrySample,
    device_class_of,
)
from inference_bench.errors import TelemetryError
from inference_bench.protocols import Clock, TelemetryProvider

DEFAULT_TELEMETRY_INTERVAL_MS = 100
PROVIDER_UNAVAILABLE = "unavailable"
PROVIDER_NVML = "nvml"

_CPU_REASON = "cpu_device_no_gpu_telemetry"


def effective_telemetry_interval_ms(configured: int | None) -> int:
    """Return the disclosed interval used when telemetry is enabled (DEC-M05-02)."""
    if configured is None:
        return DEFAULT_TELEMETRY_INTERVAL_MS
    if configured < 1:
        raise TelemetryError("telemetry_interval_ms must be >= 1")
    return configured


class UnavailableTelemetryProvider:
    """Explicit no-op / unavailable provider for CPU or missing capabilities."""

    def __init__(
        self,
        reason: str,
        *,
        availability: MetricAvailability = MetricAvailability.UNAVAILABLE,
        name: str = PROVIDER_UNAVAILABLE,
    ) -> None:
        if not reason.strip():
            raise TelemetryError("unavailable telemetry reason must be non-empty")
        self._reason = reason
        self._availability = availability
        self._name = name
        self._closed = False

    @property
    def name(self) -> str:
        return self._name

    def is_available(self) -> tuple[bool, str | None]:
        return False, self._reason

    def sample(self, device: str) -> TelemetrySample:
        if self._closed:
            raise TelemetryError("telemetry provider is closed")
        return TelemetrySample(
            timestamp_utc=datetime.now(UTC),
            elapsed_ms=0.0,
            provider=self._name,
            availability=self._availability,
            unavailable_reason=self._reason,
        )

    def close(self) -> None:
        self._closed = True


class TelemetryCollector:
    """Interval-gated sampler scoped to the measurement window."""

    def __init__(
        self,
        provider: TelemetryProvider,
        *,
        device: str,
        interval_ms: int,
        clock: Clock,
        utc_now: Callable[[], datetime] | None = None,
    ) -> None:
        if interval_ms < 1:
            raise TelemetryError("interval_ms must be >= 1")
        self._provider = provider
        self._device = device
        self._interval_ns = int(interval_ms) * 1_000_000
        self._clock = clock
        self._utc_now = utc_now or (lambda: datetime.now(UTC))
        self._samples: list[TelemetrySample] = []
        self._warnings: list[BenchmarkWarning] = []
        self._active = False
        self._closed = False
        self._window_open_ns: int | None = None
        self._last_sample_ns: int | None = None
        self.interval_ms = interval_ms

    @property
    def samples(self) -> tuple[TelemetrySample, ...]:
        return tuple(self._samples)

    @property
    def warnings(self) -> tuple[BenchmarkWarning, ...]:
        return tuple(self._warnings)

    @property
    def active(self) -> bool:
        return self._active

    def start(self) -> None:
        if self._closed:
            raise TelemetryError("cannot start a closed telemetry collector")
        if self._active:
            raise TelemetryError("telemetry collector already active")
        self._window_open_ns = self._clock.now_ns()
        self._active = True
        self._capture(force=True, now_ns=self._window_open_ns)

    def tick(self) -> None:
        """Possibly take a sample if the configured interval has elapsed."""
        if not self._active or self._closed:
            return
        self._capture(force=False)

    def stop(self) -> None:
        if not self._active:
            return
        self._capture(force=True)
        self._active = False

    def close(self) -> None:
        self._active = False
        self._closed = True
        try:
            self._provider.close()
        except Exception as exc:  # noqa: BLE001 — record, do not raise into engine finally
            self._warnings.append(
                BenchmarkWarning(
                    code="telemetry_close_failed",
                    message=f"telemetry provider close failed: {type(exc).__name__}: {exc}",
                )
            )

    def _capture(self, *, force: bool, now_ns: int | None = None) -> None:
        assert self._window_open_ns is not None
        stamp_ns = self._clock.now_ns() if now_ns is None else now_ns
        if (
            not force
            and self._last_sample_ns is not None
            and (stamp_ns - self._last_sample_ns) < self._interval_ns
        ):
            return
        elapsed_ms = (stamp_ns - self._window_open_ns) / 1_000_000.0
        try:
            raw = self._provider.sample(self._device)
        except Exception as exc:  # noqa: BLE001 — sample errors become ERROR samples
            self._samples.append(
                TelemetrySample(
                    timestamp_utc=self._utc_now(),
                    elapsed_ms=elapsed_ms,
                    provider=getattr(self._provider, "name", "unknown"),
                    availability=MetricAvailability.ERROR,
                    unavailable_reason=f"sample_failed: {type(exc).__name__}: {exc}",
                )
            )
            self._warnings.append(
                BenchmarkWarning(
                    code="telemetry_sample_failed",
                    message=f"telemetry sample failed: {type(exc).__name__}: {exc}",
                )
            )
            self._last_sample_ns = stamp_ns
            return

        # Rewrite elapsed against the measurement-window clock; preserve metrics.
        self._samples.append(
            TelemetrySample(
                timestamp_utc=self._utc_now(),
                elapsed_ms=elapsed_ms,
                provider=raw.provider,
                availability=raw.availability,
                gpu_utilization_percent=raw.gpu_utilization_percent,
                memory_used_bytes=raw.memory_used_bytes,
                memory_total_bytes=raw.memory_total_bytes,
                temperature_c=raw.temperature_c,
                power_watts=raw.power_watts,
                device_name=raw.device_name,
                device_uuid=raw.device_uuid,
                unavailable_reason=raw.unavailable_reason,
            )
        )
        self._last_sample_ns = stamp_ns


def resolve_telemetry_provider(
    device: str,
    *,
    pynvml_module: Any | None = None,
) -> TelemetryProvider:
    """Select a telemetry provider for ``device`` (DEC-M05-04/05)."""
    if device_class_of(device) is DeviceClass.CPU:
        return UnavailableTelemetryProvider(
            _CPU_REASON,
            availability=MetricAvailability.UNSUPPORTED,
        )

    module = importlib.import_module("inference_bench.nvml_telemetry")
    provider = module.NvmlTelemetryProvider(pynvml_module=pynvml_module)
    available, reason = provider.is_available()
    if not available:
        provider.close()
        return UnavailableTelemetryProvider(
            reason or "nvml_unavailable",
            availability=MetricAvailability.UNAVAILABLE,
            name=PROVIDER_NVML,
        )
    return provider
