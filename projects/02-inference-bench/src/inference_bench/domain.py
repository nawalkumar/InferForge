"""Typed domain models for InferenceBench (M02).

Metric *algorithms* (percentiles, throughput aggregation) are specified in
``docs/BENCHMARK_METHODOLOGY.md`` and implemented in later milestones. This module
defines the data contracts, enums, configuration validation (FR-16 / DEC-M01-21),
and compatibility fingerprint identity fields (methodology §10).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any

from inference_bench import (
    PERCENTILE_METHOD_V1,
    REPORT_SCHEMA_NAME,
    REPORT_SCHEMA_VERSION,
    STDDEV_DEFINITION_V1,
)
from inference_bench.errors import ConfigurationError

JsonValue = None | bool | int | float | str | list[Any] | dict[str, Any]


def normalize_json_value(value: JsonValue) -> JsonValue:
    """Deterministic JSON-compatible normalization (REQUIREMENTS §5.1).

    - Mapping keys are sorted recursively.
    - ``bool`` is preserved (not coerced to int).
    - Integers remain integers; floats remain floats.
    - Non-finite floats raise ``ConfigurationError`` (forbidden in fingerprints/reports).
    - Sequences become lists.
    """
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ConfigurationError(f"non-finite float is not JSON-normalizable: {value!r}")
        return value
    if isinstance(value, Mapping):
        normalized: dict[str, JsonValue] = {}
        for key in sorted(value.keys(), key=lambda item: str(item)):
            if not isinstance(key, str):
                raise ConfigurationError(
                    f"JSON object keys must be strings, got {type(key).__name__}"
                )
            normalized[key] = normalize_json_value(value[key])  # type: ignore[arg-type]
        return normalized
    if isinstance(value, (list, tuple)):
        return [normalize_json_value(item) for item in value]  # type: ignore[arg-type]
    raise ConfigurationError(
        f"unsupported JSON value type for normalization: {type(value).__name__}"
    )


class BackendKind(StrEnum):
    CPU = "cpu"
    PYTORCH_CUDA = "pytorch_cuda"
    # TENSORRT is reserved for a future schema/release; do not advertise support in M02.


class DeviceKind(StrEnum):
    CPU = "cpu"
    CUDA = "cuda"


class RunStatus(StrEnum):
    COMPLETED = "completed"
    PARTIAL = "partial"
    FAILED = "failed"


class MetricAvailability(StrEnum):
    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"
    UNSUPPORTED = "unsupported"
    ERROR = "error"


class TimingMethod(StrEnum):
    HOST_WALL = "host_wall"
    DEVICE_EVENT = "device_event"
    MIXED = "mixed"


class RequestTerminalStatus(StrEnum):
    """Terminal status for an *offered* measurement-phase request (methodology §7.1)."""

    COMPLETED = "completed"
    FAILED = "failed"
    TIMED_OUT = "timed_out"
    CANCELLED = "cancelled"


class DeviceClass(StrEnum):
    CPU = "cpu"
    CUDA = "cuda"


def device_class_of(device: str) -> DeviceClass:
    """Map a device string to its compatibility class."""
    normalized = device.strip().lower()
    if normalized == "cpu" or normalized.startswith("cpu:"):
        return DeviceClass.CPU
    if normalized == "cuda" or normalized.startswith("cuda:"):
        return DeviceClass.CUDA
    msg = f"unsupported device string for class resolution: {device!r}"
    raise ConfigurationError(msg)


def _require_finite_number(name: str, value: float | int) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ConfigurationError(f"{name} must be a finite number, got {value!r}")
    return number


def _require_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigurationError(f"{name} must be an int, got {type(value).__name__}")
    return value


@dataclass(frozen=True, slots=True, kw_only=True)
class BenchmarkConfig:
    """User-declared run configuration (validated at construction)."""

    workload_id: str
    backend: BackendKind
    device: str
    batch_size: int
    warmup_iterations: int
    measurement_iterations: int
    concurrency: int = 1
    precision: str | None = None
    seed: int = 0
    telemetry_enabled: bool = False
    telemetry_interval_ms: int | None = None
    timeout_seconds: float | None = None
    straggler_grace_seconds: float | None = None
    timing_method: TimingMethod = TimingMethod.HOST_WALL
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_benchmark_config(self)


def validate_benchmark_config(config: BenchmarkConfig) -> None:
    """Apply FR-16 / DEC-M01-21 / methodology §2 constraints."""
    if not isinstance(config.workload_id, str) or not config.workload_id.strip():
        raise ConfigurationError("workload_id must be a non-empty string")
    if not isinstance(config.device, str) or not config.device.strip():
        raise ConfigurationError("device must be a non-empty string")
    try:
        device_class_of(config.device)
    except ConfigurationError:
        raise
    except Exception as exc:  # pragma: no cover - defensive
        raise ConfigurationError(str(exc)) from exc

    batch_size = _require_int("batch_size", config.batch_size)
    if batch_size < 1:
        raise ConfigurationError("batch_size must be >= 1")

    measurement_iterations = _require_int("measurement_iterations", config.measurement_iterations)
    if measurement_iterations < 1:
        raise ConfigurationError("measurement_iterations must be >= 1")

    concurrency = _require_int("concurrency", config.concurrency)
    if concurrency < 1:
        raise ConfigurationError("concurrency must be >= 1")

    warmup = _require_int("warmup_iterations", config.warmup_iterations)
    if warmup < 0:
        raise ConfigurationError("warmup_iterations must be >= 0")

    _require_int("seed", config.seed)

    if config.telemetry_interval_ms is not None:
        interval = _require_int("telemetry_interval_ms", config.telemetry_interval_ms)
        if interval < 1:
            raise ConfigurationError(
                "telemetry_interval_ms must be >= 1 when supplied (omit for default)"
            )

    if config.timeout_seconds is not None:
        timeout = _require_finite_number("timeout_seconds", config.timeout_seconds)
        if timeout <= 0:
            raise ConfigurationError(
                "timeout_seconds must be > 0 when supplied; omit for no timeout"
            )

    if config.straggler_grace_seconds is not None:
        grace = _require_finite_number("straggler_grace_seconds", config.straggler_grace_seconds)
        if grace <= 0:
            raise ConfigurationError(
                "straggler_grace_seconds must be > 0 when supplied; "
                "omit for the default post-window grace policy"
            )

    if config.precision is not None and (
        not isinstance(config.precision, str) or not config.precision.strip()
    ):
        raise ConfigurationError("precision must be None or a non-empty string")

    for key, value in config.metadata.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ConfigurationError("metadata keys and values must be strings")


@dataclass(frozen=True, slots=True, kw_only=True)
class WorkloadSpec:
    workload_id: str
    display_name: str
    workload_version: str
    input_shape: JsonValue
    batch_size: int
    precision: str | None
    seed: int
    model_fingerprint: str | None = None
    parameters: Mapping[str, JsonValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.workload_id.strip():
            raise ConfigurationError("workload_id must be non-empty")
        if not self.display_name.strip():
            raise ConfigurationError("display_name must be non-empty")
        if not self.workload_version.strip():
            raise ConfigurationError("workload_version must be non-empty")
        if _require_int("batch_size", self.batch_size) < 1:
            raise ConfigurationError("batch_size must be >= 1")
        _require_int("seed", self.seed)


@dataclass(frozen=True, slots=True, kw_only=True)
class LatencySample:
    """One measured latency observation in milliseconds."""

    duration_ms: float
    timing_method: TimingMethod
    request_id: str | None = None

    def __post_init__(self) -> None:
        value = _require_finite_number("duration_ms", self.duration_ms)
        if value < 0:
            raise ConfigurationError("duration_ms must be >= 0")


@dataclass(frozen=True, slots=True, kw_only=True)
class LatencySummary:
    """Latency distribution fields (methodology §3.4).

    When ``availability`` is not ``available``, percentile fields are None and
    must not be read as zero (DEC-M01-13). Population of numeric fields from raw
    samples is an M03 responsibility.
    """

    sample_count: int
    availability: MetricAvailability
    percentile_method: str = PERCENTILE_METHOD_V1
    stddev_definition: str = STDDEV_DEFINITION_V1
    unavailable_reason: str | None = None
    min_ms: float | None = None
    mean_ms: float | None = None
    median_ms: float | None = None
    p50_ms: float | None = None
    p95_ms: float | None = None
    p99_ms: float | None = None
    max_ms: float | None = None
    stddev_ms: float | None = None

    def __post_init__(self) -> None:
        if self.sample_count < 0:
            raise ConfigurationError("sample_count must be >= 0")
        if self.availability is MetricAvailability.AVAILABLE:
            if self.sample_count == 0:
                raise ConfigurationError("available latency summary cannot have sample_count == 0")
            for name in (
                "min_ms",
                "mean_ms",
                "median_ms",
                "p50_ms",
                "p95_ms",
                "p99_ms",
                "max_ms",
                "stddev_ms",
            ):
                value = getattr(self, name)
                if value is None:
                    raise ConfigurationError(
                        f"{name} required when latency availability is available"
                    )
                number = _require_finite_number(name, value)
                if number < 0:
                    raise ConfigurationError(f"{name} must be >= 0")
        elif self.sample_count == 0 and self.unavailable_reason is None:
            object.__setattr__(self, "unavailable_reason", "no_measured_samples")


def unavailable_latency_summary(
    *,
    sample_count: int = 0,
    reason: str = "no_measured_samples",
) -> LatencySummary:
    return LatencySummary(
        sample_count=sample_count,
        availability=MetricAvailability.UNAVAILABLE,
        unavailable_reason=reason,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class ThroughputSummary:
    completed_requests: int
    completed_items: int
    measurement_window_seconds: float | None
    requests_per_second: float | None
    items_per_second: float | None
    availability: MetricAvailability = MetricAvailability.AVAILABLE
    unavailable_reason: str | None = None

    def __post_init__(self) -> None:
        if self.completed_requests < 0 or self.completed_items < 0:
            raise ConfigurationError("completed_* counts must be >= 0")
        if self.availability is MetricAvailability.AVAILABLE:
            if self.measurement_window_seconds is None:
                raise ConfigurationError(
                    "measurement_window_seconds required when throughput is available"
                )
            window = _require_finite_number(
                "measurement_window_seconds", self.measurement_window_seconds
            )
            if window <= 0:
                raise ConfigurationError(
                    "measurement_window_seconds must be > 0 when throughput is available"
                )
            if self.requests_per_second is None or self.items_per_second is None:
                raise ConfigurationError("throughput rates required when available")
            _require_finite_number("requests_per_second", self.requests_per_second)
            _require_finite_number("items_per_second", self.items_per_second)


@dataclass(frozen=True, slots=True, kw_only=True)
class RequestOutcome:
    request_id: str
    status: RequestTerminalStatus
    submitted_at_ns: int
    started_at_ns: int | None = None
    completed_at_ns: int | None = None
    queue_wait_ms: float | None = None
    execution_wall_ms: float | None = None
    error_type: str | None = None

    def __post_init__(self) -> None:
        if not self.request_id.strip():
            raise ConfigurationError("request_id must be non-empty")
        if self.submitted_at_ns < 0:
            raise ConfigurationError("submitted_at_ns must be >= 0")


@dataclass(frozen=True, slots=True, kw_only=True)
class RequestAccounting:
    """Aggregate counters for a measurement phase (methodology §7)."""

    offered: int
    started: int
    completed: int
    failed: int
    timed_out: int
    cancelled: int
    rejected: int = 0

    def __post_init__(self) -> None:
        for name in (
            "offered",
            "started",
            "completed",
            "failed",
            "timed_out",
            "cancelled",
            "rejected",
        ):
            if getattr(self, name) < 0:
                raise ConfigurationError(f"{name} must be >= 0")
        terminal = self.completed + self.failed + self.timed_out + self.cancelled
        if self.offered != terminal:
            raise ConfigurationError(
                "offered must equal completed+failed+timed_out+cancelled "
                f"(offered={self.offered}, terminal={terminal})"
            )
        if self.started > self.offered:
            raise ConfigurationError("started cannot exceed offered")


@dataclass(frozen=True, slots=True, kw_only=True)
class TelemetrySample:
    timestamp_utc: datetime
    elapsed_ms: float
    provider: str
    availability: MetricAvailability
    gpu_utilization_percent: float | None = None
    memory_used_bytes: int | None = None
    memory_total_bytes: int | None = None
    temperature_c: float | None = None
    power_watts: float | None = None
    device_name: str | None = None
    device_uuid: str | None = None
    unavailable_reason: str | None = None

    def __post_init__(self) -> None:
        _require_finite_number("elapsed_ms", self.elapsed_ms)
        if not self.provider.strip():
            raise ConfigurationError("provider must be non-empty")
        if self.gpu_utilization_percent is not None:
            util = _require_finite_number("gpu_utilization_percent", self.gpu_utilization_percent)
            if util < 0 or util > 100:
                raise ConfigurationError("gpu_utilization_percent must be in [0, 100]")
        if self.memory_used_bytes is not None and self.memory_used_bytes < 0:
            raise ConfigurationError("memory_used_bytes must be >= 0")
        if self.memory_total_bytes is not None and self.memory_total_bytes < 0:
            raise ConfigurationError("memory_total_bytes must be >= 0")


@dataclass(frozen=True, slots=True, kw_only=True)
class EnvironmentMetadata:
    python_version: str
    platform: str
    architecture: str
    package_version: str
    gpu_name: str | None = None
    gpu_uuid: str | None = None
    memory_total_bytes: int | None = None
    driver_version: str | None = None
    cuda_version: str | None = None
    framework_name: str | None = None
    framework_version: str | None = None
    colab: bool | None = None
    extra: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True, kw_only=True)
class CompatibilityFingerprint:
    """Fields that must match for default comparison (methodology §10 / DEC-M01-22/23)."""

    schema_version: str
    workload_id: str
    workload_version: str
    model_fingerprint: str | None
    workload_parameters: Mapping[str, JsonValue]
    backend: BackendKind
    device_class: DeviceClass
    device: str
    precision: str | None
    batch_size: int
    seed: int
    concurrency: int
    input_shape: JsonValue
    timing_method: TimingMethod
    percentile_method: str
    warmup_iterations: int
    measurement_iterations: int
    telemetry_enabled: bool
    telemetry_interval_ms: int | None
    framework_name: str | None
    framework_major: int | None
    gpu_name: str | None
    gpu_uuid: str | None
    memory_total_bytes: int | None


def build_compatibility_fingerprint(
    *,
    config: BenchmarkConfig,
    workload: WorkloadSpec,
    environment: EnvironmentMetadata,
    percentile_method: str = PERCENTILE_METHOD_V1,
    schema_version: str = REPORT_SCHEMA_VERSION,
) -> CompatibilityFingerprint:
    """Construct fingerprint identity from config/workload/environment.

    Operational ``config.metadata`` is intentionally excluded (DEC-M01-23).
    Semantic ``workload.parameters`` and ``input_shape`` are JSON-normalized.
    """
    framework_major: int | None = None
    if environment.framework_version is not None:
        major_token = environment.framework_version.split(".", 1)[0]
        if major_token.isdigit():
            framework_major = int(major_token)

    parameters = normalize_json_value(dict(workload.parameters))
    assert isinstance(parameters, dict)

    return CompatibilityFingerprint(
        schema_version=schema_version,
        workload_id=workload.workload_id,
        workload_version=workload.workload_version,
        model_fingerprint=workload.model_fingerprint,
        workload_parameters=parameters,
        backend=config.backend,
        device_class=device_class_of(config.device),
        device=config.device,
        precision=config.precision,
        batch_size=config.batch_size,
        seed=config.seed,
        concurrency=config.concurrency,
        input_shape=normalize_json_value(workload.input_shape),
        timing_method=config.timing_method,
        percentile_method=percentile_method,
        warmup_iterations=config.warmup_iterations,
        measurement_iterations=config.measurement_iterations,
        telemetry_enabled=config.telemetry_enabled,
        telemetry_interval_ms=(config.telemetry_interval_ms if config.telemetry_enabled else None),
        framework_name=environment.framework_name,
        framework_major=framework_major,
        gpu_name=environment.gpu_name,
        gpu_uuid=environment.gpu_uuid,
        memory_total_bytes=environment.memory_total_bytes,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class BenchmarkReportIdentity:
    """Minimal report identity fields for schema 1.0 (full report assembly is M07)."""

    schema_name: str = REPORT_SCHEMA_NAME
    schema_version: str = REPORT_SCHEMA_VERSION
    report_id: str
    created_at_utc: datetime
    status: RunStatus
    config: BenchmarkConfig
    workload: WorkloadSpec
    environment: EnvironmentMetadata
    fingerprint: CompatibilityFingerprint
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.report_id.strip():
            raise ConfigurationError("report_id must be non-empty")


@dataclass(frozen=True, slots=True, kw_only=True)
class BackendCapabilities:
    kind: BackendKind
    available: bool
    devices: tuple[str, ...] = ()
    supports_device_event_timing: bool = False
    reason: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class BenchmarkWarning:
    """Machine-readable warning attached to a benchmark result (methodology §4.5)."""

    code: str
    message: str

    def __post_init__(self) -> None:
        if not self.code.strip():
            raise ConfigurationError("warning code must be non-empty")
        if not self.message.strip():
            raise ConfigurationError("warning message must be non-empty")


@dataclass(frozen=True, slots=True, kw_only=True)
class BenchmarkResult:
    """Structured outcome of a single engine run (M03+; full report assembly is M07)."""

    status: RunStatus
    config: BenchmarkConfig
    workload: WorkloadSpec
    timing_method: TimingMethod
    latency: LatencySummary
    throughput: ThroughputSummary
    accounting: RequestAccounting
    outcomes: tuple[RequestOutcome, ...] = ()
    samples: tuple[LatencySample, ...] = ()
    warnings: tuple[BenchmarkWarning, ...] = ()
    errors: tuple[str, ...] = ()
    measurement_window_seconds: float | None = None
    telemetry_samples: tuple[TelemetrySample, ...] = ()
    telemetry_interval_ms: int | None = None
    telemetry_provider: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class BenchmarkReport:
    """Canonical schema 1.0 report document assembled by the reporting module."""

    schema_name: str
    schema_version: str
    report_id: str
    created_at_utc: datetime
    status: RunStatus
    config: BenchmarkConfig
    workload: WorkloadSpec
    environment: EnvironmentMetadata
    fingerprint: CompatibilityFingerprint
    timing_method: TimingMethod
    percentile_method: str
    stddev_definition: str
    latency: LatencySummary
    throughput: ThroughputSummary
    accounting: RequestAccounting
    measurement_window_seconds: float | None
    outcomes: tuple[RequestOutcome, ...]
    samples: tuple[LatencySample, ...]
    telemetry_samples: tuple[TelemetrySample, ...]
    telemetry_interval_ms: int | None
    telemetry_provider: str | None
    warnings: tuple[BenchmarkWarning, ...]
    errors: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.schema_name.strip():
            raise ConfigurationError("schema_name must be non-empty")
        if not self.schema_version.strip():
            raise ConfigurationError("schema_version must be non-empty")
        if not self.report_id.strip():
            raise ConfigurationError("report_id must be non-empty")
        if not self.percentile_method.strip():
            raise ConfigurationError("percentile_method must be non-empty")
        if not self.stddev_definition.strip():
            raise ConfigurationError("stddev_definition must be non-empty")
