"""Benchmark report assembly, validation, JSON/CSV export (M07).

Canonical format is schema ``inferforge.inference_bench.report`` version ``1.0``.
Runtime validation is pure-Python (empty runtime deps). Tests may additionally
validate against the shipped JSON Schema via ``jsonschema``.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import tempfile
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path
from typing import Any, Literal

from inference_bench import (
    PERCENTILE_METHOD_V1,
    REPORT_SCHEMA_NAME,
    REPORT_SCHEMA_VERSION,
    STDDEV_DEFINITION_V1,
)
from inference_bench.domain import (
    BackendKind,
    BenchmarkConfig,
    BenchmarkReport,
    BenchmarkResult,
    BenchmarkWarning,
    CompatibilityFingerprint,
    DeviceClass,
    EnvironmentMetadata,
    JsonValue,
    LatencySample,
    LatencySummary,
    MetricAvailability,
    RequestAccounting,
    RequestOutcome,
    RequestTerminalStatus,
    RunStatus,
    TelemetrySample,
    ThroughputSummary,
    TimingMethod,
    WorkloadSpec,
    build_compatibility_fingerprint,
    normalize_json_value,
)
from inference_bench.environment import collect_environment_metadata, environment_from_mapping
from inference_bench.errors import ReportValidationError

CsvExportMode = Literal["summary", "samples"]

_SUPPORTED_SCHEMA_VERSIONS = frozenset({REPORT_SCHEMA_VERSION})


def _require_mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ReportValidationError(f"{path} must be an object")
    return value


def _require_str(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ReportValidationError(f"{path} must be a non-empty string")
    return value


def _optional_str(value: Any, path: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ReportValidationError(f"{path} must be a string or null")
    return value


def _require_int(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ReportValidationError(f"{path} must be an int")
    return value


def _optional_int(value: Any, path: str) -> int | None:
    if value is None:
        return None
    return _require_int(value, path)


def _require_float(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ReportValidationError(f"{path} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ReportValidationError(f"{path} must be finite")
    return number


def _optional_float(value: Any, path: str) -> float | None:
    if value is None:
        return None
    return _require_float(value, path)


def _require_bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise ReportValidationError(f"{path} must be a boolean")
    return value


def _parse_datetime(value: Any, path: str) -> datetime:
    text = _require_str(value, path)
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ReportValidationError(f"{path} is not a valid ISO-8601 datetime") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def format_datetime_utc(value: datetime) -> str:
    """Serialize datetimes as UTC ISO-8601 with a ``Z`` suffix."""
    if value.tzinfo is None:
        aware = value.replace(tzinfo=UTC)
    else:
        aware = value.astimezone(UTC)
    return aware.isoformat().replace("+00:00", "Z")


def schema_resource_path() -> Path:
    """Return the filesystem path of the packaged schema 1.0 document when available."""
    root = resources.files("inference_bench.schemas")
    return Path(str(root.joinpath("inferforge.inference_bench.report-1.0.json")))


def load_schema_document() -> dict[str, Any]:
    """Load the packaged JSON Schema for report version 1.0."""
    text = (
        resources.files("inference_bench.schemas")
        .joinpath("inferforge.inference_bench.report-1.0.json")
        .read_text(encoding="utf-8")
    )
    document = json.loads(text)
    if not isinstance(document, dict):
        raise ReportValidationError("packaged schema document must be an object")
    return document


def build_report(
    result: BenchmarkResult,
    *,
    environment: EnvironmentMetadata | None = None,
    report_id: str | None = None,
    created_at_utc: datetime | None = None,
    schema_version: str = REPORT_SCHEMA_VERSION,
) -> BenchmarkReport:
    """Assemble a canonical report from an engine result and environment metadata."""
    if schema_version not in _SUPPORTED_SCHEMA_VERSIONS:
        raise ReportValidationError(
            f"unsupported schema_version for build: {schema_version!r}; "
            f"supported={sorted(_SUPPORTED_SCHEMA_VERSIONS)}"
        )
    env = environment if environment is not None else collect_environment_metadata()
    created = created_at_utc if created_at_utc is not None else datetime.now(tz=UTC)
    if created.tzinfo is None:
        created = created.replace(tzinfo=UTC)
    else:
        created = created.astimezone(UTC)
    fingerprint = build_compatibility_fingerprint(
        config=result.config,
        workload=result.workload,
        environment=env,
        percentile_method=PERCENTILE_METHOD_V1,
        schema_version=schema_version,
    )
    return BenchmarkReport(
        schema_name=REPORT_SCHEMA_NAME,
        schema_version=schema_version,
        report_id=report_id or uuid.uuid4().hex,
        created_at_utc=created,
        status=result.status,
        config=result.config,
        workload=result.workload,
        environment=env,
        fingerprint=fingerprint,
        timing_method=result.timing_method,
        percentile_method=PERCENTILE_METHOD_V1,
        stddev_definition=STDDEV_DEFINITION_V1,
        latency=result.latency,
        throughput=result.throughput,
        accounting=result.accounting,
        measurement_window_seconds=result.measurement_window_seconds,
        outcomes=result.outcomes,
        samples=result.samples,
        telemetry_samples=result.telemetry_samples,
        telemetry_interval_ms=result.telemetry_interval_ms,
        telemetry_provider=result.telemetry_provider,
        warnings=result.warnings,
        errors=result.errors,
    )


def _encode_json_value(value: JsonValue) -> JsonValue:
    return normalize_json_value(value)


def _config_to_dict(config: BenchmarkConfig) -> dict[str, Any]:
    return {
        "workload_id": config.workload_id,
        "backend": config.backend.value,
        "device": config.device,
        "batch_size": config.batch_size,
        "warmup_iterations": config.warmup_iterations,
        "measurement_iterations": config.measurement_iterations,
        "concurrency": config.concurrency,
        "precision": config.precision,
        "seed": config.seed,
        "telemetry_enabled": config.telemetry_enabled,
        "telemetry_interval_ms": config.telemetry_interval_ms,
        "timeout_seconds": config.timeout_seconds,
        "straggler_grace_seconds": config.straggler_grace_seconds,
        "timing_method": config.timing_method.value,
        "metadata": dict(sorted(config.metadata.items())),
    }


def _workload_to_dict(workload: WorkloadSpec) -> dict[str, Any]:
    return {
        "workload_id": workload.workload_id,
        "display_name": workload.display_name,
        "workload_version": workload.workload_version,
        "input_shape": _encode_json_value(workload.input_shape),
        "batch_size": workload.batch_size,
        "precision": workload.precision,
        "seed": workload.seed,
        "model_fingerprint": workload.model_fingerprint,
        "parameters": _encode_json_value(dict(workload.parameters)),
    }


def _environment_to_dict(environment: EnvironmentMetadata) -> dict[str, Any]:
    return {
        "python_version": environment.python_version,
        "platform": environment.platform,
        "architecture": environment.architecture,
        "package_version": environment.package_version,
        "gpu_name": environment.gpu_name,
        "gpu_uuid": environment.gpu_uuid,
        "memory_total_bytes": environment.memory_total_bytes,
        "driver_version": environment.driver_version,
        "cuda_version": environment.cuda_version,
        "framework_name": environment.framework_name,
        "framework_version": environment.framework_version,
        "colab": environment.colab,
        "extra": dict(sorted(environment.extra.items())),
    }


def _fingerprint_to_dict(fingerprint: CompatibilityFingerprint) -> dict[str, Any]:
    return {
        "schema_version": fingerprint.schema_version,
        "workload_id": fingerprint.workload_id,
        "workload_version": fingerprint.workload_version,
        "model_fingerprint": fingerprint.model_fingerprint,
        "workload_parameters": _encode_json_value(dict(fingerprint.workload_parameters)),
        "backend": fingerprint.backend.value,
        "device_class": fingerprint.device_class.value,
        "device": fingerprint.device,
        "precision": fingerprint.precision,
        "batch_size": fingerprint.batch_size,
        "seed": fingerprint.seed,
        "concurrency": fingerprint.concurrency,
        "input_shape": _encode_json_value(fingerprint.input_shape),
        "timing_method": fingerprint.timing_method.value,
        "percentile_method": fingerprint.percentile_method,
        "warmup_iterations": fingerprint.warmup_iterations,
        "measurement_iterations": fingerprint.measurement_iterations,
        "telemetry_enabled": fingerprint.telemetry_enabled,
        "telemetry_interval_ms": fingerprint.telemetry_interval_ms,
        "framework_name": fingerprint.framework_name,
        "framework_major": fingerprint.framework_major,
        "gpu_name": fingerprint.gpu_name,
        "gpu_uuid": fingerprint.gpu_uuid,
        "memory_total_bytes": fingerprint.memory_total_bytes,
    }


def _latency_to_dict(latency: LatencySummary) -> dict[str, Any]:
    return {
        "sample_count": latency.sample_count,
        "availability": latency.availability.value,
        "percentile_method": latency.percentile_method,
        "stddev_definition": latency.stddev_definition,
        "unavailable_reason": latency.unavailable_reason,
        "min_ms": latency.min_ms,
        "mean_ms": latency.mean_ms,
        "median_ms": latency.median_ms,
        "p50_ms": latency.p50_ms,
        "p95_ms": latency.p95_ms,
        "p99_ms": latency.p99_ms,
        "max_ms": latency.max_ms,
        "stddev_ms": latency.stddev_ms,
    }


def _throughput_to_dict(throughput: ThroughputSummary) -> dict[str, Any]:
    return {
        "completed_requests": throughput.completed_requests,
        "completed_items": throughput.completed_items,
        "measurement_window_seconds": throughput.measurement_window_seconds,
        "requests_per_second": throughput.requests_per_second,
        "items_per_second": throughput.items_per_second,
        "availability": throughput.availability.value,
        "unavailable_reason": throughput.unavailable_reason,
    }


def _accounting_to_dict(accounting: RequestAccounting) -> dict[str, Any]:
    return {
        "offered": accounting.offered,
        "started": accounting.started,
        "completed": accounting.completed,
        "failed": accounting.failed,
        "timed_out": accounting.timed_out,
        "cancelled": accounting.cancelled,
        "rejected": accounting.rejected,
    }


def _outcome_to_dict(outcome: RequestOutcome) -> dict[str, Any]:
    return {
        "request_id": outcome.request_id,
        "status": outcome.status.value,
        "submitted_at_ns": outcome.submitted_at_ns,
        "started_at_ns": outcome.started_at_ns,
        "completed_at_ns": outcome.completed_at_ns,
        "queue_wait_ms": outcome.queue_wait_ms,
        "execution_wall_ms": outcome.execution_wall_ms,
        "error_type": outcome.error_type,
    }


def _sample_to_dict(sample: LatencySample) -> dict[str, Any]:
    return {
        "duration_ms": sample.duration_ms,
        "timing_method": sample.timing_method.value,
        "request_id": sample.request_id,
    }


def _telemetry_to_dict(sample: TelemetrySample) -> dict[str, Any]:
    return {
        "timestamp_utc": format_datetime_utc(sample.timestamp_utc),
        "elapsed_ms": sample.elapsed_ms,
        "provider": sample.provider,
        "availability": sample.availability.value,
        "gpu_utilization_percent": sample.gpu_utilization_percent,
        "memory_used_bytes": sample.memory_used_bytes,
        "memory_total_bytes": sample.memory_total_bytes,
        "temperature_c": sample.temperature_c,
        "power_watts": sample.power_watts,
        "device_name": sample.device_name,
        "device_uuid": sample.device_uuid,
        "unavailable_reason": sample.unavailable_reason,
    }


def _warning_to_dict(warning: BenchmarkWarning) -> dict[str, Any]:
    return {"code": warning.code, "message": warning.message}


def report_to_dict(report: BenchmarkReport) -> dict[str, Any]:
    """Convert a report to a JSON-compatible mapping with stable key order."""
    document = {
        "schema_name": report.schema_name,
        "schema_version": report.schema_version,
        "report_id": report.report_id,
        "created_at_utc": format_datetime_utc(report.created_at_utc),
        "status": report.status.value,
        "config": _config_to_dict(report.config),
        "workload": _workload_to_dict(report.workload),
        "environment": _environment_to_dict(report.environment),
        "fingerprint": _fingerprint_to_dict(report.fingerprint),
        "methodology": {
            "timing_method": report.timing_method.value,
            "percentile_method": report.percentile_method,
            "stddev_definition": report.stddev_definition,
            "warmup_iterations": report.config.warmup_iterations,
            "measurement_iterations": report.config.measurement_iterations,
            "concurrency": report.config.concurrency,
            "batch_size": report.config.batch_size,
            "precision": report.config.precision,
            "seed": report.config.seed,
        },
        "timing_method": report.timing_method.value,
        "latency": _latency_to_dict(report.latency),
        "throughput": _throughput_to_dict(report.throughput),
        "accounting": _accounting_to_dict(report.accounting),
        "measurement_window_seconds": report.measurement_window_seconds,
        "outcomes": [_outcome_to_dict(item) for item in report.outcomes],
        "samples": [_sample_to_dict(item) for item in report.samples],
        "telemetry": {
            "provider": report.telemetry_provider,
            "interval_ms": report.telemetry_interval_ms,
            "samples": [_telemetry_to_dict(item) for item in report.telemetry_samples],
        },
        "warnings": [_warning_to_dict(item) for item in report.warnings],
        "errors": list(report.errors),
    }
    return json.loads(json.dumps(document, sort_keys=True, allow_nan=False))


def dumps_report(report: BenchmarkReport, *, indent: int | None = 2) -> str:
    """Serialize a report to deterministic JSON text."""
    document = report_to_dict(report)
    text = json.dumps(document, sort_keys=True, indent=indent, allow_nan=False)
    return text if text.endswith("\n") else text + "\n"


def validate_report_document(document: Mapping[str, Any]) -> None:
    """Validate a decoded report document for schema 1.0 structural rules."""
    schema_name = _require_str(document.get("schema_name"), "schema_name")
    if schema_name != REPORT_SCHEMA_NAME:
        raise ReportValidationError(
            f"unsupported schema_name {schema_name!r}; expected {REPORT_SCHEMA_NAME!r}"
        )
    schema_version = _require_str(document.get("schema_version"), "schema_version")
    if schema_version not in _SUPPORTED_SCHEMA_VERSIONS:
        raise ReportValidationError(
            f"unsupported schema_version {schema_version!r}; "
            f"supported={sorted(_SUPPORTED_SCHEMA_VERSIONS)}"
        )
    _require_str(document.get("report_id"), "report_id")
    _parse_datetime(document.get("created_at_utc"), "created_at_utc")
    try:
        RunStatus(document.get("status"))
    except ValueError as exc:
        raise ReportValidationError(f"invalid status: {document.get('status')!r}") from exc

    config = _require_mapping(document.get("config"), "config")
    _require_str(config.get("workload_id"), "config.workload_id")
    try:
        BackendKind(config.get("backend"))
        TimingMethod(config.get("timing_method"))
    except ValueError as exc:
        raise ReportValidationError(f"invalid config enum: {exc}") from exc
    _require_str(config.get("device"), "config.device")
    for key in (
        "batch_size",
        "warmup_iterations",
        "measurement_iterations",
        "concurrency",
        "seed",
    ):
        _require_int(config.get(key), f"config.{key}")
    _require_bool(config.get("telemetry_enabled"), "config.telemetry_enabled")
    if config.get("timeout_seconds") is not None:
        timeout = _require_float(config.get("timeout_seconds"), "config.timeout_seconds")
        if timeout <= 0:
            raise ReportValidationError("config.timeout_seconds must be > 0 when present")

    workload = _require_mapping(document.get("workload"), "workload")
    _require_str(workload.get("workload_id"), "workload.workload_id")
    _require_str(workload.get("workload_version"), "workload.workload_version")
    _require_mapping(document.get("environment"), "environment")
    fingerprint = _require_mapping(document.get("fingerprint"), "fingerprint")
    _require_str(fingerprint.get("schema_version"), "fingerprint.schema_version")
    _require_mapping(document.get("latency"), "latency")
    _require_mapping(document.get("throughput"), "throughput")
    accounting = _require_mapping(document.get("accounting"), "accounting")
    offered = _require_int(accounting.get("offered"), "accounting.offered")
    completed = _require_int(accounting.get("completed"), "accounting.completed")
    failed = _require_int(accounting.get("failed"), "accounting.failed")
    timed_out = _require_int(accounting.get("timed_out"), "accounting.timed_out")
    cancelled = _require_int(accounting.get("cancelled"), "accounting.cancelled")
    if offered != completed + failed + timed_out + cancelled:
        raise ReportValidationError(
            "accounting invariant violated: offered != completed+failed+timed_out+cancelled"
        )
    if not isinstance(document.get("outcomes"), list):
        raise ReportValidationError("outcomes must be an array")
    if not isinstance(document.get("samples"), list):
        raise ReportValidationError("samples must be an array")
    telemetry = _require_mapping(document.get("telemetry"), "telemetry")
    if not isinstance(telemetry.get("samples"), list):
        raise ReportValidationError("telemetry.samples must be an array")
    if not isinstance(document.get("warnings"), list):
        raise ReportValidationError("warnings must be an array")
    if not isinstance(document.get("errors"), list):
        raise ReportValidationError("errors must be an array")
    if document.get("measurement_window_seconds") is not None:
        _require_float(document.get("measurement_window_seconds"), "measurement_window_seconds")


def _config_from_dict(data: Mapping[str, Any]) -> BenchmarkConfig:
    metadata_raw = data.get("metadata") or {}
    if not isinstance(metadata_raw, Mapping):
        raise ReportValidationError("config.metadata must be an object")
    return BenchmarkConfig(
        workload_id=_require_str(data.get("workload_id"), "config.workload_id"),
        backend=BackendKind(data["backend"]),
        device=_require_str(data.get("device"), "config.device"),
        batch_size=_require_int(data.get("batch_size"), "config.batch_size"),
        warmup_iterations=_require_int(data.get("warmup_iterations"), "config.warmup_iterations"),
        measurement_iterations=_require_int(
            data.get("measurement_iterations"), "config.measurement_iterations"
        ),
        concurrency=_require_int(data.get("concurrency"), "config.concurrency"),
        precision=_optional_str(data.get("precision"), "config.precision"),
        seed=_require_int(data.get("seed"), "config.seed"),
        telemetry_enabled=_require_bool(data.get("telemetry_enabled"), "config.telemetry_enabled"),
        telemetry_interval_ms=_optional_int(
            data.get("telemetry_interval_ms"), "config.telemetry_interval_ms"
        ),
        timeout_seconds=_optional_float(data.get("timeout_seconds"), "config.timeout_seconds"),
        straggler_grace_seconds=_optional_float(
            data.get("straggler_grace_seconds"), "config.straggler_grace_seconds"
        ),
        timing_method=TimingMethod(data["timing_method"]),
        metadata={str(k): str(v) for k, v in metadata_raw.items()},
    )


def _workload_from_dict(data: Mapping[str, Any]) -> WorkloadSpec:
    parameters_raw = data.get("parameters") or {}
    if not isinstance(parameters_raw, Mapping):
        raise ReportValidationError("workload.parameters must be an object")
    return WorkloadSpec(
        workload_id=_require_str(data.get("workload_id"), "workload.workload_id"),
        display_name=_require_str(data.get("display_name"), "workload.display_name"),
        workload_version=_require_str(data.get("workload_version"), "workload.workload_version"),
        input_shape=data.get("input_shape"),
        batch_size=_require_int(data.get("batch_size"), "workload.batch_size"),
        precision=_optional_str(data.get("precision"), "workload.precision"),
        seed=_require_int(data.get("seed"), "workload.seed"),
        model_fingerprint=_optional_str(
            data.get("model_fingerprint"), "workload.model_fingerprint"
        ),
        parameters=dict(parameters_raw),
    )


def _fingerprint_from_dict(data: Mapping[str, Any]) -> CompatibilityFingerprint:
    parameters_raw = data.get("workload_parameters") or {}
    if not isinstance(parameters_raw, Mapping):
        raise ReportValidationError("fingerprint.workload_parameters must be an object")
    return CompatibilityFingerprint(
        schema_version=_require_str(data.get("schema_version"), "fingerprint.schema_version"),
        workload_id=_require_str(data.get("workload_id"), "fingerprint.workload_id"),
        workload_version=_require_str(data.get("workload_version"), "fingerprint.workload_version"),
        model_fingerprint=_optional_str(
            data.get("model_fingerprint"), "fingerprint.model_fingerprint"
        ),
        workload_parameters=dict(parameters_raw),
        backend=BackendKind(data["backend"]),
        device_class=DeviceClass(data["device_class"]),
        device=_require_str(data.get("device"), "fingerprint.device"),
        precision=_optional_str(data.get("precision"), "fingerprint.precision"),
        batch_size=_require_int(data.get("batch_size"), "fingerprint.batch_size"),
        seed=_require_int(data.get("seed"), "fingerprint.seed"),
        concurrency=_require_int(data.get("concurrency"), "fingerprint.concurrency"),
        input_shape=data.get("input_shape"),
        timing_method=TimingMethod(data["timing_method"]),
        percentile_method=_require_str(
            data.get("percentile_method"), "fingerprint.percentile_method"
        ),
        warmup_iterations=_require_int(
            data.get("warmup_iterations"), "fingerprint.warmup_iterations"
        ),
        measurement_iterations=_require_int(
            data.get("measurement_iterations"), "fingerprint.measurement_iterations"
        ),
        telemetry_enabled=_require_bool(
            data.get("telemetry_enabled"), "fingerprint.telemetry_enabled"
        ),
        telemetry_interval_ms=_optional_int(
            data.get("telemetry_interval_ms"), "fingerprint.telemetry_interval_ms"
        ),
        framework_name=_optional_str(data.get("framework_name"), "fingerprint.framework_name"),
        framework_major=_optional_int(data.get("framework_major"), "fingerprint.framework_major"),
        gpu_name=_optional_str(data.get("gpu_name"), "fingerprint.gpu_name"),
        gpu_uuid=_optional_str(data.get("gpu_uuid"), "fingerprint.gpu_uuid"),
        memory_total_bytes=_optional_int(
            data.get("memory_total_bytes"), "fingerprint.memory_total_bytes"
        ),
    )


def _latency_from_dict(data: Mapping[str, Any]) -> LatencySummary:
    return LatencySummary(
        sample_count=_require_int(data.get("sample_count"), "latency.sample_count"),
        availability=MetricAvailability(data["availability"]),
        percentile_method=_require_str(data.get("percentile_method"), "latency.percentile_method"),
        stddev_definition=_require_str(data.get("stddev_definition"), "latency.stddev_definition"),
        unavailable_reason=_optional_str(
            data.get("unavailable_reason"), "latency.unavailable_reason"
        ),
        min_ms=_optional_float(data.get("min_ms"), "latency.min_ms"),
        mean_ms=_optional_float(data.get("mean_ms"), "latency.mean_ms"),
        median_ms=_optional_float(data.get("median_ms"), "latency.median_ms"),
        p50_ms=_optional_float(data.get("p50_ms"), "latency.p50_ms"),
        p95_ms=_optional_float(data.get("p95_ms"), "latency.p95_ms"),
        p99_ms=_optional_float(data.get("p99_ms"), "latency.p99_ms"),
        max_ms=_optional_float(data.get("max_ms"), "latency.max_ms"),
        stddev_ms=_optional_float(data.get("stddev_ms"), "latency.stddev_ms"),
    )


def _throughput_from_dict(data: Mapping[str, Any]) -> ThroughputSummary:
    return ThroughputSummary(
        completed_requests=_require_int(
            data.get("completed_requests"), "throughput.completed_requests"
        ),
        completed_items=_require_int(data.get("completed_items"), "throughput.completed_items"),
        measurement_window_seconds=_optional_float(
            data.get("measurement_window_seconds"), "throughput.measurement_window_seconds"
        ),
        requests_per_second=_optional_float(
            data.get("requests_per_second"), "throughput.requests_per_second"
        ),
        items_per_second=_optional_float(
            data.get("items_per_second"), "throughput.items_per_second"
        ),
        availability=MetricAvailability(data["availability"]),
        unavailable_reason=_optional_str(
            data.get("unavailable_reason"), "throughput.unavailable_reason"
        ),
    )


def _accounting_from_dict(data: Mapping[str, Any]) -> RequestAccounting:
    return RequestAccounting(
        offered=_require_int(data.get("offered"), "accounting.offered"),
        started=_require_int(data.get("started"), "accounting.started"),
        completed=_require_int(data.get("completed"), "accounting.completed"),
        failed=_require_int(data.get("failed"), "accounting.failed"),
        timed_out=_require_int(data.get("timed_out"), "accounting.timed_out"),
        cancelled=_require_int(data.get("cancelled"), "accounting.cancelled"),
        rejected=_require_int(data.get("rejected", 0), "accounting.rejected"),
    )


def _outcome_from_dict(data: Mapping[str, Any]) -> RequestOutcome:
    return RequestOutcome(
        request_id=_require_str(data.get("request_id"), "outcome.request_id"),
        status=RequestTerminalStatus(data["status"]),
        submitted_at_ns=_require_int(data.get("submitted_at_ns"), "outcome.submitted_at_ns"),
        started_at_ns=_optional_int(data.get("started_at_ns"), "outcome.started_at_ns"),
        completed_at_ns=_optional_int(data.get("completed_at_ns"), "outcome.completed_at_ns"),
        queue_wait_ms=_optional_float(data.get("queue_wait_ms"), "outcome.queue_wait_ms"),
        execution_wall_ms=_optional_float(
            data.get("execution_wall_ms"), "outcome.execution_wall_ms"
        ),
        error_type=_optional_str(data.get("error_type"), "outcome.error_type"),
    )


def _sample_from_dict(data: Mapping[str, Any]) -> LatencySample:
    return LatencySample(
        duration_ms=_require_float(data.get("duration_ms"), "sample.duration_ms"),
        timing_method=TimingMethod(data["timing_method"]),
        request_id=_optional_str(data.get("request_id"), "sample.request_id"),
    )


def _telemetry_from_dict(data: Mapping[str, Any]) -> TelemetrySample:
    return TelemetrySample(
        timestamp_utc=_parse_datetime(data.get("timestamp_utc"), "telemetry.timestamp_utc"),
        elapsed_ms=_require_float(data.get("elapsed_ms"), "telemetry.elapsed_ms"),
        provider=_require_str(data.get("provider"), "telemetry.provider"),
        availability=MetricAvailability(data["availability"]),
        gpu_utilization_percent=_optional_float(
            data.get("gpu_utilization_percent"), "telemetry.gpu_utilization_percent"
        ),
        memory_used_bytes=_optional_int(
            data.get("memory_used_bytes"), "telemetry.memory_used_bytes"
        ),
        memory_total_bytes=_optional_int(
            data.get("memory_total_bytes"), "telemetry.memory_total_bytes"
        ),
        temperature_c=_optional_float(data.get("temperature_c"), "telemetry.temperature_c"),
        power_watts=_optional_float(data.get("power_watts"), "telemetry.power_watts"),
        device_name=_optional_str(data.get("device_name"), "telemetry.device_name"),
        device_uuid=_optional_str(data.get("device_uuid"), "telemetry.device_uuid"),
        unavailable_reason=_optional_str(
            data.get("unavailable_reason"), "telemetry.unavailable_reason"
        ),
    )


def report_from_dict(document: Mapping[str, Any]) -> BenchmarkReport:
    """Validate and decode a report document into :class:`BenchmarkReport`."""
    validate_report_document(document)
    config = _config_from_dict(_require_mapping(document.get("config"), "config"))
    workload = _workload_from_dict(_require_mapping(document.get("workload"), "workload"))
    try:
        environment = environment_from_mapping(
            _require_mapping(document.get("environment"), "environment")
        )
    except (TypeError, KeyError, ValueError) as exc:
        raise ReportValidationError(f"invalid environment block: {exc}") from exc
    fingerprint = _fingerprint_from_dict(
        _require_mapping(document.get("fingerprint"), "fingerprint")
    )
    telemetry = _require_mapping(document.get("telemetry"), "telemetry")
    warnings_raw = document.get("warnings") or []
    errors_raw = document.get("errors") or []
    outcomes_raw = document.get("outcomes") or []
    samples_raw = document.get("samples") or []
    telemetry_samples_raw = telemetry.get("samples") or []
    methodology = document.get("methodology")
    if isinstance(methodology, Mapping):
        percentile_method = methodology.get("percentile_method", PERCENTILE_METHOD_V1)
        stddev_definition = methodology.get("stddev_definition", STDDEV_DEFINITION_V1)
    else:
        percentile_method = document.get("percentile_method", PERCENTILE_METHOD_V1)
        stddev_definition = document.get("stddev_definition", STDDEV_DEFINITION_V1)
    return BenchmarkReport(
        schema_name=_require_str(document.get("schema_name"), "schema_name"),
        schema_version=_require_str(document.get("schema_version"), "schema_version"),
        report_id=_require_str(document.get("report_id"), "report_id"),
        created_at_utc=_parse_datetime(document.get("created_at_utc"), "created_at_utc"),
        status=RunStatus(document["status"]),
        config=config,
        workload=workload,
        environment=environment,
        fingerprint=fingerprint,
        timing_method=TimingMethod(document["timing_method"]),
        percentile_method=_require_str(percentile_method, "percentile_method"),
        stddev_definition=_require_str(stddev_definition, "stddev_definition"),
        latency=_latency_from_dict(_require_mapping(document.get("latency"), "latency")),
        throughput=_throughput_from_dict(
            _require_mapping(document.get("throughput"), "throughput")
        ),
        accounting=_accounting_from_dict(
            _require_mapping(document.get("accounting"), "accounting")
        ),
        measurement_window_seconds=_optional_float(
            document.get("measurement_window_seconds"), "measurement_window_seconds"
        ),
        outcomes=tuple(_outcome_from_dict(item) for item in outcomes_raw),
        samples=tuple(_sample_from_dict(item) for item in samples_raw),
        telemetry_samples=tuple(_telemetry_from_dict(item) for item in telemetry_samples_raw),
        telemetry_interval_ms=_optional_int(telemetry.get("interval_ms"), "telemetry.interval_ms"),
        telemetry_provider=_optional_str(telemetry.get("provider"), "telemetry.provider"),
        warnings=tuple(
            BenchmarkWarning(code=item["code"], message=item["message"]) for item in warnings_raw
        ),
        errors=tuple(str(item) for item in errors_raw),
    )


def loads_report(text: str) -> BenchmarkReport:
    """Parse and validate a JSON report string."""
    try:
        document = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ReportValidationError(f"invalid JSON: {exc}") from exc
    if not isinstance(document, Mapping):
        raise ReportValidationError("report JSON root must be an object")
    return report_from_dict(document)


def load_report(path: str | os.PathLike[str]) -> BenchmarkReport:
    """Load and validate a JSON report from disk."""
    return loads_report(Path(path).read_text(encoding="utf-8"))


def atomic_write_text(path: str | os.PathLike[str], text: str) -> None:
    """Write ``text`` via temp file + ``os.replace`` (FR-21)."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=str(destination.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, destination)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def write_report_json(path: str | os.PathLike[str], report: BenchmarkReport) -> None:
    """Validate then atomically write the canonical JSON report."""
    document = report_to_dict(report)
    validate_report_document(document)
    atomic_write_text(path, dumps_report(report))


def report_to_csv_rows(
    report: BenchmarkReport,
    *,
    mode: CsvExportMode = "summary",
) -> list[dict[str, str]]:
    """Flatten a report into CSV rows (summary or per-sample)."""
    if mode == "summary":
        latency = report.latency
        throughput = report.throughput
        return [
            {
                "schema_version": report.schema_version,
                "report_id": report.report_id,
                "status": report.status.value,
                "workload_id": report.workload.workload_id,
                "workload_version": report.workload.workload_version,
                "backend": report.config.backend.value,
                "device": report.config.device,
                "batch_size": str(report.config.batch_size),
                "concurrency": str(report.config.concurrency),
                "timing_method": report.timing_method.value,
                "offered": str(report.accounting.offered),
                "completed": str(report.accounting.completed),
                "failed": str(report.accounting.failed),
                "timed_out": str(report.accounting.timed_out),
                "cancelled": str(report.accounting.cancelled),
                "latency_availability": latency.availability.value,
                "p50_ms": "" if latency.p50_ms is None else repr(latency.p50_ms),
                "p95_ms": "" if latency.p95_ms is None else repr(latency.p95_ms),
                "p99_ms": "" if latency.p99_ms is None else repr(latency.p99_ms),
                "mean_ms": "" if latency.mean_ms is None else repr(latency.mean_ms),
                "throughput_availability": throughput.availability.value,
                "requests_per_second": (
                    ""
                    if throughput.requests_per_second is None
                    else repr(throughput.requests_per_second)
                ),
                "measurement_window_seconds": (
                    ""
                    if report.measurement_window_seconds is None
                    else repr(report.measurement_window_seconds)
                ),
            }
        ]
    if mode == "samples":
        rows: list[dict[str, str]] = []
        for sample in report.samples:
            rows.append(
                {
                    "schema_version": report.schema_version,
                    "report_id": report.report_id,
                    "request_id": sample.request_id or "",
                    "timing_method": sample.timing_method.value,
                    "duration_ms": repr(sample.duration_ms),
                }
            )
        return rows
    raise ReportValidationError(f"unsupported CSV export mode: {mode!r}")


def dumps_report_csv(report: BenchmarkReport, *, mode: CsvExportMode = "summary") -> str:
    """Serialize CSV text for the selected export mode."""
    rows = report_to_csv_rows(report, mode=mode)
    if not rows:
        # Still emit a header for samples mode with zero samples.
        fieldnames = [
            "schema_version",
            "report_id",
            "request_id",
            "timing_method",
            "duration_ms",
        ]
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        return buffer.getvalue()
    fieldnames = list(rows[0].keys())
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def write_report_csv(
    path: str | os.PathLike[str],
    report: BenchmarkReport,
    *,
    mode: CsvExportMode = "summary",
) -> None:
    """Atomically write a CSV export."""
    atomic_write_text(path, dumps_report_csv(report, mode=mode))
