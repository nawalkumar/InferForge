"""Benchmark report comparison and compatibility checks (M07 / DEC-M01-22/23)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from inference_bench.domain import (
    BenchmarkReport,
    CompatibilityFingerprint,
    JsonValue,
    MetricAvailability,
    normalize_json_value,
)
from inference_bench.errors import IncompatibleReportsError, ReportValidationError
from inference_bench.reporting import load_report, loads_report, report_from_dict


@dataclass(frozen=True, slots=True, kw_only=True)
class FieldDifference:
    """One fingerprint field that differs between two reports."""

    field: str
    left: JsonValue
    right: JsonValue


@dataclass(frozen=True, slots=True, kw_only=True)
class MetricDelta:
    """Numeric comparison for a metric present on a compatible (or forced) pair."""

    field: str
    left: float | None
    right: float | None
    absolute_delta: float | None
    ratio: float | None


@dataclass(frozen=True, slots=True, kw_only=True)
class ComparisonResult:
    """Structured comparison outcome."""

    compatible: bool
    forced: bool
    fingerprint_differences: tuple[FieldDifference, ...]
    metric_deltas: tuple[MetricDelta, ...]
    warnings: tuple[str, ...] = ()


_FINGERPRINT_FIELDS: tuple[str, ...] = (
    "schema_version",
    "workload_id",
    "workload_version",
    "model_fingerprint",
    "workload_parameters",
    "backend",
    "device_class",
    "device",
    "precision",
    "batch_size",
    "seed",
    "concurrency",
    "input_shape",
    "timing_method",
    "percentile_method",
    "warmup_iterations",
    "measurement_iterations",
    "telemetry_enabled",
    "telemetry_interval_ms",
    "framework_name",
    "framework_major",
    "gpu_name",
    "gpu_uuid",
    "memory_total_bytes",
)


def _fingerprint_value(fingerprint: CompatibilityFingerprint, field: str) -> JsonValue:
    value = getattr(fingerprint, field)
    if hasattr(value, "value"):
        return value.value  # StrEnum
    if field in {"workload_parameters", "input_shape"}:
        return normalize_json_value(value)  # type: ignore[arg-type]
    return value


def diff_fingerprints(
    left: CompatibilityFingerprint,
    right: CompatibilityFingerprint,
) -> tuple[FieldDifference, ...]:
    """Return field-level differences for methodology §10 fingerprint fields."""
    differences: list[FieldDifference] = []
    for field in _FINGERPRINT_FIELDS:
        # When both telemetry disabled, interval is not compared (methodology §12).
        if field == "telemetry_interval_ms":
            if (not left.telemetry_enabled) and (not right.telemetry_enabled):
                continue
        left_value = _fingerprint_value(left, field)
        right_value = _fingerprint_value(right, field)
        if left_value != right_value:
            differences.append(FieldDifference(field=field, left=left_value, right=right_value))

    # Framework asymmetry: if only one side records a framework used for the run.
    left_has_fw = left.framework_name is not None
    right_has_fw = right.framework_name is not None
    if left_has_fw != right_has_fw:
        # Already covered by framework_name inequality unless both names somehow match.
        if left.framework_name == right.framework_name:
            differences.append(
                FieldDifference(
                    field="framework_name",
                    left=left.framework_name,
                    right=right.framework_name,
                )
            )
    return tuple(differences)


def _metric_delta(field: str, left: float | None, right: float | None) -> MetricDelta:
    if left is None or right is None:
        return MetricDelta(
            field=field,
            left=left,
            right=right,
            absolute_delta=None,
            ratio=None,
        )
    absolute = right - left
    ratio = (right / left) if left != 0.0 else None
    return MetricDelta(
        field=field,
        left=left,
        right=right,
        absolute_delta=absolute,
        ratio=ratio,
    )


def _compare_metrics(left: BenchmarkReport, right: BenchmarkReport) -> tuple[MetricDelta, ...]:
    deltas: list[MetricDelta] = []
    # Latency percentiles only when both available.
    if (
        left.latency.availability is MetricAvailability.AVAILABLE
        or right.latency.availability is MetricAvailability.AVAILABLE
    ):
        for name in ("p50_ms", "p95_ms", "p99_ms", "mean_ms", "min_ms", "max_ms", "stddev_ms"):
            deltas.append(
                _metric_delta(
                    f"latency.{name}",
                    getattr(left.latency, name),
                    getattr(right.latency, name),
                )
            )
    if (
        left.throughput.availability is MetricAvailability.AVAILABLE
        or right.throughput.availability is MetricAvailability.AVAILABLE
    ):
        deltas.append(
            _metric_delta(
                "throughput.requests_per_second",
                left.throughput.requests_per_second,
                right.throughput.requests_per_second,
            )
        )
        deltas.append(
            _metric_delta(
                "throughput.items_per_second",
                left.throughput.items_per_second,
                right.throughput.items_per_second,
            )
        )
    deltas.append(
        _metric_delta(
            "accounting.completed",
            float(left.accounting.completed),
            float(right.accounting.completed),
        )
    )
    deltas.append(
        _metric_delta(
            "measurement_window_seconds",
            left.measurement_window_seconds,
            right.measurement_window_seconds,
        )
    )
    return tuple(deltas)


def compare_reports(
    left: BenchmarkReport,
    right: BenchmarkReport,
    *,
    force: bool = False,
) -> ComparisonResult:
    """Compare two validated reports.

    Default behaviour refuses incompatible fingerprints (DEC-M01-22).
    ``force=True`` proceeds while still listing every difference (FR-23).
    """
    if left.schema_version != right.schema_version:
        differences = (
            FieldDifference(
                field="schema_version",
                left=left.schema_version,
                right=right.schema_version,
            ),
        )
        if not force:
            raise IncompatibleReportsError(
                "schema versions differ; default comparison refused",
                differences=differences,
            )
        return ComparisonResult(
            compatible=False,
            forced=True,
            fingerprint_differences=differences,
            metric_deltas=_compare_metrics(left, right),
            warnings=(
                "Forced comparison across differing schema versions; "
                "results are not equivalent configurations.",
            ),
        )

    differences = diff_fingerprints(left.fingerprint, right.fingerprint)
    compatible = len(differences) == 0
    if not compatible and not force:
        raise IncompatibleReportsError(
            "compatibility fingerprint mismatch; default comparison refused",
            differences=differences,
        )

    warnings: list[str] = []
    if not compatible and force:
        warnings.append(
            "Forced comparison of incompatible reports; results are not equivalent configurations."
        )

    return ComparisonResult(
        compatible=compatible,
        forced=bool(force and not compatible),
        fingerprint_differences=differences,
        metric_deltas=_compare_metrics(left, right),
        warnings=tuple(warnings),
    )


def compare_report_paths(
    left_path: str,
    right_path: str,
    *,
    force: bool = False,
) -> ComparisonResult:
    """Load reports from disk and compare them."""
    return compare_reports(load_report(left_path), load_report(right_path), force=force)


def compare_report_texts(
    left_text: str,
    right_text: str,
    *,
    force: bool = False,
) -> ComparisonResult:
    """Parse report JSON texts and compare them."""
    return compare_reports(loads_report(left_text), loads_report(right_text), force=force)


def comparison_result_to_dict(result: ComparisonResult) -> dict[str, Any]:
    """JSON-friendly encoding of a comparison result (library helper; no CLI)."""
    return {
        "compatible": result.compatible,
        "forced": result.forced,
        "fingerprint_differences": [
            {"field": item.field, "left": item.left, "right": item.right}
            for item in result.fingerprint_differences
        ],
        "metric_deltas": [
            {
                "field": item.field,
                "left": item.left,
                "right": item.right,
                "absolute_delta": item.absolute_delta,
                "ratio": item.ratio,
            }
            for item in result.metric_deltas
        ],
        "warnings": list(result.warnings),
    }


def ensure_report(value: BenchmarkReport | dict[str, Any] | str) -> BenchmarkReport:
    """Normalize supported report inputs to :class:`BenchmarkReport`."""
    if isinstance(value, BenchmarkReport):
        return value
    if isinstance(value, str):
        return loads_report(value)
    if isinstance(value, dict):
        return report_from_dict(value)
    raise ReportValidationError(f"unsupported report input type: {type(value).__name__}")
