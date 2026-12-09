"""Latency and throughput aggregation (methodology §§4–6).

Pure functions; no I/O, no hardware, no sleeping.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence

from inference_bench.domain import (
    BenchmarkWarning,
    LatencySummary,
    MetricAvailability,
    ThroughputSummary,
    unavailable_latency_summary,
)

_NS_PER_MS = 1_000_000.0

LATENCY_NO_SAMPLES = "latency_no_samples"
LATENCY_SINGLE_SAMPLE = "latency_single_sample"
LATENCY_SMALL_SAMPLE_SET = "latency_small_sample_set"
LATENCY_LIMITED_TAIL_PRECISION = "latency_limited_tail_precision"

_WARNING_TEXT: dict[str, str] = {
    LATENCY_NO_SAMPLES: "No measured latency samples.",
    LATENCY_SINGLE_SAMPLE: "Distribution percentiles are not meaningful with a single sample.",
    LATENCY_SMALL_SAMPLE_SET: (
        "Prefer >= 10 measured samples for rough distribution claims; "
        ">= 30 recommended for p95/p99 discussion."
    ),
    LATENCY_LIMITED_TAIL_PRECISION: (
        "Tail percentiles (p95/p99) have limited precision with fewer than 30 samples."
    ),
}


def ns_to_ms(duration_ns: int) -> float:
    """Convert a nanosecond duration to milliseconds."""
    return duration_ns / _NS_PER_MS


def is_valid_duration_ms(value: float) -> bool:
    """Return True when value is a finite, non-negative millisecond duration."""
    return math.isfinite(value) and value >= 0.0


def reliability_warnings(sample_count: int) -> tuple[BenchmarkWarning, ...]:
    """Mandatory statistical reliability warnings (methodology §4.5)."""
    if sample_count <= 0:
        return (
            BenchmarkWarning(
                code=LATENCY_NO_SAMPLES,
                message=_WARNING_TEXT[LATENCY_NO_SAMPLES],
            ),
        )
    if sample_count == 1:
        return (
            BenchmarkWarning(
                code=LATENCY_SINGLE_SAMPLE,
                message=_WARNING_TEXT[LATENCY_SINGLE_SAMPLE],
            ),
        )
    if sample_count < 10:
        return (
            BenchmarkWarning(
                code=LATENCY_SMALL_SAMPLE_SET,
                message=_WARNING_TEXT[LATENCY_SMALL_SAMPLE_SET],
            ),
        )
    if sample_count < 30:
        return (
            BenchmarkWarning(
                code=LATENCY_LIMITED_TAIL_PRECISION,
                message=_WARNING_TEXT[LATENCY_LIMITED_TAIL_PRECISION],
            ),
        )
    return ()


def summarize_latency(
    durations_ms: Sequence[float],
) -> tuple[LatencySummary, tuple[BenchmarkWarning, ...]]:
    """Build a latency summary from valid completed sample durations (milliseconds).

    Callers MUST pass only valid finite non-negative durations. Invalid values are
    rejected rather than coerced to zero.
    """
    samples = list(durations_ms)
    for value in samples:
        if not is_valid_duration_ms(value):
            msg = f"invalid latency sample duration_ms={value!r}; refusing to aggregate"
            raise ValueError(msg)

    warnings = reliability_warnings(len(samples))
    n = len(samples)
    if n == 0:
        return unavailable_latency_summary(sample_count=0, reason="no_measured_samples"), warnings

    if n == 1:
        # methodology §4.3: short-circuit; do not call statistics.quantiles
        x = float(samples[0])
        return (
            LatencySummary(
                sample_count=1,
                availability=MetricAvailability.AVAILABLE,
                min_ms=x,
                mean_ms=x,
                median_ms=x,
                p50_ms=x,
                p95_ms=x,
                p99_ms=x,
                max_ms=x,
                stddev_ms=0.0,
            ),
            warnings,
        )

    mean = statistics.fmean(samples)
    quantiles = statistics.quantiles(samples, n=100, method="inclusive")
    p50 = float(quantiles[49])
    p95 = float(quantiles[94])
    p99 = float(quantiles[98])
    return (
        LatencySummary(
            sample_count=n,
            availability=MetricAvailability.AVAILABLE,
            min_ms=float(min(samples)),
            mean_ms=float(mean),
            median_ms=p50,
            p50_ms=p50,
            p95_ms=p95,
            p99_ms=p99,
            max_ms=float(max(samples)),
            stddev_ms=float(statistics.pstdev(samples)),
        ),
        warnings,
    )


def summarize_throughput(
    *,
    completed_requests: int,
    batch_size: int,
    measurement_window_seconds: float | None,
) -> ThroughputSummary:
    """Compute throughput from completed work and the measurement window (§6).

    Never derives rates from mean latency.
    """
    if completed_requests < 0:
        raise ValueError("completed_requests must be >= 0")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    completed_items = completed_requests * batch_size

    if measurement_window_seconds is None or not math.isfinite(measurement_window_seconds):
        return ThroughputSummary(
            completed_requests=completed_requests,
            completed_items=completed_items,
            measurement_window_seconds=None,
            requests_per_second=None,
            items_per_second=None,
            availability=MetricAvailability.UNAVAILABLE,
            unavailable_reason="invalid_measurement_window",
        )

    window = float(measurement_window_seconds)
    if window <= 0.0:
        return ThroughputSummary(
            completed_requests=completed_requests,
            completed_items=completed_items,
            measurement_window_seconds=window,
            requests_per_second=None,
            items_per_second=None,
            availability=MetricAvailability.UNAVAILABLE,
            unavailable_reason="invalid_measurement_window",
        )

    return ThroughputSummary(
        completed_requests=completed_requests,
        completed_items=completed_items,
        measurement_window_seconds=window,
        requests_per_second=completed_requests / window,
        items_per_second=completed_items / window,
        availability=MetricAvailability.AVAILABLE,
    )
