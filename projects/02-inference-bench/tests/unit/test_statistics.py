"""Unit tests for methodology §§4–6 statistical aggregation (AC-FR-03/04)."""

from __future__ import annotations

import math
import statistics

import pytest

from inference_bench.domain import MetricAvailability
from inference_bench.statistics import (
    LATENCY_LIMITED_TAIL_PRECISION,
    LATENCY_NO_SAMPLES,
    LATENCY_SINGLE_SAMPLE,
    LATENCY_SMALL_SAMPLE_SET,
    is_valid_duration_ms,
    ns_to_ms,
    reliability_warnings,
    summarize_latency,
    summarize_throughput,
)


def test_ns_to_ms_conversion():
    assert ns_to_ms(1_000_000) == 1.0
    assert ns_to_ms(0) == 0.0
    assert ns_to_ms(2_500_000) == 2.5


def test_is_valid_duration_rejects_invalid():
    assert is_valid_duration_ms(0.0)
    assert is_valid_duration_ms(1.5)
    assert not is_valid_duration_ms(-0.1)
    assert not is_valid_duration_ms(float("nan"))
    assert not is_valid_duration_ms(float("inf"))
    assert not is_valid_duration_ms(float("-inf"))


def test_zero_samples_unavailable_and_warning():
    summary, warnings = summarize_latency([])
    assert summary.availability is MetricAvailability.UNAVAILABLE
    assert summary.sample_count == 0
    assert summary.p50_ms is None
    assert summary.mean_ms is None
    assert len(warnings) == 1
    assert warnings[0].code == LATENCY_NO_SAMPLES


def test_single_sample_short_circuit():
    summary, warnings = summarize_latency([10.0])
    assert summary.availability is MetricAvailability.AVAILABLE
    assert summary.sample_count == 1
    assert summary.min_ms == summary.max_ms == summary.mean_ms == 10.0
    assert summary.p50_ms == summary.p95_ms == summary.p99_ms == 10.0
    assert summary.median_ms == 10.0
    assert summary.stddev_ms == 0.0
    assert warnings[0].code == LATENCY_SINGLE_SAMPLE


def test_percentiles_match_stdlib_oracle():
    data = [float(x) for x in range(1, 31)]  # 30 samples
    summary, warnings = summarize_latency(data)
    assert warnings == ()
    oracle = statistics.quantiles(data, n=100, method="inclusive")
    assert summary.p50_ms == pytest.approx(oracle[49])
    assert summary.p95_ms == pytest.approx(oracle[94])
    assert summary.p99_ms == pytest.approx(oracle[98])
    assert summary.median_ms == summary.p50_ms
    assert summary.mean_ms == pytest.approx(statistics.fmean(data))
    assert summary.min_ms == 1.0
    assert summary.max_ms == 30.0
    assert summary.stddev_ms == pytest.approx(statistics.pstdev(data))
    assert summary.percentile_method == "stdlib_statistics_quantiles_inclusive_v1"
    assert summary.stddev_definition == "population_pstdev"


def test_population_pstdev_not_sample_stdev():
    data = [1.0, 2.0, 3.0, 4.0]
    summary, _ = summarize_latency(data)
    assert summary.stddev_ms == pytest.approx(statistics.pstdev(data))
    assert summary.stddev_ms != pytest.approx(statistics.stdev(data))


def test_small_sample_warning_2_through_9():
    for n in range(2, 10):
        _, warnings = summarize_latency([float(i) for i in range(n)])
        assert warnings[0].code == LATENCY_SMALL_SAMPLE_SET


def test_limited_tail_warning_10_through_29():
    for n in (10, 15, 29):
        _, warnings = summarize_latency([float(i + 1) for i in range(n)])
        assert warnings[0].code == LATENCY_LIMITED_TAIL_PRECISION


def test_reliability_warnings_helper_thresholds():
    assert reliability_warnings(0)[0].code == LATENCY_NO_SAMPLES
    assert reliability_warnings(1)[0].code == LATENCY_SINGLE_SAMPLE
    assert reliability_warnings(5)[0].code == LATENCY_SMALL_SAMPLE_SET
    assert reliability_warnings(20)[0].code == LATENCY_LIMITED_TAIL_PRECISION
    assert reliability_warnings(30) == ()


def test_summarize_latency_rejects_nan():
    with pytest.raises(ValueError, match="invalid latency"):
        summarize_latency([1.0, float("nan")])


def test_summarize_latency_rejects_negative():
    with pytest.raises(ValueError, match="invalid latency"):
        summarize_latency([-1.0])


def test_summarize_latency_rejects_infinity():
    with pytest.raises(ValueError, match="invalid latency"):
        summarize_latency([float("inf")])


def test_throughput_uses_measurement_window_not_mean_latency():
    # Mean latency would be 100ms → 10 req/s if misused; window is 2s with 4 completes → 2 req/s.
    summary = summarize_throughput(
        completed_requests=4,
        batch_size=8,
        measurement_window_seconds=2.0,
    )
    assert summary.availability is MetricAvailability.AVAILABLE
    assert summary.requests_per_second == pytest.approx(2.0)
    assert summary.items_per_second == pytest.approx(16.0)
    assert summary.completed_items == 32
    assert summary.requests_per_second != pytest.approx(10.0)


def test_throughput_zero_completed_still_available_with_positive_window():
    summary = summarize_throughput(
        completed_requests=0,
        batch_size=4,
        measurement_window_seconds=1.5,
    )
    assert summary.availability is MetricAvailability.AVAILABLE
    assert summary.requests_per_second == 0.0
    assert summary.items_per_second == 0.0


def test_throughput_invalid_window_unavailable():
    for window in (0.0, -1.0, float("nan"), None):
        summary = summarize_throughput(
            completed_requests=3,
            batch_size=2,
            measurement_window_seconds=window,
        )
        assert summary.availability is MetricAvailability.UNAVAILABLE
        assert summary.unavailable_reason == "invalid_measurement_window"
        assert summary.requests_per_second is None


def test_throughput_rejects_bad_inputs():
    with pytest.raises(ValueError):
        summarize_throughput(completed_requests=-1, batch_size=1, measurement_window_seconds=1.0)
    with pytest.raises(ValueError):
        summarize_throughput(completed_requests=1, batch_size=0, measurement_window_seconds=1.0)


def test_math_isfinite_guard_for_window():
    assert not math.isfinite(float("inf"))
    summary = summarize_throughput(
        completed_requests=1,
        batch_size=1,
        measurement_window_seconds=float("inf"),
    )
    assert summary.availability is MetricAvailability.UNAVAILABLE
