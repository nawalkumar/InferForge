"""Additional domain coverage for M02 gate."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from inference_bench.domain import (
    BackendCapabilities,
    BackendKind,
    BenchmarkConfig,
    BenchmarkReportIdentity,
    EnvironmentMetadata,
    LatencySample,
    LatencySummary,
    MetricAvailability,
    RunStatus,
    TelemetrySample,
    ThroughputSummary,
    TimingMethod,
    WorkloadSpec,
    build_compatibility_fingerprint,
    device_class_of,
)
from inference_bench.errors import ConfigurationError


def _cfg(**kw):
    base = dict(
        workload_id="w",
        backend=BackendKind.CPU,
        device="cpu",
        batch_size=1,
        warmup_iterations=0,
        measurement_iterations=1,
    )
    base.update(kw)
    return BenchmarkConfig(**base)


def test_bool_rejected_as_int_fields():
    with pytest.raises(ConfigurationError):
        _cfg(batch_size=True)


def test_empty_precision_rejected():
    with pytest.raises(ConfigurationError):
        _cfg(precision="  ")


def test_metadata_must_be_strings():
    with pytest.raises(ConfigurationError):
        _cfg(metadata={"a": 1})  # type: ignore[dict-item]


def test_workload_spec_validation():
    with pytest.raises(ConfigurationError):
        WorkloadSpec(
            workload_id="",
            display_name="d",
            workload_version="1",
            input_shape=[],
            batch_size=1,
            precision=None,
            seed=0,
        )
    with pytest.raises(ConfigurationError):
        WorkloadSpec(
            workload_id="w",
            display_name="",
            workload_version="1",
            input_shape=[],
            batch_size=1,
            precision=None,
            seed=0,
        )
    with pytest.raises(ConfigurationError):
        WorkloadSpec(
            workload_id="w",
            display_name="d",
            workload_version="",
            input_shape=[],
            batch_size=1,
            precision=None,
            seed=0,
        )
    with pytest.raises(ConfigurationError):
        WorkloadSpec(
            workload_id="w",
            display_name="d",
            workload_version="1",
            input_shape=[],
            batch_size=0,
            precision=None,
            seed=0,
        )


def test_latency_sample_and_summary_ok():
    sample = LatencySample(duration_ms=1.25, timing_method=TimingMethod.HOST_WALL)
    assert sample.duration_ms == 1.25
    with pytest.raises(ConfigurationError):
        LatencySample(duration_ms=-0.1, timing_method=TimingMethod.HOST_WALL)
    summary = LatencySummary(
        sample_count=1,
        availability=MetricAvailability.AVAILABLE,
        min_ms=1.0,
        mean_ms=1.0,
        median_ms=1.0,
        p50_ms=1.0,
        p95_ms=1.0,
        p99_ms=1.0,
        max_ms=1.0,
        stddev_ms=0.0,
    )
    assert summary.p50_ms == 1.0


def test_throughput_summary_paths():
    ok = ThroughputSummary(
        completed_requests=2,
        completed_items=4,
        measurement_window_seconds=1.0,
        requests_per_second=2.0,
        items_per_second=4.0,
    )
    assert ok.requests_per_second == 2.0
    with pytest.raises(ConfigurationError):
        ThroughputSummary(
            completed_requests=-1,
            completed_items=0,
            measurement_window_seconds=1.0,
            requests_per_second=0.0,
            items_per_second=0.0,
        )
    with pytest.raises(ConfigurationError):
        ThroughputSummary(
            completed_requests=0,
            completed_items=0,
            measurement_window_seconds=0.0,
            requests_per_second=0.0,
            items_per_second=0.0,
        )
    with pytest.raises(ConfigurationError):
        ThroughputSummary(
            completed_requests=0,
            completed_items=0,
            measurement_window_seconds=1.0,
            requests_per_second=None,
            items_per_second=0.0,
        )
    unavailable = ThroughputSummary(
        completed_requests=0,
        completed_items=0,
        measurement_window_seconds=None,
        requests_per_second=None,
        items_per_second=None,
        availability=MetricAvailability.UNAVAILABLE,
        unavailable_reason="invalid_measurement_window",
    )
    assert unavailable.availability is MetricAvailability.UNAVAILABLE


def test_telemetry_and_report_identity():
    with pytest.raises(ConfigurationError):
        TelemetrySample(
            timestamp_utc=datetime.now(tz=UTC),
            elapsed_ms=0.0,
            provider="nvml",
            availability=MetricAvailability.AVAILABLE,
            gpu_utilization_percent=120.0,
        )
    sample = TelemetrySample(
        timestamp_utc=datetime.now(tz=UTC),
        elapsed_ms=1.0,
        provider="null",
        availability=MetricAvailability.UNAVAILABLE,
        unavailable_reason="no provider",
    )
    assert sample.provider == "null"
    env = EnvironmentMetadata(
        python_version="3.11",
        platform="Linux",
        architecture="x86_64",
        package_version="0.1.0",
        framework_name="torch",
        framework_version="2.5.1",
        gpu_name="Tesla T4",
        gpu_uuid="GPU-1",
        memory_total_bytes=1,
    )
    cfg = _cfg(device="cuda:0", backend=BackendKind.PYTORCH_CUDA, telemetry_enabled=True)
    # telemetry interval required? No - omitted allowed; enabled without interval ok for config
    wl = WorkloadSpec(
        workload_id="w",
        display_name="d",
        workload_version="1",
        input_shape={"a": 1},
        batch_size=1,
        precision=None,
        seed=0,
    )
    # PYTORCH_CUDA with cuda device - config validation only checks device class string
    fp = build_compatibility_fingerprint(config=cfg, workload=wl, environment=env)
    assert fp.framework_major == 2
    assert fp.device_class.value == "cuda"
    report = BenchmarkReportIdentity(
        report_id="r1",
        created_at_utc=datetime.now(tz=UTC),
        status=RunStatus.COMPLETED,
        config=cfg,
        workload=wl,
        environment=env,
        fingerprint=fp,
    )
    assert report.schema_name.startswith("inferforge")
    with pytest.raises(ConfigurationError):
        BenchmarkReportIdentity(
            report_id=" ",
            created_at_utc=datetime.now(tz=UTC),
            status=RunStatus.FAILED,
            config=cfg,
            workload=wl,
            environment=env,
            fingerprint=fp,
        )


def test_backend_capabilities_and_device_class_cpu_prefix():
    caps = BackendCapabilities(kind=BackendKind.CPU, available=True, devices=("cpu",))
    assert caps.available
    assert device_class_of("CPU:0").value == "cpu"


def test_request_outcome_negative_submitted():
    from inference_bench.domain import RequestOutcome, RequestTerminalStatus

    with pytest.raises(ConfigurationError):
        RequestOutcome(
            request_id="r",
            status=RequestTerminalStatus.FAILED,
            submitted_at_ns=-1,
        )
    with pytest.raises(ConfigurationError):
        RequestOutcome(
            request_id="",
            status=RequestTerminalStatus.FAILED,
            submitted_at_ns=0,
        )
