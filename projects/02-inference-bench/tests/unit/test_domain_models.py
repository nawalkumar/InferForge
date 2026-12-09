"""Domain model contracts and fingerprint identity."""

from __future__ import annotations

import pytest

from inference_bench import (
    PERCENTILE_METHOD_V1,
    REPORT_SCHEMA_NAME,
    REPORT_SCHEMA_VERSION,
    STDDEV_DEFINITION_V1,
)
from inference_bench.domain import (
    BackendKind,
    BenchmarkConfig,
    CompatibilityFingerprint,
    DeviceClass,
    EnvironmentMetadata,
    LatencySummary,
    MetricAvailability,
    RequestAccounting,
    RequestOutcome,
    RequestTerminalStatus,
    TimingMethod,
    WorkloadSpec,
    build_compatibility_fingerprint,
    device_class_of,
    unavailable_latency_summary,
)
from inference_bench.errors import ConfigurationError


def _config(**kwargs) -> BenchmarkConfig:
    base = {
        "workload_id": "synthetic-matmul",
        "backend": BackendKind.CPU,
        "device": "cpu",
        "batch_size": 2,
        "warmup_iterations": 1,
        "measurement_iterations": 8,
        "concurrency": 2,
        "seed": 7,
        "precision": "fp32",
        "metadata": {"ticket": "ops-1"},
    }
    base.update(kwargs)
    return BenchmarkConfig(**base)


def _workload(**kwargs) -> WorkloadSpec:
    base = {
        "workload_id": "synthetic-matmul",
        "display_name": "Synthetic MatMul",
        "workload_version": "1.0.0",
        "input_shape": {"m": 64, "n": 64},
        "batch_size": 2,
        "precision": "fp32",
        "seed": 7,
        "parameters": {"dtype": "float32"},
    }
    base.update(kwargs)
    return WorkloadSpec(**base)


def test_device_class_resolution():
    assert device_class_of("cpu") is DeviceClass.CPU
    assert device_class_of("cuda:0") is DeviceClass.CUDA


def test_unavailable_latency_summary_has_no_zero_percentiles():
    summary = unavailable_latency_summary()
    assert summary.availability is MetricAvailability.UNAVAILABLE
    assert summary.sample_count == 0
    assert summary.p50_ms is None
    assert summary.stddev_ms is None
    assert summary.percentile_method == PERCENTILE_METHOD_V1
    assert summary.stddev_definition == STDDEV_DEFINITION_V1


def test_available_latency_summary_requires_fields():
    with pytest.raises(ConfigurationError):
        LatencySummary(
            sample_count=1,
            availability=MetricAvailability.AVAILABLE,
            min_ms=1.0,
            mean_ms=1.0,
            median_ms=1.0,
            p50_ms=1.0,
            p95_ms=1.0,
            p99_ms=1.0,
            max_ms=1.0,
            stddev_ms=None,
        )


def test_request_accounting_invariant():
    accounting = RequestAccounting(
        offered=4,
        started=4,
        completed=2,
        failed=1,
        timed_out=1,
        cancelled=0,
    )
    assert accounting.offered == 4
    with pytest.raises(ConfigurationError):
        RequestAccounting(
            offered=3,
            started=3,
            completed=2,
            failed=0,
            timed_out=0,
            cancelled=0,
        )


def test_fingerprint_excludes_operational_metadata():
    config = _config()
    workload = _workload()
    env = EnvironmentMetadata(
        python_version="3.11.0",
        platform="Linux",
        architecture="x86_64",
        package_version="0.1.0",
    )
    fp = build_compatibility_fingerprint(config=config, workload=workload, environment=env)
    assert isinstance(fp, CompatibilityFingerprint)
    assert fp.schema_version == REPORT_SCHEMA_VERSION
    assert fp.workload_parameters == {"dtype": "float32"}
    assert fp.device_class is DeviceClass.CPU
    assert fp.telemetry_enabled is False
    assert "ticket" not in fp.workload_parameters
    assert config.metadata["ticket"] == "ops-1"


def test_request_outcome_terminal_status():
    outcome = RequestOutcome(
        request_id="r1",
        status=RequestTerminalStatus.COMPLETED,
        submitted_at_ns=1,
        started_at_ns=2,
        completed_at_ns=3,
        queue_wait_ms=0.001,
        execution_wall_ms=0.001,
    )
    assert outcome.status is RequestTerminalStatus.COMPLETED


def test_schema_constants():
    assert REPORT_SCHEMA_NAME == "inferforge.inference_bench.report"
    assert TimingMethod.HOST_WALL.value == "host_wall"
