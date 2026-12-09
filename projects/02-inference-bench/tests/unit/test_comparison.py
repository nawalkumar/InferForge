"""M07 comparison and fingerprint compatibility tests."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from inference_bench.backends import create_workload_for_config
from inference_bench.clock import PerfCounterClock
from inference_bench.comparison import (
    compare_reports,
    comparison_result_to_dict,
    diff_fingerprints,
)
from inference_bench.domain import (
    BackendKind,
    BenchmarkConfig,
    EnvironmentMetadata,
    TimingMethod,
    build_compatibility_fingerprint,
)
from inference_bench.engine import BenchmarkEngine
from inference_bench.errors import IncompatibleReportsError
from inference_bench.reporting import build_report, dumps_report, loads_report
from inference_bench.workloads import SYNTHETIC_MATMUL_ID, build_synthetic_matmul_spec


def _env(**overrides: object) -> EnvironmentMetadata:
    base = {
        "python_version": "3.11.0",
        "platform": "Linux-test",
        "architecture": "x86_64",
        "package_version": "0.1.0",
        "colab": False,
    }
    base.update(overrides)
    return EnvironmentMetadata(**base)  # type: ignore[arg-type]


def _config(**overrides: object) -> BenchmarkConfig:
    base: dict[str, object] = {
        "workload_id": SYNTHETIC_MATMUL_ID,
        "backend": BackendKind.CPU,
        "device": "cpu",
        "batch_size": 1,
        "warmup_iterations": 0,
        "measurement_iterations": 3,
        "concurrency": 1,
        "timing_method": TimingMethod.HOST_WALL,
        "seed": 3,
        "metadata": {"run": "A"},
    }
    base.update(overrides)
    return BenchmarkConfig(**base)  # type: ignore[arg-type]


def _report(*, env: EnvironmentMetadata | None = None, **config_overrides: object):
    config = _config(**config_overrides)
    spec = build_synthetic_matmul_spec(matrix_size=4, seed=config.seed)
    workload = create_workload_for_config(config, spec)
    result = BenchmarkEngine(clock=PerfCounterClock()).run(config, workload)
    return build_report(
        result,
        environment=env or _env(),
        report_id=f"r-{config.seed}-{config.concurrency}",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )


def test_compatible_reports_compare_successfully():
    left = _report()
    assert loads_report(dumps_report(left)).report_id == left.report_id
    # Distinct operational metadata / report_id must not affect fingerprint.
    right2 = build_report(
        BenchmarkEngine(clock=PerfCounterClock()).run(
            _config(metadata={"run": "B"}),
            create_workload_for_config(
                _config(), build_synthetic_matmul_spec(matrix_size=4, seed=3)
            ),
        ),
        environment=_env(),
        report_id="other-id",
        created_at_utc=datetime(2026, 2, 2, tzinfo=UTC),
    )
    result = compare_reports(left, right2)
    assert result.compatible is True
    assert result.forced is False
    assert result.fingerprint_differences == ()
    assert any(d.field.startswith("latency.") for d in result.metric_deltas)


def test_identical_serialized_reports_stable_comparison():
    report = _report()
    left = loads_report(dumps_report(report))
    right = loads_report(dumps_report(report))
    result = compare_reports(left, right)
    assert result.compatible is True
    encoded = comparison_result_to_dict(result)
    assert encoded["compatible"] is True
    assert encoded["fingerprint_differences"] == []


def test_different_concurrency_refused_with_field_diff():
    left = _report(concurrency=1)
    right = _report(concurrency=2, seed=3)
    with pytest.raises(IncompatibleReportsError) as exc_info:
        compare_reports(left, right)
    fields = {diff.field for diff in exc_info.value.differences}
    assert "concurrency" in fields


def test_different_workload_parameters_refused():
    left = _report()
    config = _config()
    spec = build_synthetic_matmul_spec(matrix_size=16, seed=3)
    result = BenchmarkEngine(clock=PerfCounterClock()).run(
        config, create_workload_for_config(config, spec)
    )
    right = build_report(
        result,
        environment=_env(),
        report_id="big",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    with pytest.raises(IncompatibleReportsError) as exc_info:
        compare_reports(left, right)
    fields = {diff.field for diff in exc_info.value.differences}
    assert "input_shape" in fields or "workload_parameters" in fields


def test_operational_metadata_does_not_change_fingerprint():
    config_a = _config(metadata={"a": "1"})
    config_b = _config(metadata={"b": "2"})
    spec = build_synthetic_matmul_spec(matrix_size=4, seed=3)
    env = _env()
    fp_a = build_compatibility_fingerprint(config=config_a, workload=spec, environment=env)
    fp_b = build_compatibility_fingerprint(config=config_b, workload=spec, environment=env)
    assert diff_fingerprints(fp_a, fp_b) == ()


def test_hardware_mismatch_incompatible():
    left = _report(env=_env(gpu_name="GPU-A", gpu_uuid="u1", memory_total_bytes=100))
    right = _report(env=_env(gpu_name="GPU-B", gpu_uuid="u2", memory_total_bytes=200))
    with pytest.raises(IncompatibleReportsError) as exc_info:
        compare_reports(left, right)
    fields = {diff.field for diff in exc_info.value.differences}
    assert "gpu_name" in fields
    assert "gpu_uuid" in fields
    assert "memory_total_bytes" in fields


def test_force_compare_lists_all_differences_and_deltas():
    left = _report(concurrency=1)
    right = _report(concurrency=2)
    result = compare_reports(left, right, force=True)
    assert result.compatible is False
    assert result.forced is True
    assert any(d.field == "concurrency" for d in result.fingerprint_differences)
    assert result.metric_deltas
    assert result.warnings
    assert "not equivalent" in result.warnings[0].lower()


def test_force_required_for_incompatible_schema_version():
    from dataclasses import replace

    left = _report()
    right = replace(
        left,
        schema_version="9.9",
        fingerprint=replace(left.fingerprint, schema_version="9.9"),
    )
    with pytest.raises(IncompatibleReportsError):
        compare_reports(left, right, force=False)
    forced = compare_reports(left, right, force=True)
    assert forced.forced is True
    assert any(d.field == "schema_version" for d in forced.fingerprint_differences)


def test_framework_asymmetry_incompatible():
    left = _report(env=_env(framework_name="torch", framework_version="2.1.0"))
    right = _report(env=_env(framework_name=None, framework_version=None))
    with pytest.raises(IncompatibleReportsError) as exc_info:
        compare_reports(left, right)
    fields = {diff.field for diff in exc_info.value.differences}
    assert "framework_name" in fields or "framework_major" in fields


def test_telemetry_interval_ignored_when_both_disabled():
    left = _report(telemetry_enabled=False)
    right = _report(telemetry_enabled=False, telemetry_interval_ms=50)
    # Config with telemetry disabled ignores interval in fingerprint builder.
    result = compare_reports(left, right)
    assert result.compatible is True
