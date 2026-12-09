"""M07 reporting: build, serialize, validate, CSV, atomic write."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from inference_bench import REPORT_SCHEMA_NAME, REPORT_SCHEMA_VERSION
from inference_bench.backends import create_workload_for_config
from inference_bench.clock import PerfCounterClock
from inference_bench.comparison import (
    compare_report_paths,
    compare_report_texts,
    ensure_report,
)
from inference_bench.domain import (
    BackendKind,
    BenchmarkConfig,
    EnvironmentMetadata,
    TimingMethod,
    normalize_json_value,
)
from inference_bench.engine import BenchmarkEngine
from inference_bench.environment import collect_environment_metadata
from inference_bench.errors import ConfigurationError, ReportValidationError
from inference_bench.reporting import (
    build_report,
    dumps_report,
    dumps_report_csv,
    load_report,
    load_schema_document,
    loads_report,
    report_to_dict,
    validate_report_document,
    write_report_csv,
    write_report_json,
)
from inference_bench.telemetry import UnavailableTelemetryProvider
from inference_bench.workloads import SYNTHETIC_MATMUL_ID, build_synthetic_matmul_spec


def _config(**overrides: object) -> BenchmarkConfig:
    base: dict[str, object] = {
        "workload_id": SYNTHETIC_MATMUL_ID,
        "backend": BackendKind.CPU,
        "device": "cpu",
        "batch_size": 1,
        "warmup_iterations": 0,
        "measurement_iterations": 4,
        "concurrency": 1,
        "timing_method": TimingMethod.HOST_WALL,
        "seed": 7,
        "metadata": {"ticket": "ops-1"},
    }
    base.update(overrides)
    return BenchmarkConfig(**base)  # type: ignore[arg-type]


def _run_result(**config_overrides: object):
    config = _config(**config_overrides)
    spec = build_synthetic_matmul_spec(matrix_size=4, seed=config.seed)
    workload = create_workload_for_config(config, spec)
    return BenchmarkEngine(clock=PerfCounterClock()).run(config, workload)


def _fixed_env() -> EnvironmentMetadata:
    return EnvironmentMetadata(
        python_version="3.11.0",
        platform="Linux-test",
        architecture="x86_64",
        package_version="0.1.0",
        gpu_name=None,
        framework_name=None,
        colab=False,
        extra={},
    )


def test_build_report_round_trip_and_deterministic_serialization():
    result = _run_result()
    created = datetime(2026, 12, 7, 12, 0, 0, tzinfo=UTC)
    report = build_report(
        result,
        environment=_fixed_env(),
        report_id="fixed-report-id",
        created_at_utc=created,
    )
    text_a = dumps_report(report)
    text_b = dumps_report(report)
    assert text_a == text_b
    assert '"schema_name": "inferforge.inference_bench.report"' in text_a
    restored = loads_report(text_a)
    assert restored.report_id == "fixed-report-id"
    assert restored.schema_version == REPORT_SCHEMA_VERSION
    assert restored.schema_name == REPORT_SCHEMA_NAME
    assert restored.accounting.offered == restored.accounting.completed
    assert restored.config.metadata["ticket"] == "ops-1"
    assert restored.fingerprint.workload_id == SYNTHETIC_MATMUL_ID
    # Operational metadata excluded from fingerprint.
    assert "ticket" not in restored.fingerprint.workload_parameters
    assert dumps_report(restored) == text_a


def test_null_telemetry_preserved_not_zero():
    result = _run_result(telemetry_enabled=True, telemetry_interval_ms=100)
    report = build_report(
        result,
        environment=_fixed_env(),
        report_id="tel-1",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    # Engine path without provider may still produce unavailable samples via collector.
    document = report_to_dict(report)
    for sample in document["telemetry"]["samples"]:
        if sample["availability"] != "available":
            assert sample["gpu_utilization_percent"] is None
            assert sample.get("gpu_utilization_percent") != 0


def test_unsupported_schema_version_rejected():
    result = _run_result()
    report = build_report(
        result,
        environment=_fixed_env(),
        report_id="v",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    document = report_to_dict(report)
    document["schema_version"] = "9.9"
    with pytest.raises(ReportValidationError, match="unsupported schema_version"):
        validate_report_document(document)


def test_invalid_json_and_accounting_invariant():
    with pytest.raises(ReportValidationError, match="invalid JSON"):
        loads_report("{not-json")
    result = _run_result()
    report = build_report(
        result,
        environment=_fixed_env(),
        report_id="inv",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    document = report_to_dict(report)
    document["accounting"]["completed"] = document["accounting"]["offered"] + 1
    with pytest.raises(ReportValidationError, match="accounting invariant"):
        validate_report_document(document)


def test_non_finite_normalize_rejected():
    with pytest.raises(ConfigurationError, match="non-finite"):
        normalize_json_value(float("nan"))


def test_atomic_json_and_csv_write(tmp_path: Path):
    result = _run_result(measurement_iterations=3)
    report = build_report(
        result,
        environment=_fixed_env(),
        report_id="io-1",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    json_path = tmp_path / "report.json"
    csv_path = tmp_path / "report.csv"
    samples_csv = tmp_path / "samples.csv"
    write_report_json(json_path, report)
    write_report_csv(csv_path, report, mode="summary")
    write_report_csv(samples_csv, report, mode="samples")
    loaded = load_report(json_path)
    assert loaded.report_id == "io-1"
    summary = dumps_report_csv(report, mode="summary")
    assert "p50_ms" in summary
    assert "requests_per_second" in summary
    assert samples_csv.read_text(encoding="utf-8").splitlines()[0].startswith("schema_version")


def test_jsonschema_package_schema_validates_golden_report():
    jsonschema = pytest.importorskip("jsonschema")
    result = _run_result()
    report = build_report(
        result,
        environment=_fixed_env(),
        report_id="schema-1",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    document = report_to_dict(report)
    schema = load_schema_document()
    jsonschema.validate(instance=document, schema=schema)


def test_report_from_concurrent_and_telemetry_unavailable():
    config = _config(concurrency=2, measurement_iterations=4, telemetry_enabled=True)
    spec = build_synthetic_matmul_spec(matrix_size=4, seed=1)
    workload = create_workload_for_config(config, spec)
    result = BenchmarkEngine(clock=PerfCounterClock()).run(
        config,
        workload,
        telemetry_provider=UnavailableTelemetryProvider("test"),
    )
    report = build_report(
        result,
        environment=collect_environment_metadata(),
        report_id="c2",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    assert report.accounting.offered == 4
    restored = loads_report(dumps_report(report))
    assert restored.config.concurrency == 2
    assert restored.telemetry_interval_ms == result.telemetry_interval_ms


def test_fingerprint_parameter_order_independent():
    env = _fixed_env()
    config = _config()
    spec_a = build_synthetic_matmul_spec(matrix_size=8, seed=1)
    # Force different insertion order via dict construction.
    from inference_bench.domain import WorkloadSpec, build_compatibility_fingerprint

    wl_a = WorkloadSpec(
        workload_id=spec_a.workload_id,
        display_name=spec_a.display_name,
        workload_version=spec_a.workload_version,
        input_shape=spec_a.input_shape,
        batch_size=spec_a.batch_size,
        precision=spec_a.precision,
        seed=spec_a.seed,
        parameters={"b": 2, "a": 1, "op": "matmul"},
    )
    wl_b = WorkloadSpec(
        workload_id=spec_a.workload_id,
        display_name=spec_a.display_name,
        workload_version=spec_a.workload_version,
        input_shape=spec_a.input_shape,
        batch_size=spec_a.batch_size,
        precision=spec_a.precision,
        seed=spec_a.seed,
        parameters={"op": "matmul", "a": 1, "b": 2},
    )
    fp_a = build_compatibility_fingerprint(config=config, workload=wl_a, environment=env)
    fp_b = build_compatibility_fingerprint(config=config, workload=wl_b, environment=env)
    assert list(fp_a.workload_parameters.keys()) == list(fp_b.workload_parameters.keys())
    assert fp_a.workload_parameters == fp_b.workload_parameters


def test_enum_stable_representation():
    result = _run_result()
    report = build_report(
        result,
        environment=_fixed_env(),
        report_id="enum",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    document = report_to_dict(report)
    assert document["status"] == "completed"
    assert document["timing_method"] == "host_wall"
    assert document["config"]["backend"] == "cpu"
    # Round-trip through unordered key insertion still dumps identically.
    scrambled = json.loads(json.dumps(document, sort_keys=False))
    assert dumps_report(loads_report(json.dumps(scrambled))) == dumps_report(report)


def test_build_report_rejects_unsupported_schema():
    result = _run_result()
    with pytest.raises(ReportValidationError, match="unsupported schema_version"):
        build_report(result, schema_version="0.0")


def test_validate_rejects_bad_status_and_root_type():
    result = _run_result()
    report = build_report(
        result,
        environment=_fixed_env(),
        report_id="bad",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    document = report_to_dict(report)
    document["status"] = "nope"
    with pytest.raises(ReportValidationError, match="invalid status"):
        validate_report_document(document)
    with pytest.raises(ReportValidationError, match="root must be an object"):
        loads_report("[1,2,3]")


def test_validate_rejects_wrong_schema_name_and_missing_arrays():
    result = _run_result()
    report = build_report(
        result,
        environment=_fixed_env(),
        report_id="name",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    document = report_to_dict(report)
    document["schema_name"] = "other.schema"
    with pytest.raises(ReportValidationError, match="unsupported schema_name"):
        validate_report_document(document)
    document = report_to_dict(report)
    document["outcomes"] = {}
    with pytest.raises(ReportValidationError, match="outcomes must be an array"):
        validate_report_document(document)
    document = report_to_dict(report)
    document["samples"] = None
    with pytest.raises(ReportValidationError, match="samples must be an array"):
        validate_report_document(document)
    document = report_to_dict(report)
    document["warnings"] = "x"
    with pytest.raises(ReportValidationError, match="warnings must be an array"):
        validate_report_document(document)
    document = report_to_dict(report)
    document["errors"] = "x"
    with pytest.raises(ReportValidationError, match="errors must be an array"):
        validate_report_document(document)
    document = report_to_dict(report)
    document["telemetry"]["samples"] = {}
    with pytest.raises(ReportValidationError, match="telemetry.samples must be an array"):
        validate_report_document(document)


def test_validate_timeout_and_window_fields():
    result = _run_result(timeout_seconds=1.5)
    report = build_report(
        result,
        environment=_fixed_env(),
        report_id="to",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    document = report_to_dict(report)
    document["config"]["timeout_seconds"] = 0
    with pytest.raises(ReportValidationError, match="timeout_seconds"):
        validate_report_document(document)
    document = report_to_dict(report)
    document["measurement_window_seconds"] = "bad"
    with pytest.raises(ReportValidationError, match="measurement_window_seconds"):
        validate_report_document(document)


def test_csv_samples_empty_header_and_bad_mode():
    result = _run_result(measurement_iterations=1)
    # Force zero samples by building from a failed-style unavailable path is hard;
    # empty samples CSV is exercised by mutating restored report samples via replace.
    from dataclasses import replace

    report = build_report(
        result,
        environment=_fixed_env(),
        report_id="csv",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    empty_samples = replace(report, samples=())
    text = dumps_report_csv(empty_samples, mode="samples")
    assert text.startswith("schema_version,report_id,request_id,timing_method,duration_ms")
    with pytest.raises(ReportValidationError, match="unsupported CSV export mode"):
        dumps_report_csv(report, mode="nope")  # type: ignore[arg-type]


def test_ensure_report_and_compare_helpers(tmp_path: Path):
    result = _run_result()
    report = build_report(
        result,
        environment=_fixed_env(),
        report_id="help",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    assert ensure_report(report) is report
    assert ensure_report(dumps_report(report)).report_id == "help"
    assert ensure_report(report_to_dict(report)).report_id == "help"
    with pytest.raises(ReportValidationError, match="unsupported report input"):
        ensure_report(123)  # type: ignore[arg-type]
    path = tmp_path / "a.json"
    write_report_json(path, report)
    write_report_json(tmp_path / "b.json", report)
    cmp = compare_report_paths(str(path), str(tmp_path / "b.json"))
    assert cmp.compatible is True
    cmp2 = compare_report_texts(dumps_report(report), dumps_report(report))
    assert cmp2.compatible is True


def test_normalize_json_rejects_bad_types():
    with pytest.raises(ConfigurationError, match="unsupported JSON value type"):
        normalize_json_value(object())  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError, match="keys must be strings"):
        normalize_json_value({1: "x"})  # type: ignore[dict-item]


def test_naive_created_at_assumed_utc():
    result = _run_result()
    report = build_report(
        result,
        environment=_fixed_env(),
        report_id="naive",
        created_at_utc=datetime(2026, 1, 1, 0, 0, 0),  # naive
    )
    assert report.created_at_utc.tzinfo is not None
    document = report_to_dict(report)
    document["created_at_utc"] = "2026-01-01T00:00:00"
    restored = loads_report(json.dumps(document))
    assert restored.created_at_utc.tzinfo is not None


def test_invalid_datetime_and_config_object_types():
    result = _run_result()
    report = build_report(
        result,
        environment=_fixed_env(),
        report_id="dt",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    document = report_to_dict(report)
    document["created_at_utc"] = "not-a-date"
    with pytest.raises(ReportValidationError, match="ISO-8601"):
        validate_report_document(document)
    document = report_to_dict(report)
    document["config"] = []
    with pytest.raises(ReportValidationError, match="config must be an object"):
        validate_report_document(document)
    document = report_to_dict(report)
    document["config"]["backend"] = "nope"
    with pytest.raises(ReportValidationError, match="invalid config enum"):
        validate_report_document(document)


def test_invalid_environment_extra_type():
    result = _run_result()
    report = build_report(
        result,
        environment=_fixed_env(),
        report_id="env",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    document = report_to_dict(report)
    document["environment"]["extra"] = ["bad"]
    with pytest.raises(ReportValidationError, match="invalid environment"):
        loads_report(json.dumps(document))
