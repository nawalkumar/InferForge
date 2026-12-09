"""Regression tests for M10 nested telemetry extraction (no GPU / NVML required)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = PROJECT_ROOT / "validation" / "m10_hardware_validation.py"


def _load_m10() -> ModuleType:
    import sys

    name = "m10_hardware_validation"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Required before exec_module so dataclasses can resolve annotations.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def m10() -> ModuleType:
    return _load_m10()


def _minimal_cuda_report(**telemetry_overrides: object) -> dict:
    telemetry: dict = {
        "interval_ms": 100,
        "provider": "nvml",
        "samples": [
            {
                "availability": "available",
                "device_name": "Tesla T4",
                "device_uuid": "GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
                "elapsed_ms": 0.0,
                "gpu_utilization_percent": 4.0,
                "memory_total_bytes": 16106127360,
                "memory_used_bytes": 614662144,
                "power_watts": 25.57,
                "provider": "nvml",
                "temperature_c": 37.0,
                "timestamp_utc": "2026-12-08T10:00:00+00:00",
                "unavailable_reason": None,
            },
            {
                "availability": "available",
                "device_name": "Tesla T4",
                "device_uuid": "GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
                "elapsed_ms": 12.5,
                "gpu_utilization_percent": None,
                "memory_total_bytes": 16106127360,
                "memory_used_bytes": None,
                "power_watts": None,
                "provider": "nvml",
                "temperature_c": None,
                "timestamp_utc": "2026-12-08T10:00:00.012500+00:00",
                "unavailable_reason": None,
            },
            {
                "availability": "available",
                "device_name": "Tesla T4",
                "device_uuid": "GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
                "elapsed_ms": 40.0,
                "gpu_utilization_percent": 11.0,
                "memory_total_bytes": 16106127360,
                "memory_used_bytes": 700000000,
                "power_watts": 30.0,
                "provider": "nvml",
                "temperature_c": 38.0,
                "timestamp_utc": "2026-12-08T10:00:00.040000+00:00",
                "unavailable_reason": None,
            },
        ],
    }
    telemetry.update(telemetry_overrides)
    return {
        "schema_name": "inferforge.inference_bench.report",
        "schema_version": "1.0",
        "config": {"backend": "pytorch_cuda", "device": "cuda:0"},
        "telemetry": telemetry,
    }


def test_nested_telemetry_schema_with_valid_samples(m10: ModuleType, tmp_path: Path):
    report_path = tmp_path / "cuda-benchmark.json"
    report_path.write_text(json.dumps(_minimal_cuda_report()), encoding="utf-8")
    out = tmp_path / "evidence"
    result = m10.scenario_telemetry_observations(out, report_path)
    assert result.status == "pass"
    assert "samples=3" in result.detail
    assert "provider=nvml" in result.detail

    observations = json.loads((out / "telemetry" / "telemetry-observations.json").read_text())
    assert observations["configured_interval_ms"] == 100
    assert observations["provider"] == "nvml"
    assert observations["sample_count"] == 3
    assert observations["elapsed_ms"] == [0.0, 12.5, 40.0]
    assert observations["observed_deltas_ms"] == [12.5, 27.5]
    assert observations["device_names"] == ["Tesla T4"]
    assert observations["device_uuids"] == ["GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"]
    assert observations["timestamps_utc"][0] == "2026-12-08T10:00:00+00:00"
    # Optional null metrics must remain present as null in the source report copy.
    copied = json.loads((out / "telemetry" / "telemetry-report.json").read_text())
    assert copied["telemetry"]["samples"][1]["gpu_utilization_percent"] is None
    assert copied["telemetry"]["samples"][1]["memory_used_bytes"] is None
    assert "telemetry_samples" not in copied


def test_missing_telemetry_object_fails(m10: ModuleType, tmp_path: Path):
    report_path = tmp_path / "cuda-benchmark.json"
    report_path.write_text(
        json.dumps({"schema_version": "1.0", "config": {"backend": "pytorch_cuda"}}),
        encoding="utf-8",
    )
    result = m10.scenario_telemetry_observations(tmp_path / "out", report_path)
    assert result.status == "fail"
    assert "missing telemetry object" in result.detail
    observations = json.loads(
        (tmp_path / "out" / "telemetry" / "telemetry-observations.json").read_text()
    )
    assert observations["extraction_error"]


def test_empty_samples_fails(m10: ModuleType, tmp_path: Path):
    report_path = tmp_path / "cuda-benchmark.json"
    report_path.write_text(
        json.dumps(_minimal_cuda_report(samples=[])),
        encoding="utf-8",
    )
    result = m10.scenario_telemetry_observations(tmp_path / "out", report_path)
    assert result.status == "fail"
    assert "empty" in result.detail


def test_missing_samples_key_fails(m10: ModuleType, tmp_path: Path):
    document = _minimal_cuda_report()
    del document["telemetry"]["samples"]
    report_path = tmp_path / "cuda-benchmark.json"
    report_path.write_text(json.dumps(document), encoding="utf-8")
    result = m10.scenario_telemetry_observations(tmp_path / "out", report_path)
    assert result.status == "fail"
    assert "missing telemetry.samples" in result.detail


def test_malformed_sample_entry_fails(m10: ModuleType, tmp_path: Path):
    report_path = tmp_path / "cuda-benchmark.json"
    report_path.write_text(
        json.dumps(_minimal_cuda_report(samples=["not-an-object"])),
        encoding="utf-8",
    )
    result = m10.scenario_telemetry_observations(tmp_path / "out", report_path)
    assert result.status == "fail"
    assert "must be an object" in result.detail


def test_legacy_top_level_telemetry_fields_are_ignored(m10: ModuleType, tmp_path: Path):
    """Pre-fix harness read flat keys; exported reports only nest under telemetry."""
    document = {
        "telemetry_samples": [{"elapsed_ms": 1.0}],  # must NOT be used
        "telemetry_interval_ms": 100,
        "telemetry_provider": "nvml",
        "telemetry": {
            "interval_ms": 100,
            "provider": "nvml",
            "samples": [],
        },
    }
    report_path = tmp_path / "cuda-benchmark.json"
    report_path.write_text(json.dumps(document), encoding="utf-8")
    result = m10.scenario_telemetry_observations(tmp_path / "out", report_path)
    assert result.status == "fail"
    assert "empty" in result.detail


def test_observed_deltas_skip_non_numeric_elapsed(m10: ModuleType, tmp_path: Path):
    document = _minimal_cuda_report(
        samples=[
            {"elapsed_ms": 0.0, "timestamp_utc": "t0", "device_name": None, "device_uuid": None},
            {"elapsed_ms": None, "timestamp_utc": "t1"},
            {"elapsed_ms": 10.0, "timestamp_utc": "t2"},
            {"elapsed_ms": 25.0, "timestamp_utc": "t3"},
        ]
    )
    report_path = tmp_path / "cuda-benchmark.json"
    report_path.write_text(json.dumps(document), encoding="utf-8")
    result = m10.scenario_telemetry_observations(tmp_path / "out", report_path)
    assert result.status == "pass"
    observations = json.loads(
        (tmp_path / "out" / "telemetry" / "telemetry-observations.json").read_text()
    )
    assert observations["elapsed_ms"] == [0.0, None, 10.0, 25.0]
    # Deltas only for consecutive sample pairs where both elapsed_ms are numeric.
    assert observations["observed_deltas_ms"] == [15.0]
    assert observations["device_names"] == []
    assert observations["device_uuids"] == []
