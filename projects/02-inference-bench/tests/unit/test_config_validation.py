"""FR-16 / DEC-M01-21 configuration validation."""

from __future__ import annotations

import math

import pytest

from inference_bench.domain import BackendKind, BenchmarkConfig
from inference_bench.errors import ConfigurationError


def _valid(**overrides):
    data = {
        "workload_id": "synthetic-matmul",
        "backend": BackendKind.CPU,
        "device": "cpu",
        "batch_size": 1,
        "warmup_iterations": 0,
        "measurement_iterations": 10,
        "concurrency": 1,
        "seed": 0,
    }
    data.update(overrides)
    return BenchmarkConfig(**data)


def test_valid_config_accepted():
    cfg = _valid(timeout_seconds=None, telemetry_interval_ms=None)
    assert cfg.measurement_iterations == 10


def test_omitted_timeout_means_no_timeout():
    cfg = _valid()
    assert cfg.timeout_seconds is None


@pytest.mark.parametrize(
    "field,value",
    [
        ("batch_size", 0),
        ("batch_size", -1),
        ("measurement_iterations", 0),
        ("concurrency", 0),
        ("warmup_iterations", -1),
        ("telemetry_interval_ms", 0),
        ("telemetry_interval_ms", -5),
        ("timeout_seconds", 0),
        ("timeout_seconds", -1.0),
        ("timeout_seconds", math.nan),
        ("timeout_seconds", math.inf),
        ("workload_id", ""),
        ("workload_id", "   "),
        ("device", "tpu:0"),
    ],
)
def test_invalid_config_rejected(field, value):
    with pytest.raises(ConfigurationError):
        _valid(**{field: value})


def test_positive_timeout_accepted():
    cfg = _valid(timeout_seconds=1.5)
    assert cfg.timeout_seconds == 1.5


def test_telemetry_interval_positive_when_set():
    cfg = _valid(telemetry_interval_ms=100)
    assert cfg.telemetry_interval_ms == 100
