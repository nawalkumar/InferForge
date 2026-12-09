"""NVML provider tests using fake bindings (no real GPU / no real pynvml required)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from tests.unit.fake_pynvml import FakePynvml
from tests.unit.fakes import FakeClock, FakeWorkload

from inference_bench.backends import CpuBackendAdapter
from inference_bench.domain import (
    BackendKind,
    BenchmarkConfig,
    MetricAvailability,
    TimingMethod,
)
from inference_bench.engine import BenchmarkEngine
from inference_bench.errors import DeviceUnavailableError, TelemetryError, UnsupportedDeviceError
from inference_bench.nvml_telemetry import NvmlTelemetryProvider, _parse_cuda_index
from inference_bench.telemetry import resolve_telemetry_provider
from inference_bench.workloads import SYNTHETIC_MATMUL_ID, build_synthetic_matmul_spec


def test_parse_cuda_index():
    assert _parse_cuda_index("cuda") == 0
    assert _parse_cuda_index("cuda:1") == 1
    with pytest.raises(UnsupportedDeviceError):
        _parse_cuda_index("cpu")


def test_nvml_bindings_unavailable(monkeypatch: pytest.MonkeyPatch):
    def boom(name: str) -> object:
        if name == "pynvml":
            raise ImportError("No module named pynvml")
        raise AssertionError(f"unexpected import {name}")

    monkeypatch.setattr("inference_bench.nvml_telemetry.importlib.import_module", boom)
    provider = NvmlTelemetryProvider(cuda_uuid_lookup=None)
    ok, reason = provider.is_available()
    assert ok is False
    assert reason is not None
    assert "pynvml" in reason


def test_nvml_init_failure():
    provider = NvmlTelemetryProvider(
        pynvml_module=FakePynvml(fail_init=True),
        cuda_uuid_lookup=None,
    )
    ok, reason = provider.is_available()
    assert ok is False
    assert "initialization failed" in (reason or "")


def test_nvml_success_sample_and_shutdown():
    uuid_0 = "GPU-00000000-0000-0000-0000-0000000000aa"
    uuid_1 = "GPU-00000000-0000-0000-0000-0000000000bb"
    fake = FakePynvml(
        device_count=2,
        uuids=[uuid_0, uuid_1],
        names=["Fake GPU 0", "Fake GPU 1"],
    )
    provider = NvmlTelemetryProvider(
        pynvml_module=fake,
        cuda_uuid_lookup=lambda index: uuid_1 if index == 1 else uuid_0,
    )
    assert provider.is_available()[0] is True
    sample = provider.sample("cuda:1")
    assert sample.availability is MetricAvailability.AVAILABLE
    assert sample.gpu_utilization_percent == 55.0
    assert sample.memory_used_bytes == 1024
    assert sample.memory_total_bytes == 2048
    assert sample.temperature_c == 42.0
    assert sample.power_watts == pytest.approx(50.0)
    assert sample.device_name == "Fake GPU 1"
    assert sample.device_uuid == uuid_1
    provider.close()
    assert fake.shutdown_calls == 1
    assert fake.init_calls == 1


def test_invalid_device_index():
    provider = NvmlTelemetryProvider(
        pynvml_module=FakePynvml(device_count=1),
        cuda_uuid_lookup=None,
    )
    with pytest.raises(DeviceUnavailableError, match="cannot correlate"):
        provider.sample("cuda:3")
    provider.close()


def test_device_handle_failure():
    provider = NvmlTelemetryProvider(
        pynvml_module=FakePynvml(fail_handle=True),
        cuda_uuid_lookup=None,
    )
    with pytest.raises(DeviceUnavailableError, match="nvml_inventory_failed|cannot correlate"):
        provider.sample("cuda:0")
    provider.close()


def test_independent_metric_failures_keep_others():
    fake = FakePynvml(unsupported={"temperature", "power"})
    provider = NvmlTelemetryProvider(pynvml_module=fake, cuda_uuid_lookup=None)
    sample = provider.sample("cuda:0")
    assert sample.availability is MetricAvailability.AVAILABLE
    assert sample.gpu_utilization_percent == 55.0
    assert sample.temperature_c is None
    assert sample.power_watts is None
    provider.close()


def test_all_metrics_fail_marks_error():
    fake = FakePynvml(unsupported={"util", "memory", "temperature", "power"})
    provider = NvmlTelemetryProvider(pynvml_module=fake, cuda_uuid_lookup=None)
    sample = provider.sample("cuda:0")
    assert sample.availability is MetricAvailability.ERROR
    assert sample.gpu_utilization_percent is None
    provider.close()


def test_repeated_init_shutdown():
    fake = FakePynvml()
    for _ in range(3):
        provider = NvmlTelemetryProvider(pynvml_module=fake, cuda_uuid_lookup=None)
        assert provider.is_available()[0]
        provider.sample("cuda:0")
        provider.close()
    assert fake.shutdown_calls == 3


def test_shutdown_failure_raises():
    provider = NvmlTelemetryProvider(
        pynvml_module=FakePynvml(fail_shutdown=True),
        cuda_uuid_lookup=None,
    )
    assert provider.is_available()[0]
    with pytest.raises(TelemetryError, match="shutdown failed"):
        provider.close()


def test_resolve_falls_back_when_nvml_unavailable():
    provider = resolve_telemetry_provider("cuda:0", pynvml_module=FakePynvml(fail_init=True))
    ok, reason = provider.is_available()
    assert ok is False
    assert reason is not None


def test_engine_with_fake_nvml_on_cuda_config():
    # Use FakeWorkload so we don't need real torch; device is cuda for telemetry routing.
    fake_nvml = FakePynvml()
    provider = NvmlTelemetryProvider(pynvml_module=fake_nvml, cuda_uuid_lookup=None)

    config = BenchmarkConfig(
        workload_id=SYNTHETIC_MATMUL_ID,
        backend=BackendKind.CPU,  # engine doesn't require matching backend for telemetry device
        device="cuda:0",
        batch_size=1,
        warmup_iterations=1,
        measurement_iterations=4,
        seed=0,
        telemetry_enabled=True,
        telemetry_interval_ms=1,  # every tick with large clock steps
        timing_method=TimingMethod.HOST_WALL,
    )
    # BenchmarkConfig allows cuda device with CPU backend from device_class perspective —
    # actually CPU backend create_workload would reject. Use FakeWorkload directly.
    spec = build_synthetic_matmul_spec(matrix_size=4)
    # Config validation: device cuda is fine; backend CPU is fine at config level.
    workload = FakeWorkload(spec)
    clock = FakeClock(step_ns=5_000_000)  # 5ms steps
    result = BenchmarkEngine(clock=clock).run(
        config,
        workload,
        telemetry_provider=provider,
        utc_now=lambda: datetime(2026, 6, 1, tzinfo=UTC),
    )
    assert result.accounting.completed == 4
    assert result.telemetry_provider == "nvml"
    assert result.telemetry_interval_ms == 1
    assert len(result.telemetry_samples) >= 2
    assert all(s.availability is MetricAvailability.AVAILABLE for s in result.telemetry_samples)
    # Warmup should not be the only phase — samples exist from measurement window.
    assert result.latency.sample_count == 4
    assert fake_nvml.shutdown_calls == 1


def test_cuda_available_nvml_unavailable_still_benchmarks():
    config = BenchmarkConfig(
        workload_id=SYNTHETIC_MATMUL_ID,
        backend=BackendKind.CPU,
        device="cpu",
        batch_size=1,
        warmup_iterations=0,
        measurement_iterations=2,
        telemetry_enabled=True,
        timing_method=TimingMethod.HOST_WALL,
    )
    # Inject unavailable NVML-style provider while running CPU workload.
    from inference_bench.telemetry import UnavailableTelemetryProvider

    provider = UnavailableTelemetryProvider("nvml_missing")
    workload = CpuBackendAdapter().create_workload(
        build_synthetic_matmul_spec(matrix_size=4), config
    )
    result = BenchmarkEngine(clock=FakeClock()).run(config, workload, telemetry_provider=provider)
    assert result.accounting.completed == 2
    assert any(w.code == "telemetry_unavailable" for w in result.warnings)


def test_bytes_name_and_uuid_decoding():
    raw_uuid = b"GPU-00000000-0000-0000-0000-00000000beef"
    fake = FakePynvml(name=b"Tesla T4", uuid=raw_uuid)
    provider = NvmlTelemetryProvider(pynvml_module=fake, cuda_uuid_lookup=None)
    sample = provider.sample("cuda:0")
    assert sample.device_name == "Tesla T4"
    assert sample.device_uuid == "GPU-00000000-0000-0000-0000-00000000beef"
    provider.close()


def test_zero_gpu_count_unavailable():
    provider = NvmlTelemetryProvider(
        pynvml_module=FakePynvml(device_count=0),
        cuda_uuid_lookup=None,
    )
    ok, reason = provider.is_available()
    assert ok is False
    assert "zero" in (reason or "").lower()
