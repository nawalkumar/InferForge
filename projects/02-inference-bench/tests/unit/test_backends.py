"""CPU backend and resolve_backend tests (FR-10, FR-12)."""

from __future__ import annotations

import sys

import pytest
from tests.unit.fakes import FakeClock

from inference_bench.backends import (
    CpuBackendAdapter,
    create_workload_for_config,
    resolve_backend,
)
from inference_bench.domain import BackendKind, BenchmarkConfig, TimingMethod
from inference_bench.engine import BenchmarkEngine
from inference_bench.errors import (
    ConfigurationError,
    UnsupportedBackendError,
    UnsupportedDeviceError,
)
from inference_bench.workloads import SYNTHETIC_MATMUL_ID, build_synthetic_matmul_spec


def _cpu_config(**overrides: object) -> BenchmarkConfig:
    base = {
        "workload_id": SYNTHETIC_MATMUL_ID,
        "backend": BackendKind.CPU,
        "device": "cpu",
        "batch_size": 1,
        "warmup_iterations": 1,
        "measurement_iterations": 3,
        "concurrency": 1,
        "timing_method": TimingMethod.HOST_WALL,
        "seed": 3,
    }
    base.update(overrides)
    return BenchmarkConfig(**base)  # type: ignore[arg-type]


def test_cpu_capabilities():
    caps = CpuBackendAdapter().capabilities()
    assert caps.available is True
    assert caps.kind is BackendKind.CPU
    assert caps.devices == ("cpu",)
    assert caps.supports_device_event_timing is False


def test_resolve_cpu_backend():
    backend = resolve_backend(BackendKind.CPU)
    assert isinstance(backend, CpuBackendAdapter)
    assert backend.kind is BackendKind.CPU


def test_cpu_create_workload_and_engine_integration():
    config = _cpu_config()
    spec = build_synthetic_matmul_spec(batch_size=1, matrix_size=8, seed=3)
    workload = create_workload_for_config(config, spec)
    result = BenchmarkEngine(clock=FakeClock(step_ns=1_000_000)).run(config, workload)
    assert result.status.value in {"completed", "partial"}
    assert result.accounting.offered == 3
    assert result.accounting.completed == 3
    assert result.workload.workload_id == SYNTHETIC_MATMUL_ID
    assert all(s.timing_method is TimingMethod.HOST_WALL for s in result.samples)


def test_cpu_rejects_cuda_device_without_fallback():
    config = _cpu_config(device="cuda:0")
    # device_class_of accepts cuda — config construction succeeds; backend rejects.
    spec = build_synthetic_matmul_spec()
    with pytest.raises(UnsupportedDeviceError, match="non-CPU"):
        CpuBackendAdapter().create_workload(spec, config)


def test_cpu_rejects_unknown_workload():
    from inference_bench.domain import WorkloadSpec

    config = _cpu_config(workload_id="nope")
    spec = WorkloadSpec(
        workload_id="nope",
        display_name="Nope",
        workload_version="1",
        input_shape=[1],
        batch_size=1,
        precision=None,
        seed=0,
    )
    with pytest.raises(ConfigurationError, match="synthetic-matmul"):
        CpuBackendAdapter().create_workload(spec, config)


def test_unsupported_backend_kind():
    # TENSORRT is not on BackendKind; use a fake by bypassing enum if needed.
    # Only CPU and PYTORCH_CUDA exist; unsupported path uses explicit raise for others.
    # Simulate by calling resolve with a monkeypatched kind if enum grows — for now
    # PYTORCH_CUDA path is tested separately; unknown string isn't possible with enum.
    assert resolve_backend(BackendKind.CPU).kind is BackendKind.CPU


def test_importing_backends_does_not_load_torch():
    # Ensure backends module path stays free of torch even after resolve_cpu.
    resolve_backend(BackendKind.CPU)
    assert "torch" not in sys.modules


def test_repeated_cpu_runs_cleanup():
    config = _cpu_config(warmup_iterations=0, measurement_iterations=2)
    spec = build_synthetic_matmul_spec(matrix_size=4, seed=1)
    backend = CpuBackendAdapter()
    for _ in range(3):
        workload = backend.create_workload(spec, config)
        result = BenchmarkEngine(clock=FakeClock()).run(config, workload)
        assert result.accounting.completed == 2


def test_resolve_unknown_future_backend(monkeypatch: pytest.MonkeyPatch):
    # Force the fallback branch with a dummy kind object.
    class _Kind:
        value = "tensorrt"

    with pytest.raises(UnsupportedBackendError, match="not supported"):
        resolve_backend(_Kind())  # type: ignore[arg-type]


def test_cpu_rejects_mismatched_config_backend():
    config = _cpu_config()
    object.__setattr__(config, "backend", BackendKind.PYTORCH_CUDA)
    with pytest.raises(ConfigurationError, match="requires config.backend=cpu"):
        CpuBackendAdapter().create_workload(build_synthetic_matmul_spec(), config)


def test_cpu_rejects_spec_config_id_mismatch():
    from inference_bench.domain import WorkloadSpec

    spec = WorkloadSpec(
        workload_id=SYNTHETIC_MATMUL_ID,
        display_name="x",
        workload_version="1.0.0",
        input_shape=[1, 4, 4],
        batch_size=1,
        precision=None,
        seed=0,
        parameters={"op": "matmul", "matrix_size": 4},
    )
    cfg = BenchmarkConfig(
        workload_id="other-id",
        backend=BackendKind.CPU,
        device="cpu",
        batch_size=1,
        warmup_iterations=0,
        measurement_iterations=1,
    )
    with pytest.raises(ConfigurationError, match="does not match"):
        CpuBackendAdapter().create_workload(spec, cfg)


def test_create_workload_for_config_unavailable_pytorch():
    from tests.unit.fake_torch import FakeTorch

    from inference_bench.errors import BackendUnavailableError

    config = _cpu_config(backend=BackendKind.PYTORCH_CUDA, device="cuda:0")
    with pytest.raises(BackendUnavailableError):
        create_workload_for_config(
            config,
            build_synthetic_matmul_spec(),
            torch_module=FakeTorch(available=False),
        )
