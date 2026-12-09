"""Optional PyTorch CUDA backend tests using injectable fakes (no real GPU)."""

from __future__ import annotations

import importlib
import sys

import pytest
from tests.unit.fake_torch import FakeTorch
from tests.unit.fakes import FakeClock

from inference_bench.backends import resolve_backend
from inference_bench.domain import BackendKind, BenchmarkConfig, TimingMethod
from inference_bench.engine import BenchmarkEngine
from inference_bench.errors import (
    BackendUnavailableError,
    ConfigurationError,
    DeviceUnavailableError,
    UnsupportedDeviceError,
    WorkloadError,
)
from inference_bench.pytorch_backend import (
    PytorchCudaBackendAdapter,
    SyntheticMatmulCudaWorkload,
    _load_torch,
    _parse_cuda_index,
)
from inference_bench.workloads import SYNTHETIC_MATMUL_ID, build_synthetic_matmul_spec


def _cuda_config(**overrides: object) -> BenchmarkConfig:
    base = {
        "workload_id": SYNTHETIC_MATMUL_ID,
        "backend": BackendKind.PYTORCH_CUDA,
        "device": "cuda:0",
        "batch_size": 1,
        "warmup_iterations": 0,
        "measurement_iterations": 2,
        "concurrency": 1,
        "timing_method": TimingMethod.HOST_WALL,
        "seed": 1,
    }
    base.update(overrides)
    return BenchmarkConfig(**base)  # type: ignore[arg-type]


def test_parse_cuda_index():
    assert _parse_cuda_index("cuda") == 0
    assert _parse_cuda_index("cuda:1") == 1
    with pytest.raises(UnsupportedDeviceError):
        _parse_cuda_index("cpu")
    with pytest.raises(UnsupportedDeviceError):
        _parse_cuda_index("cuda:x")


def test_torch_unavailable_raises_actionable_error(monkeypatch: pytest.MonkeyPatch):
    def _boom() -> None:
        raise ImportError("No module named torch")

    monkeypatch.setitem(sys.modules, "torch", None)
    # Force import failure path inside _load_torch with no injectable module.
    import builtins

    real_import = builtins.__import__

    def fake_import(name: str, *args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        if name == "torch":
            raise ImportError("No module named torch")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(BackendUnavailableError, match="PyTorch is not installed"):
        _load_torch(None)


def test_capabilities_when_cuda_unavailable():
    torch = FakeTorch(available=False, device_count=0)
    caps = PytorchCudaBackendAdapter(torch_module=torch).capabilities()
    assert caps.available is False
    assert "CUDA is not available" in (caps.reason or "")


def test_capabilities_when_cuda_available():
    torch = FakeTorch(available=True, device_count=2)
    caps = PytorchCudaBackendAdapter(torch_module=torch).capabilities()
    assert caps.available is True
    assert caps.devices == ("cuda:0", "cuda:1")
    assert caps.supports_device_event_timing is False


def test_no_cpu_fallback_for_cpu_device_string():
    torch = FakeTorch(available=True, device_count=1)
    adapter = PytorchCudaBackendAdapter(torch_module=torch)
    with pytest.raises(UnsupportedDeviceError, match="CUDA device"):
        adapter.create_workload(build_synthetic_matmul_spec(), _cuda_config(device="cpu"))


def test_invalid_device_index():
    torch = FakeTorch(available=True, device_count=1)
    adapter = PytorchCudaBackendAdapter(torch_module=torch)
    with pytest.raises(DeviceUnavailableError, match="out of range"):
        adapter.create_workload(build_synthetic_matmul_spec(), _cuda_config(device="cuda:5"))


def test_device_initialization_failure():
    torch = FakeTorch(available=True, device_count=1, fail_device=True)
    adapter = PytorchCudaBackendAdapter(torch_module=torch)
    with pytest.raises(DeviceUnavailableError, match="failed to select"):
        adapter.create_workload(build_synthetic_matmul_spec(), _cuda_config())


def test_create_workload_and_sync_cleanup():
    torch = FakeTorch(available=True, device_count=1)
    adapter = PytorchCudaBackendAdapter(torch_module=torch)
    workload = adapter.create_workload(build_synthetic_matmul_spec(matrix_size=4), _cuda_config())
    assert isinstance(workload, SyntheticMatmulCudaWorkload)
    workload.prepare(1, "cuda:0", 1)
    workload.invoke()
    workload.synchronize()
    assert torch.cuda.sync_calls == 1
    workload.cleanup()
    with pytest.raises(WorkloadError, match="before prepare"):
        workload.invoke()


def test_sync_failure_propagates():
    torch = FakeTorch(available=True, device_count=1, fail_sync=True)
    workload = PytorchCudaBackendAdapter(torch_module=torch).create_workload(
        build_synthetic_matmul_spec(matrix_size=2), _cuda_config()
    )
    workload.prepare(1, "cuda:0", 0)
    with pytest.raises(WorkloadError, match="synchronize failed"):
        workload.synchronize()


def test_invoke_failure_propagates():
    torch = FakeTorch(available=True, device_count=1)
    torch.fail_matmul = True
    workload = PytorchCudaBackendAdapter(torch_module=torch).create_workload(
        build_synthetic_matmul_spec(matrix_size=2), _cuda_config()
    )
    workload.prepare(1, "cuda:0", 0)
    with pytest.raises(WorkloadError, match="matmul failed"):
        workload.invoke()


def test_engine_integration_with_fake_cuda():
    torch = FakeTorch(available=True, device_count=1)
    config = _cuda_config(warmup_iterations=1, measurement_iterations=3)
    spec = build_synthetic_matmul_spec(matrix_size=4, seed=1)
    # Spec parameters still say stdlib; CUDA path ignores implementation label for compute.
    workload = resolve_backend(BackendKind.PYTORCH_CUDA, torch_module=torch).create_workload(
        spec, config
    )
    result = BenchmarkEngine(clock=FakeClock(step_ns=2_000_000)).run(config, workload)
    assert result.accounting.offered == 3
    assert result.accounting.completed == 3
    assert torch.cuda.sync_calls >= 1 + 3 + 1  # warmup + measurement + pre-window
    assert result.timing_method is TimingMethod.HOST_WALL


def test_unavailable_backend_via_capabilities_create():
    torch = FakeTorch(available=False)
    adapter = PytorchCudaBackendAdapter(torch_module=torch)
    with pytest.raises(BackendUnavailableError):
        adapter.create_workload(build_synthetic_matmul_spec(), _cuda_config())


def test_resolve_backend_lazy_import_does_not_require_real_torch():
    # Resolving with an injectable module never needs a real torch install.
    adapter = resolve_backend(BackendKind.PYTORCH_CUDA, torch_module=FakeTorch())
    assert adapter.kind is BackendKind.PYTORCH_CUDA


def test_pytorch_backend_module_import_without_torch():
    # Re-import module; it must not require torch at import time.
    mod = importlib.import_module("inference_bench.pytorch_backend")
    assert hasattr(mod, "PytorchCudaBackendAdapter")


def test_prepare_tensor_init_failure():
    torch = FakeTorch(available=True, device_count=1)
    torch.fail_randn = True
    workload = PytorchCudaBackendAdapter(torch_module=torch).create_workload(
        build_synthetic_matmul_spec(matrix_size=2), _cuda_config()
    )
    with pytest.raises(WorkloadError, match="failed to initialize"):
        workload.prepare(1, "cuda:0", 0)


def test_capabilities_device_count_failure():
    torch = FakeTorch(available=True, device_count=1, fail_count=True)
    caps = PytorchCudaBackendAdapter(torch_module=torch).capabilities()
    assert caps.available is False
    assert "device count" in (caps.reason or "")


def test_capabilities_zero_devices():
    torch = FakeTorch(available=True, device_count=0)
    caps = PytorchCudaBackendAdapter(torch_module=torch).capabilities()
    assert caps.available is False
    assert "zero devices" in (caps.reason or "")


def test_create_rejects_wrong_workload_and_backend_mismatch():
    torch = FakeTorch(available=True, device_count=1)
    adapter = PytorchCudaBackendAdapter(torch_module=torch)
    from inference_bench.domain import WorkloadSpec

    bad = WorkloadSpec(
        workload_id="other",
        display_name="x",
        workload_version="1",
        input_shape=[1],
        batch_size=1,
        precision=None,
        seed=0,
    )
    with pytest.raises(ConfigurationError, match="synthetic-matmul"):
        adapter.create_workload(bad, _cuda_config(workload_id="other"))

    cpu_cfg = _cuda_config()
    object.__setattr__(cpu_cfg, "backend", BackendKind.CPU)
    with pytest.raises(ConfigurationError, match="pytorch_cuda"):
        adapter.create_workload(build_synthetic_matmul_spec(), cpu_cfg)


def test_cuda_workload_prepare_guards():
    torch = FakeTorch(available=True, device_count=1)
    workload = PytorchCudaBackendAdapter(torch_module=torch).create_workload(
        build_synthetic_matmul_spec(matrix_size=2), _cuda_config()
    )
    with pytest.raises(ConfigurationError):
        workload.prepare(0, "cuda:0", 0)
    with pytest.raises(UnsupportedDeviceError):
        workload.prepare(1, "cpu", 0)
