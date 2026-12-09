"""Backend adapters and resolution (M04).

CPU backend is always available. PyTorch CUDA is resolved lazily via importlib
and never imported by this module at import time (DEC-M04-03).
"""

from __future__ import annotations

import importlib
from typing import Any

from inference_bench.domain import (
    BackendCapabilities,
    BackendKind,
    BenchmarkConfig,
    DeviceClass,
    WorkloadSpec,
    device_class_of,
)
from inference_bench.errors import (
    BackendUnavailableError,
    ConfigurationError,
    UnsupportedBackendError,
    UnsupportedDeviceError,
)
from inference_bench.protocols import BackendAdapter, Workload
from inference_bench.workloads import (
    SYNTHETIC_MATMUL_ID,
    SyntheticMatmulCpuWorkload,
)


class CpuBackendAdapter:
    """Always-available CPU backend (no optional dependencies)."""

    @property
    def kind(self) -> BackendKind:
        return BackendKind.CPU

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            kind=BackendKind.CPU,
            available=True,
            devices=("cpu",),
            supports_device_event_timing=False,
            reason=None,
        )

    def create_workload(self, spec: WorkloadSpec, config: BenchmarkConfig) -> Workload:
        if config.backend is not BackendKind.CPU:
            raise ConfigurationError(
                f"CpuBackendAdapter requires config.backend=cpu, got {config.backend.value!r}"
            )
        if device_class_of(config.device) is not DeviceClass.CPU:
            raise UnsupportedDeviceError(
                "CPU backend cannot run on a non-CPU device: "
                f"{config.device!r}. Requested CUDA must use backend=pytorch_cuda."
            )
        if spec.workload_id != SYNTHETIC_MATMUL_ID:
            raise ConfigurationError(
                f"CPU backend supports workload_id={SYNTHETIC_MATMUL_ID!r} only in M04; "
                f"got {spec.workload_id!r}"
            )
        if spec.workload_id != config.workload_id:
            raise ConfigurationError(
                "workload spec id does not match config.workload_id: "
                f"{spec.workload_id!r} != {config.workload_id!r}"
            )
        return SyntheticMatmulCpuWorkload(spec)


def resolve_backend(
    kind: BackendKind,
    *,
    torch_module: Any | None = None,
) -> BackendAdapter:
    """Return a backend adapter for ``kind``.

    ``torch_module`` is an optional injectable stand-in used by unit tests; it is
    ignored for the CPU backend.
    """
    if kind is BackendKind.CPU:
        return CpuBackendAdapter()
    if kind is BackendKind.PYTORCH_CUDA:
        module = importlib.import_module("inference_bench.pytorch_backend")
        return module.PytorchCudaBackendAdapter(torch_module=torch_module)
    raise UnsupportedBackendError(
        f"backend {kind.value!r} is not supported in this build "
        "(TensorRT and other adapters are not implemented)"
    )


def create_workload_for_config(
    config: BenchmarkConfig,
    spec: WorkloadSpec,
    *,
    torch_module: Any | None = None,
) -> Workload:
    """Resolve the backend for ``config.backend`` and create a matching workload."""
    backend = resolve_backend(config.backend, torch_module=torch_module)
    caps = backend.capabilities()
    if not caps.available:
        raise BackendUnavailableError(
            caps.reason or f"backend {config.backend.value!r} is unavailable"
        )
    return backend.create_workload(spec, config)
