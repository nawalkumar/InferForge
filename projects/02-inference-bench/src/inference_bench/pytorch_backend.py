"""Optional PyTorch CUDA backend (M04).

This module must not be imported by package ``__init__`` or CPU-only paths.
PyTorch is loaded lazily inside methods (or injected for tests) so importing this
file without torch installed still succeeds.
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
    DeviceUnavailableError,
    UnsupportedDeviceError,
    WorkloadError,
)
from inference_bench.protocols import Workload
from inference_bench.workloads import SYNTHETIC_MATMUL_ID, matrix_size_from_spec


def _load_torch(torch_module: Any | None) -> Any:
    if torch_module is not None:
        return torch_module
    try:
        return importlib.import_module("torch")
    except ImportError as exc:
        raise BackendUnavailableError(
            "PyTorch is not installed. Install an optional torch build to use "
            "backend=pytorch_cuda (InferenceBench does not declare torch as a "
            "base dependency)."
        ) from exc


def _parse_cuda_index(device: str) -> int:
    """Parse ``cuda`` / ``cuda:N`` into a device index."""
    normalized = device.strip().lower()
    if normalized == "cuda":
        return 0
    if normalized.startswith("cuda:"):
        suffix = normalized.split(":", 1)[1]
        if not suffix.isdigit():
            raise UnsupportedDeviceError(
                f"invalid CUDA device string {device!r}; expected cuda or cuda:<index>"
            )
        return int(suffix)
    raise UnsupportedDeviceError(
        f"pytorch_cuda backend requires a CUDA device string, got {device!r}"
    )


class SyntheticMatmulCudaWorkload:
    """PyTorch CUDA matmul workload for ``synthetic-matmul``.

    ``supports_concurrent_invokes=True`` permits host-side concurrent submits.
    That does **not** prove overlapping CUDA kernels; the engine still emits
    ``concurrency_not_gpu_parallelism`` when concurrency > 1.
    """

    supports_concurrent_invokes: bool = True

    def __init__(self, spec: WorkloadSpec, torch_module: Any, device_index: int) -> None:
        if spec.workload_id != SYNTHETIC_MATMUL_ID:
            raise ConfigurationError(
                f"expected workload_id={SYNTHETIC_MATMUL_ID!r}, got {spec.workload_id!r}"
            )
        self._spec = spec
        self._torch = torch_module
        self._device_index = device_index
        self._matrix_size = matrix_size_from_spec(spec)
        self._prepared = False
        self._a: Any | None = None
        self._b: Any | None = None
        self._last: Any | None = None

    @property
    def spec(self) -> WorkloadSpec:
        return self._spec

    def prepare(self, batch_size: int, device: str, seed: int) -> None:
        if batch_size < 1:
            raise ConfigurationError("batch_size must be >= 1")
        if device_class_of(device) is not DeviceClass.CUDA:
            raise UnsupportedDeviceError(
                f"CUDA synthetic-matmul requires a CUDA device, got {device!r}"
            )
        index = _parse_cuda_index(device)
        if index != self._device_index:
            raise ConfigurationError(
                f"prepare device {device!r} does not match adapter device index "
                f"{self._device_index}"
            )
        self.cleanup()
        torch = self._torch
        try:
            generator = torch.Generator(device=f"cuda:{index}")
            generator.manual_seed(int(seed))
            shape = (batch_size, self._matrix_size, self._matrix_size)
            self._a = torch.randn(shape, generator=generator, device=f"cuda:{index}")
            self._b = torch.randn(shape, generator=generator, device=f"cuda:{index}")
        except Exception as exc:
            self.cleanup()
            raise WorkloadError(
                f"failed to initialize CUDA tensors on cuda:{index}: {exc}"
            ) from exc
        self._prepared = True

    def invoke(self) -> Any:
        if not self._prepared or self._a is None or self._b is None:
            raise WorkloadError("CUDA synthetic-matmul invoke called before prepare")
        try:
            self._last = self._torch.matmul(self._a, self._b)
        except Exception as exc:
            raise WorkloadError(f"CUDA matmul failed: {exc}") from exc
        return self._last

    def synchronize(self) -> None:
        try:
            self._torch.cuda.synchronize(self._device_index)
        except Exception as exc:
            raise WorkloadError(f"CUDA synchronize failed: {exc}") from exc

    def cleanup(self) -> None:
        self._a = None
        self._b = None
        self._last = None
        self._prepared = False


class PytorchCudaBackendAdapter:
    """Optional PyTorch CUDA backend with injectable torch module for tests."""

    def __init__(self, torch_module: Any | None = None) -> None:
        self._torch_module = torch_module
        self._torch: Any | None = None

    @property
    def kind(self) -> BackendKind:
        return BackendKind.PYTORCH_CUDA

    def _torch_or_load(self) -> Any:
        if self._torch is None:
            self._torch = _load_torch(self._torch_module)
        return self._torch

    def capabilities(self) -> BackendCapabilities:
        try:
            torch = self._torch_or_load()
        except BackendUnavailableError as exc:
            return BackendCapabilities(
                kind=BackendKind.PYTORCH_CUDA,
                available=False,
                devices=(),
                supports_device_event_timing=False,
                reason=str(exc),
            )

        cuda = getattr(torch, "cuda", None)
        if cuda is None or not callable(getattr(cuda, "is_available", None)):
            return BackendCapabilities(
                kind=BackendKind.PYTORCH_CUDA,
                available=False,
                devices=(),
                supports_device_event_timing=False,
                reason="PyTorch build does not expose torch.cuda",
            )
        if not cuda.is_available():
            return BackendCapabilities(
                kind=BackendKind.PYTORCH_CUDA,
                available=False,
                devices=(),
                supports_device_event_timing=False,
                reason="PyTorch is installed but CUDA is not available",
            )
        try:
            count = int(cuda.device_count())
        except Exception as exc:
            return BackendCapabilities(
                kind=BackendKind.PYTORCH_CUDA,
                available=False,
                devices=(),
                supports_device_event_timing=False,
                reason=f"failed to query CUDA device count: {exc}",
            )
        if count < 1:
            return BackendCapabilities(
                kind=BackendKind.PYTORCH_CUDA,
                available=False,
                devices=(),
                supports_device_event_timing=False,
                reason="CUDA reported zero devices",
            )
        devices = tuple(f"cuda:{i}" for i in range(count))
        return BackendCapabilities(
            kind=BackendKind.PYTORCH_CUDA,
            available=True,
            devices=devices,
            supports_device_event_timing=False,
            reason=None,
        )

    def create_workload(self, spec: WorkloadSpec, config: BenchmarkConfig) -> Workload:
        if config.backend is not BackendKind.PYTORCH_CUDA:
            raise ConfigurationError(
                "PytorchCudaBackendAdapter requires config.backend=pytorch_cuda, "
                f"got {config.backend.value!r}"
            )
        if device_class_of(config.device) is not DeviceClass.CUDA:
            raise UnsupportedDeviceError(
                "pytorch_cuda backend requires a CUDA device (e.g. cuda:0); "
                f"got {config.device!r}. CPU devices must use backend=cpu."
            )
        if spec.workload_id != SYNTHETIC_MATMUL_ID:
            raise ConfigurationError(
                f"pytorch_cuda supports workload_id={SYNTHETIC_MATMUL_ID!r} only in M04; "
                f"got {spec.workload_id!r}"
            )
        if spec.workload_id != config.workload_id:
            raise ConfigurationError(
                "workload spec id does not match config.workload_id: "
                f"{spec.workload_id!r} != {config.workload_id!r}"
            )

        caps = self.capabilities()
        if not caps.available:
            raise BackendUnavailableError(caps.reason or "pytorch_cuda backend is unavailable")

        index = _parse_cuda_index(config.device)
        torch = self._torch_or_load()
        count = int(torch.cuda.device_count())
        if index < 0 or index >= count:
            raise DeviceUnavailableError(
                f"CUDA device index {index} is out of range; "
                f"available devices: {list(caps.devices)}"
            )
        # Ensure the specific device can be selected.
        try:
            torch.cuda.device(index)
        except Exception as exc:
            raise DeviceUnavailableError(
                f"failed to select CUDA device cuda:{index}: {exc}"
            ) from exc

        return SyntheticMatmulCudaWorkload(spec, torch, index)
