"""Deterministic synthetic workloads (M04).

Framework-independent identities and a stdlib CPU matmul implementation.
CUDA tensor variants are created by the optional PyTorch adapter module.
"""

from __future__ import annotations

import random
from typing import Any

from inference_bench.domain import DeviceClass, WorkloadSpec, device_class_of
from inference_bench.errors import ConfigurationError, UnsupportedDeviceError, WorkloadError

SYNTHETIC_MATMUL_ID = "synthetic-matmul"
SYNTHETIC_MATMUL_VERSION = "1.0.0"
SYNTHETIC_MATMUL_DISPLAY = "Synthetic matrix multiply"
DEFAULT_MATRIX_SIZE = 64


def build_synthetic_matmul_spec(
    *,
    batch_size: int = 1,
    matrix_size: int = DEFAULT_MATRIX_SIZE,
    seed: int = 0,
    precision: str | None = None,
) -> WorkloadSpec:
    """Construct the canonical synthetic-matmul workload identity."""
    if batch_size < 1:
        raise ConfigurationError("batch_size must be >= 1")
    if matrix_size < 1:
        raise ConfigurationError("matrix_size must be >= 1")
    return WorkloadSpec(
        workload_id=SYNTHETIC_MATMUL_ID,
        display_name=SYNTHETIC_MATMUL_DISPLAY,
        workload_version=SYNTHETIC_MATMUL_VERSION,
        input_shape=[batch_size, matrix_size, matrix_size],
        batch_size=batch_size,
        precision=precision,
        seed=seed,
        model_fingerprint=None,
        parameters={
            "op": "matmul",
            "matrix_size": matrix_size,
            "implementation": "stdlib",
        },
    )


def matrix_size_from_spec(spec: WorkloadSpec) -> int:
    raw = spec.parameters.get("matrix_size")
    if raw is None and isinstance(spec.input_shape, list) and len(spec.input_shape) >= 3:
        raw = spec.input_shape[2]
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ConfigurationError("synthetic-matmul requires integer parameters.matrix_size")
    if raw < 1:
        raise ConfigurationError("matrix_size must be >= 1")
    return raw


def _require_cpu_device(device: str) -> None:
    if device_class_of(device) is not DeviceClass.CPU:
        raise UnsupportedDeviceError(f"CPU synthetic-matmul requires a CPU device, got {device!r}")


def _make_matrix(rng: random.Random, size: int) -> list[list[float]]:
    return [[rng.random() for _ in range(size)] for _ in range(size)]


def _matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    n = len(a)
    # Square matmul; dimensions validated at prepare time.
    result = [[0.0] * n for _ in range(n)]
    for i in range(n):
        row_a = a[i]
        row_out = result[i]
        for k in range(n):
            aik = row_a[k]
            row_b = b[k]
            for j in range(n):
                row_out[j] += aik * row_b[j]
    return result


class SyntheticMatmulCpuWorkload:
    """Stdlib deterministic matmul workload for ``BackendKind.CPU``.

    ``supports_concurrent_invokes=True``: prepared inputs are treated as
    read-only during ``invoke``; concurrent host threads may call invoke on the
    shared instance (DEC-M06-11). ``_last_outputs`` may race under concurrency
    and must not be relied on by the engine.
    """

    supports_concurrent_invokes: bool = True

    def __init__(self, spec: WorkloadSpec) -> None:
        if spec.workload_id != SYNTHETIC_MATMUL_ID:
            raise ConfigurationError(
                f"SyntheticMatmulCpuWorkload expects workload_id={SYNTHETIC_MATMUL_ID!r}, "
                f"got {spec.workload_id!r}"
            )
        self._spec = spec
        self._matrix_size = matrix_size_from_spec(spec)
        self._prepared = False
        self._inputs: list[tuple[list[list[float]], list[list[float]]]] = []
        self._last_outputs: list[list[list[float]]] | None = None
        self._device: str | None = None
        self._batch_size: int | None = None

    @property
    def spec(self) -> WorkloadSpec:
        return self._spec

    def prepare(self, batch_size: int, device: str, seed: int) -> None:
        if batch_size < 1:
            raise ConfigurationError("batch_size must be >= 1")
        _require_cpu_device(device)
        self.cleanup()
        rng = random.Random(seed)
        self._inputs = [
            (_make_matrix(rng, self._matrix_size), _make_matrix(rng, self._matrix_size))
            for _ in range(batch_size)
        ]
        self._batch_size = batch_size
        self._device = device
        self._prepared = True
        self._last_outputs = None

    def invoke(self) -> Any:
        if not self._prepared:
            raise WorkloadError("synthetic-matmul invoke called before prepare")
        outputs: list[list[list[float]]] = []
        for a, b in self._inputs:
            outputs.append(_matmul(a, b))
        self._last_outputs = outputs
        return outputs

    def synchronize(self) -> None:
        """Host-wall CPU path: synchronization is a no-op."""
        return None

    def cleanup(self) -> None:
        self._inputs = []
        self._last_outputs = None
        self._prepared = False
        self._device = None
        self._batch_size = None
