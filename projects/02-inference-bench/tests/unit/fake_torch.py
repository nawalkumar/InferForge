"""Injectable fake PyTorch surface for CUDA adapter unit tests."""

from __future__ import annotations

from typing import Any


class FakeTensor:
    def __init__(self, shape: tuple[int, ...], device: str) -> None:
        self.shape = shape
        self.device = device


class FakeGenerator:
    def __init__(self, device: str | None = None) -> None:
        self.device = device
        self.seed: int | None = None

    def manual_seed(self, seed: int) -> None:
        self.seed = int(seed)


class FakeCuda:
    def __init__(
        self,
        *,
        available: bool = True,
        device_count: int = 1,
        fail_device: bool = False,
        fail_sync: bool = False,
        fail_count: bool = False,
    ) -> None:
        self._available = available
        self._device_count = device_count
        self.fail_device = fail_device
        self.fail_sync = fail_sync
        self.fail_count = fail_count
        self.sync_calls = 0
        self.selected: list[int] = []

    def is_available(self) -> bool:
        return self._available

    def device_count(self) -> int:
        if self.fail_count:
            raise RuntimeError("device_count failed")
        return self._device_count

    def synchronize(self, device: int | None = None) -> None:
        self.sync_calls += 1
        if self.fail_sync:
            raise RuntimeError("synchronize failed")

    def device(self, index: int) -> None:
        if self.fail_device:
            raise RuntimeError("device select failed")
        if index < 0 or index >= self._device_count:
            raise RuntimeError(f"invalid device {index}")
        self.selected.append(index)


class FakeTorch:
    def __init__(self, **cuda_kwargs: Any) -> None:
        self.cuda = FakeCuda(**cuda_kwargs)
        self.randn_calls = 0
        self.matmul_calls = 0
        self.fail_randn = False
        self.fail_matmul = False

    def Generator(self, device: str | None = None) -> FakeGenerator:
        return FakeGenerator(device=device)

    def randn(
        self,
        shape: tuple[int, ...] | list[int],
        generator: FakeGenerator | None = None,
        device: str | None = None,
    ) -> FakeTensor:
        self.randn_calls += 1
        if self.fail_randn:
            raise RuntimeError("randn failed")
        return FakeTensor(tuple(shape), device or "cuda:0")

    def matmul(self, a: FakeTensor, b: FakeTensor) -> FakeTensor:
        self.matmul_calls += 1
        if self.fail_matmul:
            raise RuntimeError("matmul failed")
        return FakeTensor(a.shape, a.device)
