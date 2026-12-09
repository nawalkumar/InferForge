"""Injectable fake pynvml surface for NVML telemetry unit tests."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any


class FakeNvmlError(Exception):
    pass


class FakePynvml:
    def __init__(
        self,
        *,
        device_count: int = 1,
        fail_init: bool = False,
        fail_shutdown: bool = False,
        fail_count: bool = False,
        fail_handle: bool = False,
        util: float | None = 55.0,
        mem_used: int | None = 1024,
        mem_total: int | None = 2048,
        temperature: float | None = 42.0,
        power_mw: int | None = 50_000,
        name: str | bytes | None = "Fake GPU",
        uuid: str | bytes | None = "GPU-00000000-0000-0000-0000-000000000001",
        uuids: list[str | bytes | None] | None = None,
        names: list[str | bytes | None] | None = None,
        unsupported: set[str] | None = None,
    ) -> None:
        self.device_count = device_count
        self.fail_init = fail_init
        self.fail_shutdown = fail_shutdown
        self.fail_count = fail_count
        self.fail_handle = fail_handle
        self.util = util
        self.mem_used = mem_used
        self.mem_total = mem_total
        self.temperature = temperature
        self.power_mw = power_mw
        self.name = name
        self.uuid = uuid
        if uuids is None:
            self.uuids = [uuid for _ in range(device_count)]
        else:
            self.uuids = list(uuids)
            if len(self.uuids) < device_count:
                raise ValueError("uuids length must be >= device_count")
        if names is None:
            self.names = [name for _ in range(device_count)]
        else:
            self.names = list(names)
            if len(self.names) < device_count:
                raise ValueError("names length must be >= device_count")
        self.unsupported = unsupported or set()
        self.init_calls = 0
        self.shutdown_calls = 0
        self.NVML_TEMPERATURE_GPU = 0
        self.handle_requests: list[int] = []

    def nvmlInit(self) -> None:
        self.init_calls += 1
        if self.fail_init:
            raise FakeNvmlError("init failed")

    def nvmlShutdown(self) -> None:
        self.shutdown_calls += 1
        if self.fail_shutdown:
            raise FakeNvmlError("shutdown failed")

    def nvmlDeviceGetCount(self) -> int:
        if self.fail_count:
            raise FakeNvmlError("count failed")
        return self.device_count

    def nvmlDeviceGetHandleByIndex(self, index: int) -> Any:
        self.handle_requests.append(index)
        if self.fail_handle:
            raise FakeNvmlError("handle failed")
        if index < 0 or index >= self.device_count:
            raise FakeNvmlError("bad index")
        return SimpleNamespace(index=index)

    def nvmlDeviceGetUtilizationRates(self, handle: Any) -> Any:
        if "util" in self.unsupported or self.util is None:
            raise FakeNvmlError("util unsupported")
        return SimpleNamespace(gpu=self.util, memory=10.0)

    def nvmlDeviceGetMemoryInfo(self, handle: Any) -> Any:
        if "memory" in self.unsupported or self.mem_used is None or self.mem_total is None:
            raise FakeNvmlError("memory unsupported")
        return SimpleNamespace(used=self.mem_used, total=self.mem_total)

    def nvmlDeviceGetTemperature(self, handle: Any, sensor: int) -> float:
        if "temperature" in self.unsupported or self.temperature is None:
            raise FakeNvmlError("temperature unsupported")
        return float(self.temperature)

    def nvmlDeviceGetPowerUsage(self, handle: Any) -> int:
        if "power" in self.unsupported or self.power_mw is None:
            raise FakeNvmlError("power unsupported")
        return int(self.power_mw)

    def nvmlDeviceGetName(self, handle: Any) -> str | bytes:
        index = int(handle.index)
        value = self.names[index]
        if "name" in self.unsupported or value is None:
            raise FakeNvmlError("name unsupported")
        return value

    def nvmlDeviceGetUUID(self, handle: Any) -> str | bytes:
        index = int(handle.index)
        value = self.uuids[index]
        if "uuid" in self.unsupported or value is None:
            raise FakeNvmlError("uuid unsupported")
        return value
