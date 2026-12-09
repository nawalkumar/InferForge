"""Optional NVML telemetry provider (M05; identity correlation hardened in M10).

``pynvml`` is loaded via ``importlib`` inside methods (or injected for tests).
Importing this module does not require NVML bindings.

CUDA logical ordinals are correlated to NVML devices via UUID and/or
``CUDA_VISIBLE_DEVICES`` (see ``device_identity``). Index equality alone is not
trusted when multiple GPUs are present.
"""

from __future__ import annotations

import importlib
from datetime import UTC, datetime
from typing import Any

from inference_bench.device_identity import (
    CudaUuidLookup,
    lookup_torch_cuda_uuid,
    resolve_nvml_device,
)
from inference_bench.domain import MetricAvailability, TelemetrySample
from inference_bench.errors import DeviceUnavailableError, TelemetryError, UnsupportedDeviceError
from inference_bench.telemetry import PROVIDER_NVML

_UNSET: object = object()


def _parse_cuda_index(device: str) -> int:
    normalized = device.strip().lower()
    if normalized == "cuda":
        return 0
    if normalized.startswith("cuda:"):
        suffix = normalized.split(":", 1)[1]
        if not suffix.isdigit():
            raise UnsupportedDeviceError(f"invalid CUDA device string for NVML: {device!r}")
        return int(suffix)
    raise UnsupportedDeviceError(f"NVML telemetry requires a CUDA device string, got {device!r}")


def _load_pynvml(module: Any | None) -> Any:
    if module is not None:
        return module
    try:
        return importlib.import_module("pynvml")
    except ImportError as exc:
        raise TelemetryError(
            "pynvml is not installed. Install nvidia-ml-py to enable NVML telemetry "
            "(InferenceBench does not declare it as a base dependency)."
        ) from exc


class NvmlTelemetryProvider:
    """NVML-backed GPU telemetry with injectable bindings for tests."""

    def __init__(
        self,
        pynvml_module: Any | None = None,
        *,
        cuda_uuid_lookup: CudaUuidLookup | None | object = _UNSET,
        cuda_visible_devices: str | None = None,
    ) -> None:
        self._injected = pynvml_module
        self._nvml: Any | None = None
        self._owns_init = False
        self._closed = False
        self._init_error: str | None = None
        # Default: lazy torch UUID lookup. Explicit None disables CUDA UUID probing.
        if cuda_uuid_lookup is _UNSET:
            self._cuda_uuid_lookup: CudaUuidLookup | None = lookup_torch_cuda_uuid
        else:
            self._cuda_uuid_lookup = cuda_uuid_lookup  # type: ignore[assignment]
        self._cuda_visible_devices = cuda_visible_devices

    @property
    def name(self) -> str:
        return PROVIDER_NVML

    def _ensure_nvml(self) -> Any:
        if self._closed:
            raise TelemetryError("NVML telemetry provider is closed")
        if self._nvml is not None:
            return self._nvml
        if self._init_error is not None:
            raise TelemetryError(self._init_error)
        try:
            nvml = _load_pynvml(self._injected)
            nvml.nvmlInit()
            self._owns_init = True
            self._nvml = nvml
            return nvml
        except TelemetryError as exc:
            self._init_error = str(exc)
            raise
        except Exception as exc:  # noqa: BLE001
            self._init_error = f"NVML initialization failed: {type(exc).__name__}: {exc}"
            raise TelemetryError(self._init_error) from exc

    def is_available(self) -> tuple[bool, str | None]:
        if self._closed:
            return False, "provider_closed"
        try:
            nvml = self._ensure_nvml()
            count = int(nvml.nvmlDeviceGetCount())
        except TelemetryError as exc:
            return False, str(exc)
        except Exception as exc:  # noqa: BLE001
            return False, f"NVML device count failed: {type(exc).__name__}: {exc}"
        if count < 1:
            return False, "NVML reported zero GPUs"
        return True, None

    def sample(self, device: str) -> TelemetrySample:
        nvml = self._ensure_nvml()
        logical_index = _parse_cuda_index(device)
        resolution = resolve_nvml_device(
            logical_index=logical_index,
            nvml=nvml,
            read_uuid=lambda module, handle: self._read_uuid(module, handle),
            cuda_visible_devices=self._cuda_visible_devices,
            cuda_uuid_lookup=self._cuda_uuid_lookup,
        )
        if not resolution.ok or resolution.handle is None:
            raise DeviceUnavailableError(
                f"cannot correlate {device!r} to an NVML device: "
                f"{resolution.reason or 'unknown_identity_failure'}"
            )
        handle = resolution.handle

        util = self._read_utilization(nvml, handle)
        mem_used, mem_total = self._read_memory(nvml, handle)
        temperature = self._read_temperature(nvml, handle)
        power = self._read_power(nvml, handle)
        name = self._read_name(nvml, handle)
        uuid = self._read_uuid(nvml, handle)

        any_metric = any(
            value is not None for value in (util, mem_used, mem_total, temperature, power)
        )
        if not any_metric:
            return TelemetrySample(
                timestamp_utc=datetime.now(UTC),
                elapsed_ms=0.0,
                provider=PROVIDER_NVML,
                availability=MetricAvailability.ERROR,
                device_name=name,
                device_uuid=uuid,
                unavailable_reason="all_nvml_metrics_failed",
            )
        return TelemetrySample(
            timestamp_utc=datetime.now(UTC),
            elapsed_ms=0.0,
            provider=PROVIDER_NVML,
            availability=MetricAvailability.AVAILABLE,
            gpu_utilization_percent=util,
            memory_used_bytes=mem_used,
            memory_total_bytes=mem_total,
            temperature_c=temperature,
            power_watts=power,
            device_name=name,
            device_uuid=uuid,
            unavailable_reason=None,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._owns_init and self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception as exc:
                raise TelemetryError(f"NVML shutdown failed: {type(exc).__name__}: {exc}") from exc
            finally:
                self._nvml = None
                self._owns_init = False

    def _read_utilization(self, nvml: Any, handle: Any) -> float | None:
        try:
            rates = nvml.nvmlDeviceGetUtilizationRates(handle)
            value = float(rates.gpu)
            if 0.0 <= value <= 100.0:
                return value
            return None
        except Exception:
            return None

    def _read_memory(self, nvml: Any, handle: Any) -> tuple[int | None, int | None]:
        try:
            info = nvml.nvmlDeviceGetMemoryInfo(handle)
            used = int(info.used)
            total = int(info.total)
            if used < 0 or total < 0:
                return None, None
            return used, total
        except Exception:
            return None, None

    def _read_temperature(self, nvml: Any, handle: Any) -> float | None:
        try:
            sensor = getattr(nvml, "NVML_TEMPERATURE_GPU", 0)
            return float(nvml.nvmlDeviceGetTemperature(handle, sensor))
        except Exception:
            return None

    def _read_power(self, nvml: Any, handle: Any) -> float | None:
        try:
            # NVML returns milliwatts.
            return float(nvml.nvmlDeviceGetPowerUsage(handle)) / 1000.0
        except Exception:
            return None

    def _read_name(self, nvml: Any, handle: Any) -> str | None:
        try:
            raw = nvml.nvmlDeviceGetName(handle)
            if isinstance(raw, bytes):
                return raw.decode("utf-8", errors="replace")
            return str(raw)
        except Exception:
            return None

    def _read_uuid(self, nvml: Any, handle: Any) -> str | None:
        try:
            raw = nvml.nvmlDeviceGetUUID(handle)
            if isinstance(raw, bytes):
                return raw.decode("utf-8", errors="replace")
            return str(raw)
        except Exception:
            return None
