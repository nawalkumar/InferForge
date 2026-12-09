"""CUDA logical device ↔ NVML physical device correlation (M10).

Never assume ``cuda:N`` equals NVML index ``N`` when ``CUDA_VISIBLE_DEVICES`` may
remap ordinals. Prefer GPU UUID matching. When identity cannot be established
reliably, correlation fails closed (ambiguous / unavailable) instead of
attaching telemetry from a potentially different GPU.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

CudaUuidLookup = Callable[[int], str | None]

_UUID_BODY = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


def normalise_gpu_uuid(value: str | None) -> str | None:
    """Lower-case UUID body; strip optional ``GPU-`` prefix. Unusable → ``None``."""
    if value is None:
        return None
    text = value.strip().lower()
    if not text:
        return None
    if text.startswith("gpu-"):
        text = text[4:]
    return text if _UUID_BODY.match(text) else None


def parse_cuda_visible_devices(
    raw: str | None,
) -> tuple[Literal["unset", "empty", "entries"], tuple[str, ...]]:
    """Parse ``CUDA_VISIBLE_DEVICES``.

    Returns:
      ``("unset", ())`` when the variable is absent.
      ``("empty", ())`` when set to an empty / whitespace-only string (CUDA sees no devices).
      ``("entries", (...))`` with raw comma-separated tokens (indices or UUID forms).
    """
    if raw is None:
        return "unset", ()
    if raw.strip() == "":
        return "empty", ()
    parts = tuple(part.strip() for part in raw.split(","))
    # CUDA treats a trailing empty token oddly; keep tokens as written after strip.
    return "entries", parts


@dataclass(frozen=True, slots=True)
class NvmlDeviceRecord:
    index: int
    handle: Any
    uuid_raw: str | None
    uuid_norm: str | None


@dataclass(frozen=True, slots=True)
class NvmlResolution:
    """Result of resolving a logical CUDA ordinal to an NVML handle."""

    ok: bool
    handle: Any | None
    nvml_index: int | None
    method: str | None
    reason: str | None
    cuda_uuid: str | None = None
    nvml_uuid: str | None = None


def inventory_nvml_devices(
    nvml: Any,
    *,
    read_uuid: Callable[[Any, Any], str | None],
) -> tuple[NvmlDeviceRecord, ...]:
    count = int(nvml.nvmlDeviceGetCount())
    records: list[NvmlDeviceRecord] = []
    for index in range(count):
        handle = nvml.nvmlDeviceGetHandleByIndex(index)
        raw = read_uuid(nvml, handle)
        records.append(
            NvmlDeviceRecord(
                index=index,
                handle=handle,
                uuid_raw=raw,
                uuid_norm=normalise_gpu_uuid(raw),
            )
        )
    return tuple(records)


def _match_uuid(
    inventory: tuple[NvmlDeviceRecord, ...],
    uuid_norm: str,
) -> NvmlResolution:
    matches = [rec for rec in inventory if rec.uuid_norm == uuid_norm]
    if len(matches) == 1:
        rec = matches[0]
        return NvmlResolution(
            ok=True,
            handle=rec.handle,
            nvml_index=rec.index,
            method="uuid",
            reason=None,
            cuda_uuid=uuid_norm,
            nvml_uuid=rec.uuid_raw,
        )
    if not matches:
        return NvmlResolution(
            ok=False,
            handle=None,
            nvml_index=None,
            method=None,
            reason=f"no_nvml_device_for_uuid:{uuid_norm}",
            cuda_uuid=uuid_norm,
        )
    return NvmlResolution(
        ok=False,
        handle=None,
        nvml_index=None,
        method=None,
        reason=f"ambiguous_nvml_uuid_match:{uuid_norm}:count={len(matches)}",
        cuda_uuid=uuid_norm,
    )


def _resolve_cvd_token(
    token: str,
    inventory: tuple[NvmlDeviceRecord, ...],
) -> NvmlResolution:
    uuid_norm = normalise_gpu_uuid(token)
    if uuid_norm is not None:
        return _match_uuid(inventory, uuid_norm)
    if token.isdigit():
        physical = int(token)
        for rec in inventory:
            if rec.index == physical:
                return NvmlResolution(
                    ok=True,
                    handle=rec.handle,
                    nvml_index=rec.index,
                    method="cuda_visible_devices_index",
                    reason=None,
                    nvml_uuid=rec.uuid_raw,
                )
        return NvmlResolution(
            ok=False,
            handle=None,
            nvml_index=None,
            method=None,
            reason=f"cvd_physical_index_out_of_range:{physical}:count={len(inventory)}",
        )
    return NvmlResolution(
        ok=False,
        handle=None,
        nvml_index=None,
        method=None,
        reason=f"unsupported_cuda_visible_devices_token:{token!r}",
    )


def resolve_nvml_device(
    *,
    logical_index: int,
    nvml: Any,
    read_uuid: Callable[[Any, Any], str | None],
    cuda_visible_devices: str | None = None,
    cuda_uuid_lookup: CudaUuidLookup | None = None,
) -> NvmlResolution:
    """Resolve logical ``cuda:N`` to an NVML handle without unsafe silent remapping."""
    if logical_index < 0:
        return NvmlResolution(
            ok=False,
            handle=None,
            nvml_index=None,
            method=None,
            reason=f"negative_logical_index:{logical_index}",
        )

    try:
        inventory = inventory_nvml_devices(nvml, read_uuid=read_uuid)
    except Exception as exc:  # noqa: BLE001
        return NvmlResolution(
            ok=False,
            handle=None,
            nvml_index=None,
            method=None,
            reason=f"nvml_inventory_failed:{type(exc).__name__}:{exc}",
        )

    if not inventory:
        return NvmlResolution(
            ok=False,
            handle=None,
            nvml_index=None,
            method=None,
            reason="nvml_zero_devices",
        )

    cuda_uuid_raw: str | None = None
    if cuda_uuid_lookup is not None:
        try:
            cuda_uuid_raw = cuda_uuid_lookup(logical_index)
        except Exception as exc:  # noqa: BLE001
            return NvmlResolution(
                ok=False,
                handle=None,
                nvml_index=None,
                method=None,
                reason=f"cuda_uuid_lookup_failed:{type(exc).__name__}:{exc}",
            )

    cuda_uuid_norm = normalise_gpu_uuid(cuda_uuid_raw)
    if cuda_uuid_norm is not None:
        return _match_uuid(inventory, cuda_uuid_norm)

    cvd_raw = (
        cuda_visible_devices
        if cuda_visible_devices is not None
        else os.environ.get("CUDA_VISIBLE_DEVICES")
    )
    kind, entries = parse_cuda_visible_devices(cvd_raw)

    if kind == "empty":
        return NvmlResolution(
            ok=False,
            handle=None,
            nvml_index=None,
            method=None,
            reason="cuda_visible_devices_empty",
        )

    if kind == "entries":
        if logical_index >= len(entries):
            return NvmlResolution(
                ok=False,
                handle=None,
                nvml_index=None,
                method=None,
                reason=(f"logical_index_out_of_cvd_range:{logical_index}:cvd_len={len(entries)}"),
            )
        return _resolve_cvd_token(entries[logical_index], inventory)

    # CVD unset: only safe without UUID when exactly one NVML device exists and
    # the logical ordinal is 0. Multi-GPU index equality is intentionally refused.
    if len(inventory) == 1:
        if logical_index != 0:
            return NvmlResolution(
                ok=False,
                handle=None,
                nvml_index=None,
                method=None,
                reason=(
                    f"logical_index_without_cvd_or_uuid:{logical_index}:"
                    "only_physical_0_safe_when_single_gpu"
                ),
            )
        rec = inventory[0]
        return NvmlResolution(
            ok=True,
            handle=rec.handle,
            nvml_index=rec.index,
            method="single_nvml_device",
            reason=None,
            nvml_uuid=rec.uuid_raw,
        )

    return NvmlResolution(
        ok=False,
        handle=None,
        nvml_index=None,
        method=None,
        reason=(
            "cuda_nvml_identity_ambiguous_without_uuid:"
            f"logical={logical_index}:nvml_count={len(inventory)}"
        ),
    )


def lookup_torch_cuda_uuid(logical_index: int) -> str | None:
    """Best-effort CUDA UUID via optional PyTorch (lazy import)."""
    try:
        torch = __import__("torch")
    except ImportError:
        return None
    cuda = getattr(torch, "cuda", None)
    if cuda is None or not bool(cuda.is_available()):
        return None
    count = int(cuda.device_count())
    if logical_index < 0 or logical_index >= count:
        return None
    props = cuda.get_device_properties(logical_index)
    uuid = getattr(props, "uuid", None)
    if uuid is None:
        return None
    return str(uuid)
