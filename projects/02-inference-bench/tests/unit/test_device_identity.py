"""Deterministic CUDA↔NVML identity correlation tests (M10; fake providers only)."""

from __future__ import annotations

import pytest
from tests.unit.fake_pynvml import FakePynvml

from inference_bench.device_identity import (
    normalise_gpu_uuid,
    parse_cuda_visible_devices,
    resolve_nvml_device,
)
from inference_bench.errors import DeviceUnavailableError
from inference_bench.nvml_telemetry import NvmlTelemetryProvider

UUID_A = "GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
UUID_B = "GPU-bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
UUID_C = "GPU-cccccccc-cccc-cccc-cccc-cccccccccccc"


def _read_uuid(nvml: FakePynvml, handle: object) -> str | None:
    return nvml.nvmlDeviceGetUUID(handle)


def test_normalise_gpu_uuid():
    assert normalise_gpu_uuid(UUID_A) == "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
    assert normalise_gpu_uuid("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa") == (
        "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
    )
    assert normalise_gpu_uuid("not-a-uuid") is None
    assert normalise_gpu_uuid(None) is None


def test_parse_cuda_visible_devices():
    assert parse_cuda_visible_devices(None) == ("unset", ())
    assert parse_cuda_visible_devices("") == ("empty", ())
    assert parse_cuda_visible_devices("1,0") == ("entries", ("1", "0"))
    assert parse_cuda_visible_devices(UUID_B) == ("entries", (UUID_B,))


def test_match_by_cuda_uuid():
    fake = FakePynvml(
        device_count=2,
        uuids=[UUID_A, UUID_B],
        names=["GPU-A", "GPU-B"],
    )
    fake.nvmlInit()
    resolution = resolve_nvml_device(
        logical_index=0,
        nvml=fake,
        read_uuid=_read_uuid,
        cuda_visible_devices=None,
        cuda_uuid_lookup=lambda _i: UUID_B,
    )
    assert resolution.ok is True
    assert resolution.method == "uuid"
    assert resolution.nvml_index == 1
    assert resolution.handle.index == 1


def test_cvd_index_remapping():
    fake = FakePynvml(
        device_count=2,
        uuids=[UUID_A, UUID_B],
        names=["GPU-A", "GPU-B"],
    )
    fake.nvmlInit()
    resolution = resolve_nvml_device(
        logical_index=0,
        nvml=fake,
        read_uuid=_read_uuid,
        cuda_visible_devices="1,0",
        cuda_uuid_lookup=None,
    )
    assert resolution.ok is True
    assert resolution.method == "cuda_visible_devices_index"
    assert resolution.nvml_index == 1


def test_cvd_uuid_token():
    fake = FakePynvml(device_count=2, uuids=[UUID_A, UUID_B])
    fake.nvmlInit()
    resolution = resolve_nvml_device(
        logical_index=0,
        nvml=fake,
        read_uuid=_read_uuid,
        cuda_visible_devices=UUID_B,
        cuda_uuid_lookup=None,
    )
    assert resolution.ok is True
    assert resolution.nvml_index == 1
    assert resolution.method == "uuid"


def test_missing_uuid_information_multi_gpu_refuses_index_equality():
    fake = FakePynvml(device_count=2, uuids=[UUID_A, UUID_B])
    fake.nvmlInit()
    resolution = resolve_nvml_device(
        logical_index=0,
        nvml=fake,
        read_uuid=_read_uuid,
        cuda_visible_devices=None,
        cuda_uuid_lookup=None,
    )
    assert resolution.ok is False
    assert "ambiguous" in (resolution.reason or "")


def test_single_gpu_without_uuid_is_safe():
    fake = FakePynvml(device_count=1, uuids=[UUID_A])
    fake.nvmlInit()
    resolution = resolve_nvml_device(
        logical_index=0,
        nvml=fake,
        read_uuid=_read_uuid,
        cuda_visible_devices=None,
        cuda_uuid_lookup=None,
    )
    assert resolution.ok is True
    assert resolution.method == "single_nvml_device"
    assert resolution.nvml_index == 0


def test_no_matching_nvml_device_for_uuid():
    fake = FakePynvml(device_count=1, uuids=[UUID_A])
    fake.nvmlInit()
    resolution = resolve_nvml_device(
        logical_index=0,
        nvml=fake,
        read_uuid=_read_uuid,
        cuda_uuid_lookup=lambda _i: UUID_C,
    )
    assert resolution.ok is False
    assert "no_nvml_device_for_uuid" in (resolution.reason or "")


def test_nvml_unavailable_inventory():
    fake = FakePynvml(device_count=0)
    fake.nvmlInit()
    resolution = resolve_nvml_device(
        logical_index=0,
        nvml=fake,
        read_uuid=_read_uuid,
        cuda_uuid_lookup=None,
    )
    assert resolution.ok is False
    assert resolution.reason == "nvml_zero_devices"


def test_cuda_uuid_lookup_failure():
    fake = FakePynvml(device_count=1, uuids=[UUID_A])
    fake.nvmlInit()

    def boom(_index: int) -> str | None:
        raise RuntimeError("props failed")

    resolution = resolve_nvml_device(
        logical_index=0,
        nvml=fake,
        read_uuid=_read_uuid,
        cuda_uuid_lookup=boom,
    )
    assert resolution.ok is False
    assert "cuda_uuid_lookup_failed" in (resolution.reason or "")


def test_provider_samples_remapped_physical_gpu():
    fake = FakePynvml(
        device_count=2,
        uuids=[UUID_A, UUID_B],
        names=["GPU-A", "GPU-B"],
    )
    provider = NvmlTelemetryProvider(
        pynvml_module=fake,
        cuda_uuid_lookup=None,
        cuda_visible_devices="1",
    )
    sample = provider.sample("cuda:0")
    assert sample.device_uuid == UUID_B
    assert sample.device_name == "GPU-B"
    assert fake.handle_requests[-1] == 1
    provider.close()


def test_provider_refuses_ambiguous_multi_gpu_without_identity():
    fake = FakePynvml(device_count=2, uuids=[UUID_A, UUID_B])
    provider = NvmlTelemetryProvider(
        pynvml_module=fake,
        cuda_uuid_lookup=None,
        cuda_visible_devices=None,
    )
    with pytest.raises(DeviceUnavailableError, match="ambiguous"):
        provider.sample("cuda:0")
    provider.close()


def test_provider_uuid_match_across_logical_ordinal():
    fake = FakePynvml(device_count=2, uuids=[UUID_A, UUID_B], names=["A", "B"])
    provider = NvmlTelemetryProvider(
        pynvml_module=fake,
        cuda_uuid_lookup=lambda index: UUID_A if index == 0 else UUID_B,
        cuda_visible_devices="1,0",  # would remap, but UUID wins
    )
    sample = provider.sample("cuda:0")
    assert sample.device_uuid == UUID_A
    assert sample.device_name == "A"
    provider.close()


def test_empty_cvd_fails():
    fake = FakePynvml(device_count=1, uuids=[UUID_A])
    fake.nvmlInit()
    resolution = resolve_nvml_device(
        logical_index=0,
        nvml=fake,
        read_uuid=_read_uuid,
        cuda_visible_devices="",
        cuda_uuid_lookup=None,
    )
    assert resolution.ok is False
    assert resolution.reason == "cuda_visible_devices_empty"


def test_negative_logical_index():
    fake = FakePynvml(device_count=1, uuids=[UUID_A])
    fake.nvmlInit()
    resolution = resolve_nvml_device(
        logical_index=-1,
        nvml=fake,
        read_uuid=_read_uuid,
        cuda_uuid_lookup=None,
    )
    assert resolution.ok is False
    assert "negative_logical_index" in (resolution.reason or "")


def test_cvd_logical_out_of_range_and_bad_token():
    fake = FakePynvml(device_count=2, uuids=[UUID_A, UUID_B])
    fake.nvmlInit()
    out = resolve_nvml_device(
        logical_index=2,
        nvml=fake,
        read_uuid=_read_uuid,
        cuda_visible_devices="0,1",
        cuda_uuid_lookup=None,
    )
    assert out.ok is False
    assert "logical_index_out_of_cvd_range" in (out.reason or "")

    bad = resolve_nvml_device(
        logical_index=0,
        nvml=fake,
        read_uuid=_read_uuid,
        cuda_visible_devices="MIG-not-supported",
        cuda_uuid_lookup=None,
    )
    assert bad.ok is False
    assert "unsupported_cuda_visible_devices_token" in (bad.reason or "")

    missing_phys = resolve_nvml_device(
        logical_index=0,
        nvml=fake,
        read_uuid=_read_uuid,
        cuda_visible_devices="9",
        cuda_uuid_lookup=None,
    )
    assert missing_phys.ok is False
    assert "cvd_physical_index_out_of_range" in (missing_phys.reason or "")


def test_single_gpu_rejects_nonzero_logical_without_uuid():
    fake = FakePynvml(device_count=1, uuids=[UUID_A])
    fake.nvmlInit()
    resolution = resolve_nvml_device(
        logical_index=1,
        nvml=fake,
        read_uuid=_read_uuid,
        cuda_visible_devices=None,
        cuda_uuid_lookup=None,
    )
    assert resolution.ok is False
    assert "only_physical_0_safe_when_single_gpu" in (resolution.reason or "")


def test_ambiguous_duplicate_nvml_uuids():
    fake = FakePynvml(device_count=2, uuids=[UUID_A, UUID_A])
    fake.nvmlInit()
    resolution = resolve_nvml_device(
        logical_index=0,
        nvml=fake,
        read_uuid=_read_uuid,
        cuda_uuid_lookup=lambda _i: UUID_A,
    )
    assert resolution.ok is False
    assert "ambiguous_nvml_uuid_match" in (resolution.reason or "")


def test_lookup_torch_cuda_uuid_without_torch(monkeypatch: pytest.MonkeyPatch):
    import builtins

    from inference_bench import device_identity as di

    real_import = builtins.__import__

    def guarded(name: str, *args: object, **kwargs: object) -> object:
        if name == "torch":
            raise ImportError("no torch")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    assert di.lookup_torch_cuda_uuid(0) is None
