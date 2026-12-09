"""Environment metadata collection for reports (FR-24 / FR-25).

Uses the standard library only. Optional GPU/framework fields remain null unless
the caller supplies them. Missing optional metadata never fails the run.
"""

from __future__ import annotations

import os
import platform
import sys
from collections.abc import Mapping
from typing import Any

import inference_bench
from inference_bench.domain import EnvironmentMetadata


def detect_colab() -> bool | None:
    """Return True/False when Colab can be detected reliably; otherwise None."""
    if os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU"):
        return True
    if "google.colab" in sys.modules:
        return True
    return None


def collect_environment_metadata(
    *,
    gpu_name: str | None = None,
    gpu_uuid: str | None = None,
    memory_total_bytes: int | None = None,
    driver_version: str | None = None,
    cuda_version: str | None = None,
    framework_name: str | None = None,
    framework_version: str | None = None,
    colab: bool | None = None,
    extra: Mapping[str, str] | None = None,
    package_version: str | None = None,
) -> EnvironmentMetadata:
    """Capture available host/runtime metadata without importing optional GPU stacks.

    Optional identity fields may be injected by callers that already probed a
    backend/telemetry provider. Absence remains ``None`` (FR-25).
    """
    arch = platform.machine() or None
    system = platform.system() or None
    release = platform.release() or ""
    platform_label = system
    if system and release:
        platform_label = f"{system}-{release}"

    return EnvironmentMetadata(
        python_version=platform.python_version(),
        platform=platform_label or platform.platform(),
        architecture=arch or "unknown",
        package_version=package_version or inference_bench.__version__,
        gpu_name=gpu_name,
        gpu_uuid=gpu_uuid,
        memory_total_bytes=memory_total_bytes,
        driver_version=driver_version,
        cuda_version=cuda_version,
        framework_name=framework_name,
        framework_version=framework_version,
        colab=detect_colab() if colab is None else colab,
        extra=dict(extra or {}),
    )


def environment_from_mapping(data: Mapping[str, Any]) -> EnvironmentMetadata:
    """Reconstruct environment metadata from a decoded JSON object."""
    extra_raw = data.get("extra") or {}
    if not isinstance(extra_raw, Mapping):
        raise TypeError("environment.extra must be a mapping")
    return EnvironmentMetadata(
        python_version=str(data["python_version"]),
        platform=str(data["platform"]),
        architecture=str(data["architecture"]),
        package_version=str(data["package_version"]),
        gpu_name=data.get("gpu_name"),
        gpu_uuid=data.get("gpu_uuid"),
        memory_total_bytes=data.get("memory_total_bytes"),
        driver_version=data.get("driver_version"),
        cuda_version=data.get("cuda_version"),
        framework_name=data.get("framework_name"),
        framework_version=data.get("framework_version"),
        colab=data.get("colab"),
        extra={str(k): str(v) for k, v in extra_raw.items()},
    )
