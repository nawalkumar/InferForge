"""Environment metadata collection tests (FR-24 / FR-25)."""

from __future__ import annotations

import sys

from inference_bench.environment import collect_environment_metadata, detect_colab


def test_collect_environment_cpu_optional_fields_null():
    env = collect_environment_metadata()
    assert env.python_version
    assert env.platform
    assert env.architecture
    assert env.package_version
    assert env.gpu_name is None
    assert env.driver_version is None
    assert env.cuda_version is None
    assert env.framework_name is None


def test_collect_environment_accepts_injected_optional_fields():
    env = collect_environment_metadata(
        gpu_name="FakeGPU",
        framework_name="torch",
        framework_version="2.1.0",
        colab=False,
        extra={"note": "unit"},
    )
    assert env.gpu_name == "FakeGPU"
    assert env.framework_name == "torch"
    assert env.framework_version == "2.1.0"
    assert env.colab is False
    assert env.extra["note"] == "unit"


def test_detect_colab_none_outside_colab(monkeypatch):
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    monkeypatch.delenv("COLAB_GPU", raising=False)
    sys.modules.pop("google.colab", None)
    assert detect_colab() is None


def test_detect_colab_from_env(monkeypatch):
    monkeypatch.setenv("COLAB_RELEASE_TAG", "test")
    assert detect_colab() is True
