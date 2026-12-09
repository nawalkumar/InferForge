"""Synthetic workload unit tests (FR-11, AC-FR-11)."""

from __future__ import annotations

import pytest

from inference_bench.errors import ConfigurationError, UnsupportedDeviceError, WorkloadError
from inference_bench.workloads import (
    SYNTHETIC_MATMUL_ID,
    SYNTHETIC_MATMUL_VERSION,
    SyntheticMatmulCpuWorkload,
    build_synthetic_matmul_spec,
)


def test_build_spec_identity_and_parameters():
    spec = build_synthetic_matmul_spec(batch_size=2, matrix_size=8, seed=7)
    assert spec.workload_id == SYNTHETIC_MATMUL_ID
    assert spec.workload_version == SYNTHETIC_MATMUL_VERSION
    assert spec.batch_size == 2
    assert spec.input_shape == [2, 8, 8]
    assert spec.parameters["op"] == "matmul"
    assert spec.parameters["matrix_size"] == 8
    assert spec.parameters["implementation"] == "stdlib"


def test_build_spec_rejects_invalid_sizes():
    with pytest.raises(ConfigurationError):
        build_synthetic_matmul_spec(batch_size=0)
    with pytest.raises(ConfigurationError):
        build_synthetic_matmul_spec(matrix_size=0)


def test_cpu_workload_prepare_invoke_cleanup_lifecycle():
    spec = build_synthetic_matmul_spec(matrix_size=4, seed=1)
    workload = SyntheticMatmulCpuWorkload(spec)
    workload.prepare(batch_size=2, device="cpu", seed=1)
    out1 = workload.invoke()
    assert len(out1) == 2
    assert len(out1[0]) == 4
    workload.synchronize()  # no-op
    workload.cleanup()
    with pytest.raises(WorkloadError, match="before prepare"):
        workload.invoke()


def test_cpu_workload_deterministic_for_seed():
    spec = build_synthetic_matmul_spec(matrix_size=5, seed=99)
    w1 = SyntheticMatmulCpuWorkload(spec)
    w2 = SyntheticMatmulCpuWorkload(spec)
    w1.prepare(1, "cpu", 99)
    w2.prepare(1, "cpu", 99)
    assert w1.invoke() == w2.invoke()


def test_cpu_workload_rejects_cuda_device():
    workload = SyntheticMatmulCpuWorkload(build_synthetic_matmul_spec())
    with pytest.raises(UnsupportedDeviceError):
        workload.prepare(1, "cuda:0", 0)


def test_cpu_workload_wrong_id():
    from inference_bench.domain import WorkloadSpec

    bad = WorkloadSpec(
        workload_id="other",
        display_name="x",
        workload_version="1",
        input_shape=[1],
        batch_size=1,
        precision=None,
        seed=0,
    )
    with pytest.raises(ConfigurationError):
        SyntheticMatmulCpuWorkload(bad)


def test_matrix_size_from_input_shape_fallback():
    from inference_bench.domain import WorkloadSpec
    from inference_bench.workloads import matrix_size_from_spec

    spec = WorkloadSpec(
        workload_id=SYNTHETIC_MATMUL_ID,
        display_name="x",
        workload_version="1.0.0",
        input_shape=[1, 7, 7],
        batch_size=1,
        precision=None,
        seed=0,
        parameters={"op": "matmul"},
    )
    assert matrix_size_from_spec(spec) == 7


def test_matrix_size_rejects_invalid_parameter():
    from inference_bench.domain import WorkloadSpec
    from inference_bench.workloads import matrix_size_from_spec

    spec = WorkloadSpec(
        workload_id=SYNTHETIC_MATMUL_ID,
        display_name="x",
        workload_version="1.0.0",
        input_shape=[1],
        batch_size=1,
        precision=None,
        seed=0,
        parameters={"matrix_size": "big"},
    )
    with pytest.raises(ConfigurationError):
        matrix_size_from_spec(spec)

    spec2 = WorkloadSpec(
        workload_id=SYNTHETIC_MATMUL_ID,
        display_name="x",
        workload_version="1.0.0",
        input_shape=[1],
        batch_size=1,
        precision=None,
        seed=0,
        parameters={"matrix_size": 0},
    )
    with pytest.raises(ConfigurationError):
        matrix_size_from_spec(spec2)


def test_prepare_rejects_bad_batch_size():
    workload = SyntheticMatmulCpuWorkload(build_synthetic_matmul_spec())
    with pytest.raises(ConfigurationError):
        workload.prepare(0, "cpu", 0)
