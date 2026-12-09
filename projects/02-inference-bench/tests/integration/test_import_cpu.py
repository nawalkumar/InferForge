"""CPU-only import and config construction without optional GPU stacks."""

from __future__ import annotations

import sys

import inference_bench
from inference_bench.backends import create_workload_for_config, resolve_backend
from inference_bench.clock import PerfCounterClock
from inference_bench.domain import BackendKind, BenchmarkConfig
from inference_bench.engine import run_benchmark
from inference_bench.statistics import summarize_latency
from inference_bench.workloads import SYNTHETIC_MATMUL_ID, build_synthetic_matmul_spec


def test_import_does_not_load_optional_gpu_modules():
    forbidden = {"torch", "tensorrt", "pynvml", "gpu_system_inspector"}
    loaded = forbidden & set(sys.modules)
    assert not loaded


def test_can_construct_cpu_config():
    cfg = BenchmarkConfig(
        workload_id=SYNTHETIC_MATMUL_ID,
        backend=BackendKind.CPU,
        device="cpu",
        batch_size=1,
        warmup_iterations=0,
        measurement_iterations=3,
    )
    assert cfg.backend is BackendKind.CPU
    assert inference_bench.REPORT_SCHEMA_NAME.startswith("inferforge.inference_bench")


def test_engine_runs_cpu_backend_without_optional_stacks():
    spec = build_synthetic_matmul_spec(batch_size=1, matrix_size=8, seed=0)
    cfg = BenchmarkConfig(
        workload_id=SYNTHETIC_MATMUL_ID,
        backend=BackendKind.CPU,
        device="cpu",
        batch_size=1,
        warmup_iterations=0,
        measurement_iterations=2,
        seed=0,
    )
    workload = create_workload_for_config(cfg, spec)
    result = run_benchmark(cfg, workload, clock=PerfCounterClock())
    assert result.accounting.completed == 2
    assert resolve_backend(BackendKind.CPU).capabilities().available is True
    assert "torch" not in sys.modules
    summary, _ = summarize_latency([1.0, 2.0])
    assert summary.sample_count == 2
