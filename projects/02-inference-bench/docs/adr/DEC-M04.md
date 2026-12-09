# DEC-M04 — Workloads and backend adapters

**Status:** Accepted for M04 (2026-12-07)

| ID | Decision |
|---|---|
| DEC-M04-01 | Default synthetic workload id is `synthetic-matmul` (stdlib CPU matmul; deterministic for fixed seed). No network or model downloads. |
| DEC-M04-02 | `CpuBackendAdapter` is always available. It accepts only `BackendKind.CPU` with a CPU-class device (`cpu` / `cpu:…`). |
| DEC-M04-03 | `PytorchCudaBackendAdapter` is optional and loaded only via `importlib` when `BackendKind.PYTORCH_CUDA` is requested. PyTorch is never a base dependency and is never imported by `__init__.py`, `domain`, `engine`, `workloads`, or `backends` at module import time. |
| DEC-M04-04 | Requested CUDA backends never fall back to CPU. Missing PyTorch, missing CUDA, or invalid device index raise domain errors before measurement. |
| DEC-M04-05 | M04 timing remains `host_wall` only. CUDA workloads call `torch.cuda.synchronize` at sync boundaries. Device-event timing is deferred (OPT-04). |
| DEC-M04-06 | No TensorRT module. No NVML/telemetry in M04. |
| DEC-M04-07 | Public factory: `inference_bench.backends.resolve_backend(kind)` (+ optional injectable torch module for tests). |
