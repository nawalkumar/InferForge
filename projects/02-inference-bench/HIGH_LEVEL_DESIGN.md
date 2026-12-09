# InferForge InferenceBench — High-Level Design

## 1. Purpose

InferForge InferenceBench is a reproducible GPU inference benchmarking and profiling tool. It measures inference behavior under declared workloads and configurations, captures available device telemetry, and produces self-describing reports suitable for repeatable experiments and honest performance comparisons.

It is Project 02 in the InferForge series. Project 01 (GPU System Inspector) is frozen and remains an independent project. Project 02 may consume stable public outputs or interfaces from Project 01, but must not alter Project 01 or depend on its private implementation.

## 2. Goals

1. Measure latency distributions, throughput and request outcomes.
2. Support controlled warmup, repetitions and concurrency.
3. Record GPU/device telemetry when genuinely available.
4. Provide framework adapters, beginning with a small deterministic workload and an optional PyTorch adapter.
5. Export versioned JSON and CSV reports.
6. Compare runs only when their configurations are meaningfully compatible.
7. Work in CPU-only developer environments and validate on Google Colab NVIDIA Tesla T4.

## 3. Non-goals for the first release

- A replacement for NVIDIA Nsight Systems/Compute.
- A general-purpose model serving platform or production inference server.
- Distributed multi-node benchmarking.
- Automatic model downloads or external dataset ingestion.
- Guaranteed TensorRT support on every environment.
- Kernel-level profiling or hardware counter collection unless an optional supported profiler is explicitly implemented and validated.
- Claims of speedup without controlled baseline evidence.

## 4. Users and use cases

### UC-01 — Inspect available capabilities
A developer asks the tool which runtime, GPU, framework and telemetry capabilities are available. The tool reports detected facts and unavailable capabilities with reasons.

### UC-02 — Run a baseline benchmark
A developer selects a synthetic or supported model workload, backend, device, batch size, warmup count and measured iterations. The tool returns latency and throughput metrics with full metadata.

### UC-03 — Measure concurrency
A developer runs a controlled load with a specified concurrency level. The tool reports offered/completed/failed requests, throughput, latency distribution and any queue/wait measurements separately.

### UC-04 — Observe GPU telemetry
During a benchmark, an available telemetry provider samples utilization and memory. Missing telemetry is represented as unavailable, never as zero.

### UC-05 — Export and inspect results
A developer saves a JSON report and optionally a CSV summary for later analysis.

### UC-06 — Compare runs
A developer compares two or more reports. The tool checks compatibility and identifies configuration differences before presenting changes. By default, incompatible fingerprints cause refusal (non-zero exit) with an explicit difference list; an optional force path may still proceed only while listing every difference.

### UC-07 — Validate on Colab T4
A developer runs a documented notebook/workflow on a Colab Tesla T4, saves raw reports and environment metadata, and submits the evidence for owner review.

## 5. System context

```text
                 User / Developer
                        |
                  CLI / Notebook
                        |
                 Application Layer
                        |
        +---------------+----------------+
        |               |                |
   Benchmark        Capability        Report /
   Orchestrator      Discovery        Comparison
        |               |                |
        +---------------+----------------+
                        |
                 Domain Interfaces
                        |
       +----------------+-------------------+
       |                |                   |
 Workload/Backend   Telemetry Provider   Clock/Runtime
       |                |                   |
  Synthetic CPU     Fake Provider       Monotonic clock
  PyTorch CUDA      Optional NVML       Synchronization
  Optional TRT      Other adapters      Runtime metadata
       |
   CPU / GPU Runtime
```

## 6. Major components

- **CLI:** validates user input and invokes application services.
- **Application services:** orchestrate benchmark runs, capability inspection, report export and comparison.
- **Domain models:** represent benchmark configuration, workload identity, measurements, telemetry samples, environment and reports.
- **Benchmark engine:** manages warmup, execution, timing, synchronization and aggregation.
- **Workload adapters:** provide a common interface over synthetic and framework-specific inference workloads.
- **Telemetry providers:** sample device metrics through optional providers such as NVML.
- **Report subsystem:** validates, serializes, exports and compares reports.
- **Environment discovery:** detects runtime versions, hardware and optional capabilities.

## 7. Key design principles

### 7.1 Explicit backend and device
The requested backend/device must be resolved before measurement. If unavailable, fail with a useful error. Do not silently run on CPU when the user requested CUDA.

### 7.2 Separate timing concepts
The report must distinguish:
- host-observed end-to-end latency;
- device-event execution time, if supported;
- queue/wait time, if measured;
- telemetry sampling timestamps.

Do not label host wall time as pure GPU kernel time.

### 7.3 Reproducibility over headline numbers
Every report includes the exact workload and measurement configuration, software environment and hardware identity. Include warmup and repetition counts, batch size, precision, concurrency and timing method.

### 7.4 Optional capabilities
PyTorch, TensorRT, NVML and profiler integrations are optional. Core data models and report handling must not import them unconditionally.

### 7.5 Honest missing data
Unavailable metrics are null/omitted with a reason and capability status. Never use zero to mean unavailable.

## 8. Benchmark methodology

A run has these phases:

1. **Preflight:** validate workload, backend, device and configuration.
2. **Environment capture:** record hardware/runtime/software metadata.
3. **Warmup:** execute configured warmup iterations, excluded from measured statistics.
4. **Measurement:** execute the declared number of iterations/requests.
5. **Synchronization:** apply backend-specific synchronization at documented boundaries.
6. **Telemetry:** sample device metrics during the measurement window where supported.
7. **Aggregation:** calculate latency distribution and throughput.
8. **Validation:** check sample counts and consistency.
9. **Export:** write report atomically to the requested destination.

Percentiles use one documented algorithm consistently. Cursor must choose and document it (for example, a standard quantile definition) and test it. Do not mix percentile algorithms across report versions.

Throughput must state its definition. For a simple sequential workload:
`completed_items / measured_wall_clock_seconds`.
For request-serving/concurrent workloads, report completed requests/s and, where applicable, items/s separately. Do not infer throughput from average latency alone.

## 9. Data flow

1. CLI parses configuration.
2. Application service validates configuration.
3. Capability registry resolves backend and telemetry providers.
4. Workload adapter prepares deterministic inputs.
5. Benchmark engine performs warmup and measurement.
6. Telemetry provider samples metrics independently.
7. Aggregator creates statistics.
8. Report builder attaches environment, workload, configuration and limitations.
9. Serializer validates schema and writes JSON/CSV.
10. Comparison service checks compatibility before comparing.

## 10. Project 01 relationship

- Project 01 remains frozen and independently runnable.
- Project 02 must not import private modules from Project 01.
- Any integration must use a stable public CLI, documented API or explicitly agreed shared contract.
- If no stable interface exists, implement a small local capability abstraction rather than modifying Project 01.
- Do not duplicate or reinterpret Project 01 hardware-validation statuses.
- Project 01's previously owner-approved T4 evidence is not evidence for Project 02.

## 11. Initial repository layout proposal

Cursor must inspect the actual repository first and adapt to its uv workspace conventions. M00 fixed naming: distribution `02-inference-bench`, import `inference_bench`, CLI `inferforge-bench` (not a `packages/`-style `inferforge_*` import). Proposed layout:

```text
projects/
  02-inference-bench/
    pyproject.toml
    README.md
    TRACKER.md
    HIGH_LEVEL_DESIGN.md
    LOW_LEVEL_DESIGN.md
    CURSOR_AUTONOMOUS_EXECUTION.md
    src/
      inferforge_inference_bench/
        __init__.py
        cli/
        application/
        domain/
        engine/
        workloads/
        backends/
        telemetry/
        reporting/
        comparison/
        environment/
    tests/
      unit/
      integration/
      hardware/
    notebooks/
      colab_t4_validation.ipynb
    examples/
    schemas/
    docs/
```

The package name, CLI entry point and workspace configuration are proposals, not permission to alter root configuration without impact analysis.

## 12. Colab Tesla T4 validation strategy

- Use a small deterministic synthetic workload first.
- Record GPU model and available VRAM as observed in that session.
- Record driver, CUDA runtime, Python, PyTorch and optional NVML versions.
- Record all benchmark parameters and raw samples where practical.
- Run warmup separately from measured iterations.
- Capture telemetry only if the provider is available and sampling succeeds.
- Repeat runs and report variation; do not cherry-pick the fastest run.
- Note Colab variability, shared infrastructure and session limits.
- Save JSON reports and logs as artifacts.
- Owner review is required before describing any result as hardware-validated.

## 13. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Colab runtime variability | Repeat runs, record environment, disclose limitations |
| Timing synchronization errors | Backend-specific timing contract and tests |
| Telemetry sampling overhead | Configurable sampling interval and disclosed provider |
| Optional dependency conflicts | Extras and lazy imports |
| Misleading comparisons | Compatibility fingerprint and warnings |
| CPU fallback hides GPU failure | Strict explicit backend/device resolution |
| Project 01 regression | Freeze boundary, Git diff audit and no edits |
| TensorRT unavailable in Colab | Optional capability; no false promise of validation |

## 14. Definition of done

The first release is done when:
- CPU-only tests pass without GPU dependencies;
- a supported backend can run a deterministic inference workload;
- benchmark methodology and metric definitions are documented;
- reports are schema-validated and reproducible;
- comparisons enforce compatibility;
- Colab T4 evidence is captured and owner-reviewed;
- optional/unavailable capabilities are reported honestly;
- Project 01 remains unchanged;
- README and demo instructions work from a clean checkout.
