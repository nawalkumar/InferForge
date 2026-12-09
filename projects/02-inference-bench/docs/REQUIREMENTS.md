# InferForge InferenceBench — Requirements

**Project:** InferForge Project 02 (`projects/02-inference-bench/`)  
**Status:** Frozen for M01 (2026-12-07); documentation corrections applied 2026-12-07 (post-audit).  
**Related:** [BENCHMARK_METHODOLOGY.md](BENCHMARK_METHODOLOGY.md), [HIGH_LEVEL_DESIGN.md](../HIGH_LEVEL_DESIGN.md), [LOW_LEVEL_DESIGN.md](../LOW_LEVEL_DESIGN.md), [TRACKER.md](../TRACKER.md)

This document converts the high-level and low-level designs into traceable functional requirements (FR), non-functional requirements (NFR), scope exclusions, optional capabilities, and acceptance criteria. Metric definitions live in [BENCHMARK_METHODOLOGY.md](BENCHMARK_METHODOLOGY.md); this file references them by identifier rather than restating formulas.

## 1. Scope

### 1.1 In scope (first release)

- Run a declared inference benchmark with explicit workload, backend, and device.
- Separate warmup from measured iterations.
- Report latency distribution, throughput, and request outcomes using the frozen methodology.
- Capture optional device telemetry when a provider is genuinely available.
- Support bounded host-side concurrency with explicit request accounting.
- Export versioned JSON (canonical) and CSV (summary) reports.
- Compare compatible reports and explain incompatibilities.
- Work in CPU-only developer environments without CUDA, PyTorch, TensorRT, or an NVIDIA GPU.
- Validate on Google Colab NVIDIA Tesla T4 with owner-reviewed evidence.

### 1.2 Out of scope (first release)

| ID | Exclusion | Rationale |
|---|---|---|
| EX-01 | Replacement for NVIDIA Nsight Systems/Compute | Kernel-level profiling is not the product. |
| EX-02 | Production inference server or model serving platform | Benchmarking tool only. |
| EX-03 | Distributed multi-node benchmarking | Single-host first release. |
| EX-04 | Automatic large model or dataset downloads | Reproducibility and safety; synthetic workloads by default. |
| EX-05 | Guaranteed TensorRT support on every environment | Optional; deferred until implemented and tested. |
| EX-06 | Guaranteed kernel counters / Nsight integration | Optional; not claimed until validated. |
| EX-07 | Speedup claims without controlled baselines | Evidence integrity. |
| EX-08 | Project 01 modification or private-API dependency | Workspace rule and freeze. |
| EX-09 | Silent CUDA→CPU fallback | Explicit backend/device resolution. |
| EX-10 | Treating Project 01 T4 evidence as Project 02 validation | Separate projects and reports. |

### 1.3 Optional capabilities

Optional means: detected at runtime, never required to import the core package, never silently substituted for a requested capability that is missing.

| ID | Capability | First-release expectation |
|---|---|---|
| OPT-01 | PyTorch CUDA (or CPU via PyTorch) adapter | Implement only behind lazy import; fail clearly if requested and unavailable. |
| OPT-02 | NVML telemetry (`pynvml` / `nvidia-ml-py`) | Lazy import; undeclared dependency (M00). Missing → unavailable with reason. |
| OPT-03 | TensorRT adapter | Deferred. Do not ship a stub that implies support. |
| OPT-04 | Device-event timing | Backend-specific; reported separately from host wall time when supported. |
| OPT-05 | Concurrent host-side load | Supported with explicit limitations; does not imply GPU kernel parallelism. |

## 2. Functional requirements

Priority: **MUST** = required for first-release done; **SHOULD** = required unless explicitly deferred with tracker rationale; **MAY** = optional enhancement.

### 2.1 Benchmark execution

| ID | Priority | Requirement | Methodology / notes | Acceptance |
|---|---|---|---|---|
| FR-01 | MUST | Run a benchmark for a declared `workload_id`, `backend`, and `device`. | Preflight fails before measurement if any is invalid or unavailable. | AC-FR-01 |
| FR-02 | MUST | Separate warmup iterations from measured iterations. | Warmup timings are discarded; never enter latency/throughput numerators. | AC-FR-02 |
| FR-03 | MUST | Report latency distribution with `sample_count`, min, mean, median, p50, p95, p99, max, stddev, and `percentile_method`. | [BENCHMARK_METHODOLOGY.md](BENCHMARK_METHODOLOGY.md) §§3–5. | AC-FR-03 |
| FR-04 | MUST | Report throughput with documented numerator, duration, and units. | [BENCHMARK_METHODOLOGY.md](BENCHMARK_METHODOLOGY.md) §6. Never derive throughput solely as `1 / mean_latency`. | AC-FR-04 |
| FR-05 | MUST | Record workload identity, model fingerprint (when applicable), and execution configuration in every report. | Workload contract in this document §5; comparison identity in [BENCHMARK_METHODOLOGY.md](BENCHMARK_METHODOLOGY.md) §10. | AC-FR-05 |
| FR-06 | MUST | Capture device telemetry when a provider is available and enabled; otherwise mark telemetry unavailable with reason. | [BENCHMARK_METHODOLOGY.md](BENCHMARK_METHODOLOGY.md) §8. Never encode unavailable as zero. | AC-FR-06 |
| FR-07 | MUST | Support controlled concurrency with offered/started/completed/failed/timed-out/cancelled/rejected accounting and separate queue-wait when measured. | [BENCHMARK_METHODOLOGY.md](BENCHMARK_METHODOLOGY.md) §7. Host-side scheduler; no false GPU-parallelism claim. | AC-FR-07 |
| FR-08 | MUST | Export versioned JSON (canonical) and CSV (flattened summary) reports. | Schema name `inferforge.inference_bench.report`, version `1.0` at first export. | AC-FR-08 |
| FR-09 | MUST | By default, compare only when the compatibility fingerprint matches; on mismatch, refuse comparison with field-level diffs and a non-zero exit. A force path (FR-23), if implemented, may proceed only while still listing every difference. | [BENCHMARK_METHODOLOGY.md](BENCHMARK_METHODOLOGY.md) §10. | AC-FR-09 |
| FR-10 | MUST | Expose detected capabilities and limitations without silent fallback. | Inspect path and report `warnings` / capability fields. | AC-FR-10 |
| FR-11 | MUST | Provide at least one deterministic synthetic workload usable without network or GPU. | Default offline path for tests and CPU demos. | AC-FR-11 |
| FR-12 | MUST | Resolve requested backend and device before measurement; fail with a domain error if unavailable. | No silent CPU substitution for requested CUDA. | AC-FR-12 |
| FR-13 | MUST | Distinguish host wall latency from device-event latency in the report model; never label host wall as pure GPU kernel time. | [BENCHMARK_METHODOLOGY.md](BENCHMARK_METHODOLOGY.md) §3. | AC-FR-13 |
| FR-14 | MUST | Use monotonic high-resolution host timing for end-to-end durations (`time.perf_counter_ns` or equivalent). | [BENCHMARK_METHODOLOGY.md](BENCHMARK_METHODOLOGY.md) §3.1. | AC-FR-14 |
| FR-15 | MUST | Apply backend synchronization at documented boundaries for the selected timing method. | [BENCHMARK_METHODOLOGY.md](BENCHMARK_METHODOLOGY.md) §9. | AC-FR-15 |
| FR-16 | MUST | Validate configuration at the boundary: `batch_size` ≥ 1; `measurement_iterations` ≥ 1; `concurrency` ≥ 1; `warmup_iterations` ≥ 0; if `telemetry_interval_ms` is supplied it must be ≥ 1; if `timeout_seconds` is supplied it must be > 0. Omitted timeout means no timeout. | [BENCHMARK_METHODOLOGY.md](BENCHMARK_METHODOLOGY.md) §2; LLD §3.2. | AC-FR-16 |
| FR-17 | MUST | Aggregate only valid measured samples; preserve raw samples internally and optionally as report artifacts. | [BENCHMARK_METHODOLOGY.md](BENCHMARK_METHODOLOGY.md) §1 (aggregation), §3.4, §4.6. | AC-FR-17 |
| FR-18 | MUST | Represent unavailable, unsupported, or errored metrics with an availability state and reason; never use numeric zero to mean missing. | [BENCHMARK_METHODOLOGY.md](BENCHMARK_METHODOLOGY.md) §8.2, §13. | AC-FR-18 |
| FR-19 | MUST | Provide a CLI with help, version, inspect, benchmark, report display, and compare. | Entry point `inferforge-bench` (M00 naming). There is no separate `validate` subcommand; config and report validation occur inside `benchmark`, `report`, and `compare` (FR-16, FR-08). | AC-FR-19 |
| FR-20 | MUST | Return non-zero exit codes for invalid input, unsupported requested capability, and failed benchmarks. | Exact code table finalized in M08; usage errors distinct from internal errors. | AC-FR-20 |
| FR-21 | SHOULD | Write reports atomically (temp file then replace) where the filesystem supports it. | Avoid truncated reports on crash. | AC-FR-21 |
| FR-22 | SHOULD | Allow configurable telemetry sampling interval and disclose the interval used in the report. | [BENCHMARK_METHODOLOGY.md](BENCHMARK_METHODOLOGY.md) §8.3, §12. | AC-FR-22 |
| FR-23 | MAY | Offer an explicit force-compare that still lists every fingerprint difference. | Only exception to FR-09 default refusal. Must never hide mismatches. | AC-FR-23 |

### 2.2 Environment and metadata

| ID | Priority | Requirement | Acceptance |
|---|---|---|---|
| FR-24 | MUST | Capture available environment metadata: Python, OS/platform/arch, package version, GPU identity when available, memory, driver, CUDA, framework versions, Colab indicator when reliably detectable. | AC-FR-24 |
| FR-25 | MUST | Not fail a run solely because an optional metadata field is unavailable. | AC-FR-25 |
| FR-26 | MUST | Include methodology identity in reports: timing method, percentile method, stddev definition, warmup and measurement counts, concurrency, batch size, precision, seed. | AC-FR-26 |

### 2.3 Safety and integrity

| ID | Priority | Requirement | Acceptance |
|---|---|---|---|
| FR-27 | MUST | Default workloads and tests require no network access and no large downloads. | AC-FR-27 |
| FR-28 | MUST | Never serialize model weights, input tensors, credentials, or secret environment values into reports. | AC-FR-28 |
| FR-29 | MUST | Release workload/backend/telemetry resources in `finally` (or equivalent) on success and failure. | AC-FR-29 |
| FR-30 | MUST | Bound concurrency and honour configured timeouts; isolate per-request failures so one failure does not erase other outcomes. | AC-FR-30 |

## 3. Non-functional requirements

| ID | Priority | Requirement | Acceptance |
|---|---|---|---|
| NFR-01 | MUST | Core package remains importable and usable in CPU-only environments without CUDA, PyTorch, TensorRT, or NVIDIA GPU. | AC-NFR-01 |
| NFR-02 | MUST | Measurements use monotonic clocks and documented synchronization; clock choice and sync policy appear in the report. | AC-NFR-02 |
| NFR-03 | MUST | Measurement overhead sources that are under user control (telemetry interval, concurrency) are configurable and disclosed. | AC-NFR-03 |
| NFR-04 | MUST | Reports are machine-readable, self-describing, schema-versioned, and round-trippable for the JSON canonical form. | AC-NFR-04 |
| NFR-05 | MUST | Optional dependencies are isolated behind lazy imports; core modules must not import torch, TensorRT, or pynvml at import time. | AC-NFR-05 |
| NFR-06 | MUST | Failures and unavailable metrics are explicit in CLI output, logs, and report fields. | AC-NFR-06 |
| NFR-07 | MUST | Automated tests do not require network access or large model downloads. | AC-NFR-07 |
| NFR-08 | MUST | Project 01 source, tests, packaging, approved evidence, and history remain unchanged by Project 02 work. | AC-NFR-08 |
| NFR-09 | MUST | Runtime dependency set for the first release is empty; test-only deps follow repository conventions (`pytest`, `pytest-cov`, `jsonschema`). | AC-NFR-09 |
| NFR-10 | MUST | Hardware tests are marker-gated (`hardware`), deselected by default, and skipped with an explicit reason when capability is absent. A skip is not a pass. | AC-NFR-10 |
| NFR-11 | SHOULD | Follow repository quality gates: ruff check/format, member pytest, coverage gate ≥ 92% branch when coverage is run, `scripts/check_dependencies.py` from repo root. | AC-NFR-11 |
| NFR-12 | MUST | License is Apache-2.0; distribution classifier includes `Private :: Do Not Upload` until an explicit release decision. | AC-NFR-12 |
| NFR-13 | MUST | No fabricated benchmark values, GPU telemetry, profiler traces, or hardware claims. | AC-NFR-13 |
| NFR-14 | SHOULD | Prefer stdlib and existing workspace tooling; do not add a second CLI framework. | AC-NFR-14 |
| NFR-15 | MUST | Colab T4 results are labelled with environment metadata and remain unvalidated until owner review. | AC-NFR-15 |

## 4. Acceptance criteria

### 4.1 Functional

| ID | Criterion | Verified by |
|---|---|---|
| AC-FR-01 | Declared workload/backend/device runs end-to-end when available; unavailable combinations fail before measurement with a clear error. | Unit + integration (CPU); hardware when requested |
| AC-FR-02 | Warmup iteration count is recorded; warmup samples are absent from latency and throughput calculations. | Unit tests with fixed fake clock/workload |
| AC-FR-03 | Latency summary fields match the frozen inclusive quantile and population stddev algorithms on fixed vectors, including empty and single-sample cases. | Unit tests |
| AC-FR-04 | Throughput equals completed work ÷ measurement window; rejects `1/mean` substitution in tests. | Unit tests |
| AC-FR-05 | Report contains workload_id, workload_version, input_shape, batch_size, precision, seed, and model_fingerprint when applicable. | Schema + integration |
| AC-FR-06 | With fake telemetry, samples appear; with null provider, availability is unavailable with reason and no zero-filled metrics. | Unit tests |
| AC-FR-07 | Concurrent run with `measurement_iterations = N` and `concurrency > 1` offers exactly N measurement-phase requests (unless aborted earlier); records offered/started/completed/failed/timed-out/cancelled/rejected without double-counting in throughput numerators; queue wait separate when measured; docs do not claim GPU kernel parallelism from host concurrency alone. | Unit + docs review |
| AC-FR-08 | JSON validates against schema 1.0; CSV export mode is documented; round-trip JSON preserves required fields. | Unit + integration |
| AC-FR-09 | Compatible reports compare successfully; incompatible fingerprints cause default compare to refuse with field-level diffs and non-zero exit; if force-compare exists, it proceeds only while still listing every difference. | Unit tests |
| AC-FR-10 | `inspect` (or equivalent) lists available and unavailable backends/devices/providers with reasons. | CLI integration |
| AC-FR-11 | Synthetic workload runs offline on CPU with fixed seed producing deterministic timings under a fake clock. | Unit + integration |
| AC-FR-12 | Requesting CUDA when unavailable exits non-zero without producing a CPU result labelled as CUDA. | Integration / hardware-skip path |
| AC-FR-13 | Report schema separates host-wall and device-event timing fields and records `timing_method`. | Schema + unit |
| AC-FR-14 | Engine uses monotonic ns timestamps for durations; wall-clock used only for report `created_at_utc` and telemetry UTC stamps. | Unit + code review |
| AC-FR-15 | Sync boundaries for each timing mode are documented and covered by tests with a sync-recording fake workload. | Unit + methodology |
| AC-FR-16 | Invalid configs rejected before run: `batch_size` ≤ 0, `measurement_iterations` ≤ 0, `concurrency` ≤ 0, `warmup_iterations` < 0, `telemetry_interval_ms` present and ≤ 0, `timeout_seconds` present and ≤ 0. Omitted `timeout_seconds` is accepted and means no timeout. | Unit tests |
| AC-FR-17 | Aggregation ignores warmup and failed samples as defined; optional raw artifact export does not invent samples. | Unit tests |
| AC-FR-18 | Null metrics carry availability + reason; zeros only when a provider returned a genuine zero reading. | Unit tests |
| AC-FR-19 | CLI exposes `--help`, `version`, `inspect`, `benchmark`, `report`, `compare`. | CLI integration |
| AC-FR-20 | Invalid usage and unsupported requested capability yield non-zero exits distinct from success. | CLI integration |
| AC-FR-21 | Interrupted write does not leave a truncated final path when atomic replace is supported. | Unit / integration |
| AC-FR-22 | Report records `telemetry_interval_ms` when telemetry was enabled. | Schema + unit |
| AC-FR-23 | If force-compare exists, output always includes the full difference list. | Unit tests |
| AC-FR-24 | Every report includes an environment block; each optional environment field is either populated or explicitly null/omitted with no fabricated values. | Integration |
| AC-FR-25 | A successful CPU synthetic benchmark where GPU name, driver, CUDA, framework, and Colab indicator are all absent still exits success and yields a schema-valid report (optional metadata absence must not fail the run). | Integration |
| AC-FR-26 | Methodology fields listed in FR-26 appear in every successful or partial report that contains measurements. | Schema |
| AC-FR-27 | Default test and synthetic paths succeed with network disabled (or with no network calls asserted). | Integration boundary test |
| AC-FR-28 | Report fixtures and serializers never embed tensors/weights/secrets. | Unit / boundary |
| AC-FR-29 | Fake workload `cleanup` is always invoked after prepare, including on invoke failure. | Unit tests |
| AC-FR-30 | One failing concurrent request leaves sibling outcomes intact; timeouts counted separately. | Unit tests |

### 4.2 Non-functional

| ID | Criterion | Verified by |
|---|---|---|
| AC-NFR-01 | Importing the package and running synthetic CPU benchmark works without torch/CUDA installed. | Clean CPU env / isolated install when package exists |
| AC-NFR-02 | Report discloses timing method and sync policy identifiers. | Schema + unit |
| AC-NFR-03 | Changing telemetry interval changes disclosed value; concurrency appears in config. | Unit |
| AC-NFR-04 | JSON schema validation and parse-back succeed for golden reports. | Unit + integration |
| AC-NFR-05 | Architecture/boundary test fails if core modules statically import torch, tensorrt, or pynvml. | Unit boundary test |
| AC-NFR-06 | Error paths produce domain errors / non-zero CLI exits and report `errors`/`warnings` as applicable. | Integration |
| AC-NFR-07 | CI/dev default `pytest` (non-hardware) passes offline. | M09 |
| AC-NFR-08 | After each milestone: `git diff --name-only` shows no Project 01 paths modified by Project 02 work. | Tracker integrity check |
| AC-NFR-09 | Project `pyproject.toml` has `dependencies = []` for first release; optional libs undeclared. | Packaging review (M02+) |
| AC-NFR-10 | `pytest -m hardware` is opt-in; skip messages state missing capability. | Test config + hardware suite |
| AC-NFR-11 | Ruff clean; member tests pass; coverage gate when run; dependency check clean once member exists. | M09 |
| AC-NFR-12 | License and classifier match repository policy. | Packaging (M02/M11) |
| AC-NFR-13 | No milestone marks hardware validation DONE without owner-reviewed Colab T4 artifacts. | Tracker + M10 |
| AC-NFR-14 | CLI uses argparse; no Click/Typer dependency. | Packaging + code |
| AC-NFR-15 | M10 evidence marked awaiting owner review until approved. | Tracker |

## 5. Workload contract (requirements view)

A workload implementation MUST:

1. Expose a stable `workload_id`, `display_name`, and `workload_version`.
2. Declare `input_shape`, `batch_size`, `precision`, `seed`, optional `model_fingerprint`, and non-secret `parameters`.
3. Implement `prepare` → `invoke` → optional `synchronize` → `cleanup` as specified in the LLD protocol.
4. Be deterministic for a fixed seed when the workload claims determinism (synthetic workloads MUST).
5. Document whether `synchronize` is a no-op and how that affects host-wall interpretation.

### 5.1 Comparability of workload parameters

- **Semantic parameters** (`WorkloadSpec.parameters`): keys that change the compute graph, numeric sizes beyond `input_shape`, algorithm variants, or numerical behaviour. These MUST be JSON-normalized (sorted object keys; no NaN; integers preserved as integers) and included in the comparison fingerprint as `workload_parameters` (deep equality), or absorbed into `model_fingerprint` when the workload defines a fingerprint that covers them. Prefer explicit `workload_parameters` deep equality for schema 1.0.
- **Operational metadata** (`BenchmarkConfig.metadata` and similar run labels): operator notes, ticket IDs, local paths, display tags. These MUST NOT enter the compatibility fingerprint and MUST NOT be treated as workload semantics.
- **Already-fingerprinted fields** (`input_shape`, `batch_size`, `precision`, `seed` policy as listed in methodology §10): not duplicated inside `workload_parameters` for matching; if a parameter repeats one of those fields, the dedicated fingerprint field wins and the duplicate key is forbidden or ignored with a warning.

Full fingerprint rules: [BENCHMARK_METHODOLOGY.md](BENCHMARK_METHODOLOGY.md) §10.

## 6. Traceability

| Source | Maps to |
|---|---|
| HLD goals 1–7 | FR-01–FR-11, FR-19, NFR-01, NFR-15 |
| HLD non-goals | EX-01–EX-07 |
| HLD principles 7.1–7.5 | FR-12, FR-13, FR-18, NFR-05, NFR-06 |
| HLD methodology §8 | FR-02, FR-04, FR-14, FR-15; methodology doc |
| HLD Project 01 relationship | EX-08, EX-10, NFR-08 |
| LLD domain types | FR-03–FR-08, FR-16, FR-24–FR-26 |
| LLD protocols | FR-11, FR-29, workload contract |
| LLD statistics / concurrency / telemetry / reporting | FR-03, FR-04, FR-06, FR-07, FR-09; methodology §§3–10 |
| LLD CLI / errors / testing | FR-19, FR-20, NFR-07, NFR-10 |
| M00 naming and dependency decisions | FR naming of CLI/schema; NFR-09; OPT-01–OPT-03 |
| Tracker §5 baseline FR/NFR | Expanded and frozen in §§2–3 above |

Milestone mapping (implementation):

| Requirements cluster | Primary milestones |
|---|---|
| FR-01–FR-04, FR-12–FR-17 | M03 |
| FR-05, FR-11, OPT-01 | M04 |
| FR-06, FR-22, OPT-02 | M05 |
| FR-07, FR-30, OPT-05 | M06 |
| FR-08, FR-09, FR-18, FR-21, FR-23–FR-26 | M07 |
| FR-10, FR-19, FR-20 | M08 |
| NFR-01–NFR-14 test gates | M09 |
| NFR-15, Colab evidence | M10 |
| Docs/demo audit, NFR-08 final | M11 |

## 7. Decisions frozen in M01

| Decision ID | Decision |
|---|---|
| DEC-M01-01 | FR/NFR identifiers above are the authoritative requirement set for the first release. Tracker §5 is a summary; this document wins on conflict. |
| DEC-M01-02 | Metric algorithms and comparison rules are authoritative in [BENCHMARK_METHODOLOGY.md](BENCHMARK_METHODOLOGY.md). |
| DEC-M01-03 | TensorRT remains OPT-03 / deferred; absence is not a first-release defect. |
| DEC-M01-04 | No Project 01 dependency; local capability discovery only. |
| DEC-M01-05 | Schema family `inferforge.inference_bench.report` starts at `1.0` with a single percentile and stddev definition for that version. |
| DEC-M01-06 | Changing **benchmark calculation semantics** (percentile algorithm, stddev definition, throughput formula, sample inclusion rules, fingerprint match rules that alter which runs compare) requires a new `schema_version`. Editorial doc fixes and non-semantic warning-text polish that do not change computed metric values or compatibility outcomes do not by themselves require a schema bump. Schema compatibility is the versioned contract that tells consumers whether two report documents share those semantics. |
| DEC-M01-19 | Small-sample reliability warnings in [BENCHMARK_METHODOLOGY.md](BENCHMARK_METHODOLOGY.md) §4.5 are **mandatory** whenever the listed conditions hold. This decision does **not** redefine algorithm-change policy (that remains DEC-M01-06). |
| DEC-M01-20 | For any `concurrency` ≥ 1, `measurement_iterations` is the measurement-phase **offered request budget** (total requests to offer). See methodology §7. |
| DEC-M01-21 | `timeout_seconds` omitted ⇒ no timeout; if supplied, must be `> 0`. Value `0` is invalid. |
| DEC-M01-22 | Default compare **refuses** incompatible fingerprints (non-zero exit + field diffs). Warning-only success on incompatible pairs is not allowed. Force-compare (FR-23) is the sole exception and must still list every difference. |
| DEC-M01-23 | Semantic `workload_parameters` are fingerprint fields; operational `metadata` is not. |
| DEC-M01-24 | No separate CLI `validate` subcommand in FR-19; validation is embedded in `benchmark` / `report` / `compare`. |

## 8. Open items deferred past M01

| Item | Owner | Notes |
|---|---|---|
| Exact CLI exit-code table | M08 | Must satisfy FR-20; may mirror Project 01 style without copying codes blindly. |
| Shared root `known-first-party` + `uv.lock` when packaging | Owner at M02 | Approved in principle at M00 review; apply only with reviewed lock diff. |
| Coverage threshold confirmation | M02/M09 | Default proposal 92% branch, matching Project 01. |
| Whether device-event timing ships for PyTorch in v1 | M04 | OPT-04; host wall is always required. |
