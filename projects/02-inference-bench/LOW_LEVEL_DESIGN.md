# InferForge InferenceBench — Low-Level Design

## 1. Scope and implementation note

This document defines the initial technical contract. Cursor must inspect the existing InferForge repository before implementing it. Adapt naming, packaging, logging, configuration and test conventions to the repository; do not blindly overwrite root files.

The intended Python baseline is the repository's existing Python 3.11/uv convention, subject to reconnaissance. Keep framework dependencies optional.

## 2. Proposed package structure

```text
src/inferforge_inference_bench/   # SUPERSEDED import path — see note below
  ...
```

**Naming (M00 / M01 correction):** The installable application uses distribution name `02-inference-bench`, import package `inference_bench`, and CLI `inferforge-bench`. The `inferforge_inference_bench` path above was an early LLD sketch and must not be implemented. Module cohesion may follow the flatter M00 layout (`domain.py`, `engine.py`, …) or a packaged tree; that choice is M02 and does not change this contract.

Logical subsystems (names, not a mandate to create empty packages): `cli`, application services, `domain`, `engine` (including concurrency), `workloads`, `backends`, `telemetry`, `environment`, `reporting`, `comparison`. Prefer fewer cohesive modules over premature fragmentation. Do not create `tensorrt` modules until TensorRT is implemented.

## 3. Domain types

Use typed dataclasses, enums and protocols. Validate user-controlled values at boundaries.

### 3.1 Enums

- `BackendKind`: `cpu`, `pytorch_cuda`, `tensorrt`.
- `DeviceKind`: `cpu`, `cuda`.
- `RunStatus`: `completed`, `partial`, `failed`.
- `MetricAvailability`: `available`, `unavailable`, `unsupported`, `error`.
- `TimingMethod`: `host_wall`, `device_event`, `mixed`.

Enum values are serialized as stable lowercase strings.

### 3.2 BenchmarkConfig

Proposed fields:
- `workload_id: str`
- `backend: BackendKind`
- `device: str` (for example `cpu` or `cuda:0`)
- `batch_size: int`
- `warmup_iterations: int`
- `measurement_iterations: int`  # offered request budget for every concurrency (≥ 1)
- `concurrency: int = 1`
- `precision: str | None`
- `seed: int`
- `telemetry_enabled: bool`
- `telemetry_interval_ms: int | None`
- `timeout_seconds: float | None`  # omitted/None = no timeout; if present must be > 0
- `metadata: Mapping[str, str]`  # operational only; not in comparison fingerprint

Validation:
- batch size, measurement iterations and concurrency must be positive (≥ 1);
- warmup count must be zero or greater;
- telemetry interval, if set, must be positive (≥ 1);
- timeout, if set, must be strictly positive (`> 0`); omitted means no timeout; `0` is invalid;
- unsupported precision/backend combinations fail before measurement.

Semantics for `measurement_iterations`, offered/started/completed/failed/timed_out/cancelled/rejected, and per-request timeouts are normative in `docs/BENCHMARK_METHODOLOGY.md` §2 and §7.

### 3.3 WorkloadSpec

- `workload_id`
- `display_name`
- `workload_version`
- `input_shape` (JSON-compatible structure)
- `batch_size`
- `precision`
- `seed`
- `model_fingerprint: str | None`
- `parameters: Mapping[str, JSONValue]`  # semantic only; fingerprint via methodology §10 / REQUIREMENTS §5.1

Do not include private model weights or input tensors in the report. Operational labels belong in `BenchmarkConfig.metadata`, not here.

### 3.4 LatencySummary

- `sample_count`
- `min_ms`
- `mean_ms`
- `median_ms`
- `p50_ms`
- `p95_ms`
- `p99_ms`
- `max_ms`
- `stddev_ms`
- `percentile_method`

All latency values must be finite and non-negative. For zero samples, return an explicit empty/unavailable state rather than fabricated zero latency.

### 3.5 ThroughputSummary

- `completed_requests`
- `completed_items`
- `measurement_window_seconds`
- `requests_per_second`
- `items_per_second`

The measurement window must be positive. Numerators must correspond to completed work, not merely submitted work.

### 3.6 RequestOutcome

- `request_id`
- `status` (`completed`, `failed`, `timed_out`, `cancelled`)
- `submitted_at_ns`
- `started_at_ns | None`
- `completed_at_ns | None`
- `queue_wait_ms | None`
- `execution_wall_ms | None`
- `error_type | None`

Use `time.perf_counter_ns()` or equivalent monotonic high-resolution timing. Do not serialize monotonic timestamps as wall-clock dates; use them for durations/order only.

### 3.7 TelemetrySample

- `timestamp_utc`
- `elapsed_ms`
- `gpu_utilization_percent | None`
- `memory_used_bytes | None`
- `memory_total_bytes | None`
- `temperature_c | None`
- `power_watts | None`
- `provider`
- `availability`
- `unavailable_reason | None`

Range-check known percentage/temperature/power values. Missing readings remain null.

### 3.8 EnvironmentMetadata

Capture available values:
- Python version and implementation;
- OS/platform and architecture;
- package version and source revision when available;
- GPU name, UUID or stable non-sensitive identifier if available;
- total device memory;
- driver version;
- CUDA runtime version;
- framework and version;
- TensorRT/NVML versions if installed;
- Colab indicator only if reliably detectable.

Do not fail a run because an optional metadata field is unavailable.

### 3.9 BenchmarkReport

Top-level fields:
- `schema_version`
- `report_id`
- `created_at_utc`
- `status`
- `config`
- `workload`
- `environment`
- `timing`
- `latency`
- `throughput`
- `request_outcomes_summary`
- `telemetry`
- `warnings`
- `errors`
- `artifacts`

The report must be self-describing. Include metric definitions or a schema reference.

## 4. Protocols / interfaces

Define structural protocols or abstract interfaces with narrow responsibilities.

### 4.1 Workload

```python
class Workload(Protocol):
    @property
    def spec(self) -> WorkloadSpec: ...
    def prepare(self, batch_size: int, device: str, seed: int) -> None: ...
    def invoke(self) -> Any: ...
    def synchronize(self) -> None: ...
    def cleanup(self) -> None: ...
```

If framework-specific synchronization is not available, the adapter must document how host timing behaves. Cleanup must run in `finally`.

### 4.2 BackendAdapter

```python
class BackendAdapter(Protocol):
    @property
    def kind(self) -> BackendKind: ...
    def capabilities(self) -> BackendCapabilities: ...
    def create_workload(self, spec: WorkloadSpec, config: BenchmarkConfig) -> Workload: ...
```

A backend must validate availability and device selection before creating the workload.

### 4.3 TelemetryProvider

```python
class TelemetryProvider(Protocol):
    @property
    def name(self) -> str: ...
    def is_available(self) -> tuple[bool, str | None]: ...
    def sample(self, device: str) -> TelemetrySample: ...
    def close(self) -> None: ...
```

Provider initialization and shutdown must be safe. A telemetry failure should not corrupt completed benchmark samples; add a warning and mark telemetry unavailable/partial.

### 4.4 Clock / timing strategy

Use monotonic host timing for end-to-end measurements. Device-event timing may be added by a backend-specific strategy. Clearly label timing source. Synchronize at defined boundaries; do not synchronize after every operation unless the measurement mode explicitly requires it.

## 5. Benchmark execution algorithm

For a sequential benchmark:

1. Validate config and backend capability.
2. Instantiate workload and telemetry provider.
3. Prepare workload and capture environment.
4. Execute `warmup_iterations`, synchronize as required, discard timings.
5. Synchronize before measurement window if required.
6. Start monotonic measurement clock.
7. For each measured iteration:
   - capture start timestamp;
   - invoke workload;
   - synchronize according to timing mode;
   - capture end timestamp;
   - append duration.
8. Stop measurement clock.
9. Stop telemetry sampler and close providers.
10. Aggregate only valid measured samples.
11. Build report and validate it.
12. Write report atomically.

For asynchronous device execution, host wall timing must include the documented synchronization boundary. Device event timing is a separate metric and must not be mixed with host wall samples.

## 6. Statistics

- Use a single documented percentile algorithm across the project.
- Keep raw samples available in the internal result and optionally in report artifacts.
- Define standard deviation as population or sample standard deviation and document the choice.
- Throughput is completed work divided by measured wall-clock duration.
- Never calculate throughput as `1 / mean_latency` when batching or concurrency changes the work count.
- Test known vectors and edge cases.

## 7. Concurrency model

The first implementation should use a bounded host-side scheduler with explicit request accounting. It must not claim GPU kernel parallelism solely because multiple host tasks are scheduled.

For each request, distinguish:
- submission time;
- start time;
- completion time;
- queue wait;
- execution wall duration;
- outcome.

Report:
- offered requests;
- completed requests;
- failed requests;
- timed-out/cancelled requests;
- completed requests/s;
- completed items/s;
- latency distribution for completed requests;
- queue wait distribution when measured.

Avoid unbounded task creation. Apply a configured concurrency limit and timeout. Ensure exceptions from one request do not silently erase other outcomes. The first version may document constraints such as serialized access for a backend that is not thread-safe.

## 8. Telemetry design

Telemetry sampling runs independently from the inference call loop where practical. Use a stop signal and deterministic shutdown. Sampling interval is configurable and the report must disclose it.

Initial optional NVML readings:
- GPU utilization;
- memory used/total;
- temperature;
- power draw.

NVML absence, permission errors, unsupported metrics or sampling failures must produce explicit availability states and warnings. Do not infer utilization from benchmark duration.

## 9. Reporting and schema

- JSON is the canonical full-fidelity format.
- CSV is a flattened summary, one row per run or one row per sample with an explicit export mode.
- Include `schema_version` from the first report.
- Use strict serialization of enums, datetimes and nullable metrics.
- Write to a temporary file then atomically replace destination where supported.
- Validate the serialized output by parsing it back.
- Preserve unknown future fields when feasible in comparison/import workflows.

### Comparison compatibility fingerprint

Normative rules live in `docs/BENCHMARK_METHODOLOGY.md` §10 and `docs/REQUIREMENTS.md` §5.1. At minimum compare:
- schema version;
- workload id/version, model fingerprint, and JSON-normalized semantic `workload_parameters`;
- backend and device class (device index mismatch ⇒ incompatible by default);
- precision, batch size, seed, concurrency, input shape;
- timing method and percentile method;
- warmup and measurement iteration policy;
- telemetry enablement (and interval when enabled);
- framework/runtime major versions where relevant.

Hardware identity must be included; mismatch ⇒ incompatible. Operational `metadata` is not in the fingerprint. **Default comparison must refuse** incompatible configurations (non-zero exit + field diffs). A force option, if implemented, is the only exception and must never hide differences. Warning-only success on incompatible pairs is not allowed.

## 10. CLI contract

Proposed command name: `inferforge-bench`. Confirm naming against repository conventions.

Commands (aligned with FR-19; no separate `validate` subcommand):
- `inferforge-bench --help`
- `inferforge-bench version`
- `inferforge-bench inspect`
- `inferforge-bench benchmark --workload synthetic-matmul --backend cpu --device cpu`
- `inferforge-bench benchmark ... --output report.json`
- `inferforge-bench report report.json`
- `inferforge-bench compare baseline.json candidate.json`

Config validation runs inside `benchmark` preflight. Report schema validation runs inside `report` / export / `compare`. Exact flags are to be finalized in M08. All command help must explain defaults and units. Return non-zero exit codes on invalid configuration, unsupported requested backend, failed benchmark, or default incompatible compare.

## 11. Error model

Define domain-specific errors, for example:
- `ConfigurationError`
- `BackendUnavailableError`
- `DeviceUnavailableError`
- `WorkloadError`
- `BenchmarkExecutionError`
- `ReportValidationError`
- `IncompatibleReportsError`

CLI translates errors into concise user messages while preserving diagnostic context in logs. Do not catch broad exceptions and return success.

## 12. Testing strategy

### Unit tests (CPU-only)
- config validation;
- percentile/statistics calculations;
- throughput calculations;
- compatibility fingerprints;
- schema validation/serialization;
- CSV export;
- fake backend and fake telemetry;
- request accounting and timeouts;
- cleanup on success and exception.

### Integration tests
- CLI inspect and benchmark with deterministic CPU workload;
- report round-trip;
- comparison of compatible and incompatible reports;
- optional dependencies absent.

### Hardware tests
- CUDA device discovery;
- PyTorch CUDA workload;
- device synchronization/timing;
- NVML telemetry where available.

Hardware tests must be explicitly marked and skipped with a meaningful reason if the environment lacks the capability. A skipped hardware test is not a pass and not a failure; report counts separately.

## 13. Security and resource management

- No network access required for default tests or synthetic benchmarks.
- Never log secrets or environment variable values.
- Do not serialize input tensors, credentials or user data.
- Release GPU tensors, streams, model objects and NVML handles.
- Bound concurrency, memory allocations and timeouts.
- Validate output paths and avoid overwriting existing files without an explicit safe policy.
