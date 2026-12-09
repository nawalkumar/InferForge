# InferForge InferenceBench — Benchmark Methodology

**Project:** InferForge Project 02 (`projects/02-inference-bench/`)  
**Status:** Frozen for schema `inferforge.inference_bench.report` version `1.0` (M01, 2026-12-07); documentation corrections applied 2026-12-07 (post-audit).  
**Related:** [REQUIREMENTS.md](REQUIREMENTS.md), [LOW_LEVEL_DESIGN.md](../LOW_LEVEL_DESIGN.md), [TRACKER.md](../TRACKER.md)

This document freezes measurement definitions for the first report schema version. Implementations MUST match these algorithms. Changing a definition requires a new `schema_version`.

No numeric benchmark results appear here. Examples use symbolic values or fixed synthetic vectors for algorithm illustration only.

## 1. Run phases

Every benchmark run follows this order:

1. **Preflight** — validate configuration; resolve workload, backend, and device; fail closed if the requested capability is unavailable.
2. **Environment capture** — record available hardware/runtime/software metadata.
3. **Prepare** — build deterministic inputs; open telemetry provider if enabled.
4. **Warmup** — execute `warmup_iterations`; synchronize as required; **discard** all warmup timings.
5. **Measurement window open** — optional pre-window synchronize; start monotonic window clock; start telemetry sampler if enabled.
6. **Measurement** — execute the declared iterations or scheduled requests; record per-sample and per-request timings according to the timing method.
7. **Measurement window close** — stop window clock; stop telemetry sampler.
8. **Cleanup** — close providers and release workload resources (`finally`).
9. **Aggregation** — compute latency and throughput from valid measured samples only.
10. **Validation** — check sample counts and internal consistency; attach warnings.
11. **Export** — validate schema and write JSON/CSV.

Partial runs (for example, timeout mid-window) MAY produce a report with `status = partial` that still distinguishes completed versus incomplete work. They MUST NOT invent missing samples.

## 2. Configuration parameters that affect methodology

| Parameter | Constraint | Effect |
|---|---|---|
| `workload_id` | non-empty | Selects workload contract and identity |
| `backend` | declared enum | Selects adapter and sync capabilities |
| `device` | e.g. `cpu`, `cuda:0` | Resolved before measurement |
| `batch_size` | ≥ 1 | Items per invoke; enters throughput items |
| `warmup_iterations` | ≥ 0 | Excluded from statistics |
| `measurement_iterations` | ≥ 1 | Measurement-phase **offered request budget** for every concurrency level (see §7.0) |
| `concurrency` | ≥ 1 | Maximum host-side in-flight requests |
| `precision` | optional string | Compatibility fingerprint |
| `seed` | integer | Determinism for synthetic workloads |
| `telemetry_enabled` | bool | Whether sampler runs |
| `telemetry_interval_ms` | if supplied, ≥ 1; if omitted, implementation default disclosed in the report when telemetry is enabled | Sampler period; disclosed |
| `timeout_seconds` | **omitted** ⇒ no timeout; **if supplied**, must be `> 0` (strictly positive). `0` and negative values are invalid and fail preflight | Per-request deadline from `submitted_at_ns` (see §7.5) |

Unsupported precision/backend combinations fail in preflight.

### 2.1 Timeout behaviour (normative)

| Case | Behaviour |
|---|---|
| `timeout_seconds` omitted / `null` | No request deadline is applied by the harness. |
| `timeout_seconds` > 0 | Each measurement-phase request that remains incomplete for longer than this many seconds after `submitted_at_ns` becomes `timed_out` (see §7). |
| `timeout_seconds` ≤ 0 when present | Configuration error; do not run. |

## 3. Latency

### 3.1 Host wall time

**Definition.** Host wall latency for one measured iteration or completed request is the monotonic duration from immediately before `invoke` (or request start) until immediately after the synchronization required by the selected timing mode.

- Clock: `time.perf_counter_ns()` (or an injected monotonic clock with nanosecond resolution for tests).
- Unit in reports: milliseconds as IEEE floats, computed as `duration_ns / 1_000_000`.
- Monotonic timestamps are for duration and ordering only. They MUST NOT be serialized as calendar dates.
- Calendar time (`created_at_utc`, telemetry `timestamp_utc`) uses timezone-aware UTC wall clocks and is not used to compute latency.

**Interpretation.** Host wall time includes host scheduling, Python overhead, framework dispatch, and whatever device work is covered by the sync boundary. It is **not** pure GPU kernel time.

### 3.2 Device-event time

**Definition.** Device-event latency is the duration measured by backend-native device events or equivalent timers (for example CUDA events), when the backend documents support.

- Reported in a separate field set from host wall samples.
- MUST NOT be mixed into the same percentile array as host wall samples.
- If unsupported, availability is `unsupported` or `unavailable` with reason; values are null.
- First release MAY ship host-wall-only for some backends (OPT-04 in requirements). That is not a silent substitution: the report's `timing_method` states what was measured.

### 3.3 Queue / wait time

**Definition.** For concurrent runs, queue wait is `started_at_ns - submitted_at_ns` when both are recorded.

- Reported separately from execution wall duration (`completed_at_ns - started_at_ns`).
- If the scheduler cannot distinguish queue from execution, both fields are null with reason; total host-observed latency may still be recorded as a single execution wall where that is all that is known.
- Queue wait MUST NOT be labelled as GPU time.

### 3.4 Latency summary fields

For a multiset of valid latency samples \(x_1, \ldots, x_n\) in milliseconds (host wall **or** device-event — never mixed in one summary):

| Field | Definition |
|---|---|
| `sample_count` | \(n\) |
| `min_ms` | \(\min x_i\) |
| `max_ms` | \(\max x_i\) |
| `mean_ms` | arithmetic mean \(\bar{x} = (\sum x_i)/n\) |
| `median_ms` | same as `p50_ms` for schema 1.0 |
| `p50_ms` | 50th percentile (§4) |
| `p95_ms` | 95th percentile (§4) |
| `p99_ms` | 99th percentile (§4) |
| `stddev_ms` | population standard deviation (§5) |
| `percentile_method` | constant string for schema 1.0: `stdlib_statistics_quantiles_inclusive_v1` |

All latency values MUST be finite and non-negative when present.

## 4. Percentiles (inclusive method)

### 4.1 Algorithm (normative for schema 1.0)

Use the Python standard library:

```text
statistics.quantiles(data, n=100, method="inclusive")
```

Then:

- `p50_ms` = element at index `49` of the returned 99-cut list (the 50th percentile boundary in the 100-quantile partition).
- `p95_ms` = index `94`.
- `p99_ms` = index `98`.

Equivalently: after `q = statistics.quantiles(sorted_samples, n=100, method="inclusive")`, read `q[49]`, `q[94]`, `q[98]`.

**Rationale.** One stdlib algorithm, reproducible across platforms without a third-party stats dependency, and already named in M00 (`DEC-M00` / tracker §8.3). The inclusive method is the stdlib's sample-inclusive R6-style variant as documented for `statistics.quantiles`.

**Stability rule.** Schema 1.0 MUST NOT switch to `method="exclusive"`, NumPy, or a hand-rolled rank formula. A future schema version may introduce a different method under a new `percentile_method` string.

### 4.2 Zero-sample handling

When \(n = 0\):

- Do **not** emit `0.0` for min/mean/percentiles/stddev.
- Latency summary availability is `unavailable` (or an explicit empty-summary object) with reason such as `no_measured_samples`.
- `sample_count` is `0`.
- Throughput numerators are `0` only when they count completed work; the measurement window may still be positive, or the throughput block itself is unavailable if the window is undefined (§6.1).

### 4.3 Single-sample handling

When \(n = 1\):

- `min_ms = max_ms = mean_ms = median_ms = p50_ms = p95_ms = p99_ms = x_1`.
- `stddev_ms = 0.0` (population stddev of a single value).
- Emit a **statistical reliability warning** (see §4.5): percentiles are not meaningful as distribution estimates.

Implementation note: `statistics.quantiles` requires at least two data points. For \(n = 1\), implementations MUST short-circuit to the rule above rather than calling `quantiles`.

### 4.4 Two or more samples

For \(n \ge 2\), compute via `statistics.quantiles(..., method="inclusive")` as in §4.1. Inputs MUST be the measured sample list (order does not matter; implementations MAY sort for clarity). Do not drop outliers by default (§4.6).

### 4.5 Statistical reliability warnings

Attach warnings (stable machine-readable codes plus human text) when:

| Condition | Code (normative intent) | Message intent |
|---|---|---|
| \(n = 0\) | `latency_no_samples` | No measured latency samples. |
| \(n = 1\) | `latency_single_sample` | Distribution percentiles are not meaningful. |
| \(2 \le n < 10\) | `latency_small_sample_set` | Prefer ≥ 10 measured samples for rough distribution claims; ≥ 30 recommended for p95/p99 discussion. |
| \(10 \le n < 30\) | `latency_limited_tail_precision` | Tail percentiles (p95/p99) have limited precision. |
| Concurrent run with host concurrency > 1 | `concurrency_not_gpu_parallelism` | Host-side concurrency does not prove overlapping GPU kernels. |

Warnings do not fail the run by themselves.

### 4.6 Outlier handling

Schema 1.0 **does not** discard outliers. All valid completed measured samples enter the distribution. Future schemas may add optional trimmed modes under a new methodology identifier. Warmup samples and failed/timed-out/cancelled requests are excluded because they are not valid completed measured samples, not because they are “outliers.”

## 5. Standard deviation

**Definition (schema 1.0):** population standard deviation

\[
\sigma = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(x_i - \bar{x})^2}
\]

Normative implementation: `statistics.pstdev(data)`.

**Not used:** `statistics.stdev` (sample stddev with \(n-1\)).

| \(n\) | `stddev_ms` |
|---|---|
| 0 | unavailable (with empty latency summary) |
| 1 | `0.0` |
| ≥ 2 | `statistics.pstdev(samples)` |

Report field or methodology metadata MUST identify the definition as `population` / `pstdev` (exact serialization field finalized in M07; conceptual requirement is frozen here).

## 6. Throughput

### 6.1 Measurement window

**Definition.** `measurement_window_seconds` is the monotonic host duration of the measurement phase: from measurement window open to measurement window close (§1), **excluding** warmup.

- MUST be strictly positive to publish rates.
- If the window is zero or negative due to clock error, throughput is unavailable with reason `invalid_measurement_window` and the run records an error/warning.

### 6.2 Numerators

| Quantity | Definition |
|---|---|
| `completed_requests` | Count of requests (or sequential iterations treated as requests) with status `completed` in the measurement phase |
| `completed_items` | \(\sum\) (batch_size of each completed request), or `completed_requests * batch_size` when batch size is constant for the run |
| Failed / timed out / cancelled | Counted separately; **never** included in completed numerators |

### 6.3 Rates

```text
requests_per_second = completed_requests / measurement_window_seconds
items_per_second    = completed_items    / measurement_window_seconds
```

**Forbidden for schema 1.0 as the primary throughput claim:**

- `1 / mean_latency`
- `1 / median_latency`
- rates derived only from incomplete submissions

Secondary diagnostic fields MAY show `1/mean` style estimates only if explicitly named as `implied_from_mean_latency` (or similar) and MUST NOT replace `requests_per_second` / `items_per_second`. First release SHOULD omit such secondary fields to avoid misuse.

### 6.4 Sequential vs concurrent

- **Sequential (`concurrency = 1`):** one in-flight invoke; `measurement_iterations` offered requests, one after another; items use `batch_size`.
- **Concurrent (`concurrency > 1`):** same `measurement_iterations` offered-request budget; up to `concurrency` in flight; same rate formulas over the shared measurement window; latency percentiles use completed-request **execution** wall (and queue wait separately). Higher host concurrency alone MUST NOT be described as GPU kernel parallelism.

### 6.5 No double-counting

Each request contributes at most once to `completed_requests`. Each completed request contributes its `batch_size` once to `completed_items`. Failed, timed-out, cancelled, and rejected requests contribute **zero** to those numerators. Warmup requests never appear in measurement numerators.

## 7. Concurrency semantics

### 7.0 Offered request budget

For **all** concurrency levels, `measurement_iterations` is the target number of requests to **offer** during the measurement phase (not including warmup).

- The scheduler attempts to offer exactly `measurement_iterations` requests into the measurement window.
- Offering means the harness accepts the request into the measurement-phase scheduler and assigns a `request_id` with `submitted_at_ns` inside the measurement window (after window open, before window close intent).
- If the run aborts early (fatal harness error), fewer than `measurement_iterations` may be offered; the report `status` is `partial` or `failed` and counts reflect reality.
- Warmup invokes use `warmup_iterations` and are a separate budget; they are never “offered” measurement requests.

### 7.1 Request lifecycle and status vocabulary

First implementation: bounded host-side scheduler with maximum `concurrency` in-flight requests.

| Status | Meaning | Enters latency percentiles? | Enters throughput numerators? |
|---|---|---|---|
| `offered` | Count of measurement-phase requests accepted by the scheduler (`submitted_at_ns` set). This is a counter, not a terminal status. | n/a | no (counter only) |
| `started` | Count of offered requests that reached `started_at_ns`. Counter only. | n/a | no |
| `completed` | Invoke finished and timing-mode sync boundary reached successfully. | yes (`execution_wall_ms`) | yes |
| `failed` | Invoke or sync raised an error before successful completion. | no | no |
| `timed_out` | Deadline from §2.1 expired before successful completion. | no | no |
| `cancelled` | Harness or user cancelled before successful completion (e.g. run abort). | no | no |
| `rejected` | Request was not accepted into the scheduler (e.g. offered budget already satisfied, or admission policy refused it). No `submitted_at_ns` in the measurement accounting. First release SHOULD not reject under normal operation if the budget is simply `measurement_iterations`; reserved for explicit admission failures. | no | no |

Terminal status is exactly one of: `completed`, `failed`, `timed_out`, `cancelled` (for offered requests). `rejected` requests are not offered.

Per offered request, record when measurable:

| Field | Meaning |
|---|---|
| `submitted_at_ns` | Accepted by scheduler (offered) |
| `started_at_ns` | Invoke begins |
| `completed_at_ns` | Terminal outcome observed (success or failure path) |
| `queue_wait_ms` | From submitted to started |
| `execution_wall_ms` | From started to completed (success path); may be set on failure if start occurred |
| `status` | `completed` \| `failed` \| `timed_out` \| `cancelled` |

**Invariant:** `offered = completed + failed + timed_out + cancelled` for a finished measurement phase with no outstanding in-flight work. `started ≤ offered`. Throughput uses only `completed`.

### 7.2 Aggregates

Report at least: offered, started, completed, failed, timed_out, cancelled, rejected (if any), completed requests/s, completed items/s, latency distribution over **completed** requests' execution wall, queue-wait distribution when queue wait was measured.

### 7.3 Claims that are forbidden

- Claiming true parallel GPU execution solely because multiple host tasks were scheduled.
- Treating timed-out, failed, cancelled, or rejected requests as completed for latency or throughput.
- Counting the same request twice in any numerator.
- Unbounded task creation.

### 7.4 Thread safety

If a backend is not thread-safe, the implementation MUST serialize device access and document that concurrency measures host queueing against a serialized executor. That limitation appears in report `warnings` / `limitations`.

### 7.5 Timeout scope

When `timeout_seconds` is supplied, the deadline is **per offered request**, measured from that request's `submitted_at_ns`. Expiry marks that request `timed_out` without erasing sibling outcomes (FR-30). There is no separate “whole-run timeout” in schema 1.0 unless added later under a new config field and schema version.

## 8. GPU utilization and device telemetry

### 8.1 Definitions

| Metric | Meaning when available | Unit |
|---|---|---|
| GPU utilization | Provider-reported SM/GPU utilization at sample time (e.g. NVML utilization rate) | percent, 0–100 when valid |
| Memory used | Provider-reported device memory used | bytes |
| Memory total | Provider-reported device memory total | bytes |
| Temperature | Provider-reported GPU temperature | Celsius |
| Power | Provider-reported power draw | watts |

**Utilization is not** inferred from benchmark duration, throughput, or latency.

### 8.2 Availability

Each sample field is independently nullable. Sample-level `availability` and `unavailable_reason` cover provider-wide or sample-wide failures. Metric-specific gaps remain null without inventing zeros.

Genuine zeros from a provider (for example 0% utilization) are allowed **only** when the provider returned that reading successfully.

### 8.3 Sampling

- Sampler runs independently from the invoke loop where practical.
- Interval: `telemetry_interval_ms`, disclosed in the report.
- Window: measurement phase only by default (not warmup), unless a future config explicitly includes warmup and documents it.
- Telemetry failure → warning + partial/unavailable telemetry; **must not** discard completed latency samples.
- Shutdown is deterministic (stop signal, join/close).

## 9. Synchronization boundaries

### 9.1 Timing methods

| `timing_method` | Sync expectation |
|---|---|
| `host_wall` | After each measured invoke, call workload `synchronize()` if the backend defines it; for CPU no-op sync, host wall still measures end-to-end host observation |
| `device_event` | Use device events around the device work; host wall may still be recorded separately |
| `mixed` | Report both; never merge arrays |

### 9.2 Required boundaries (sequential host_wall)

1. Optional synchronize after warmup loop completes (before window open).
2. For each measured iteration: start → invoke → synchronize (per backend contract) → end.
3. Do not synchronize after every micro-operation inside `invoke` unless the workload's documented mode requires it.

### 9.3 Asynchronous device execution

If `invoke` returns before device work finishes, host_wall timing MUST include the synchronize (or equivalent wait) that makes completion observable. Device-event metrics remain separate.

## 10. Report comparison compatibility

### 10.1 Compatibility fingerprint (schema 1.0)

Two reports are **compatible for default comparison** only when all of the following match:

| Field | Match rule |
|---|---|
| `schema_version` | exact (no 1.0 migration path) |
| `workload_id` | exact |
| `workload_version` | exact |
| `model_fingerprint` | both equal, or both null/absent |
| `workload_parameters` | deep equality of JSON-normalized semantic parameters (REQUIREMENTS §5.1); both empty-object if none |
| `backend` | exact |
| `device` class | same class (`cpu` vs `cuda`); device index differences are **surfaced** and treat as incompatible by default |
| `precision` | exact (including both null) |
| `batch_size` | exact |
| `seed` | exact |
| `concurrency` | exact |
| `input_shape` | deep equality |
| `timing_method` | exact |
| `percentile_method` | exact |
| Warmup and measurement policy | same `warmup_iterations` and `measurement_iterations` |
| `telemetry_enabled` | exact |
| `telemetry_interval_ms` | exact when both have telemetry enabled (see §12) |
| Framework / runtime major version | when both reports record a framework name used for the benchmark, major versions must match; if only one records a framework used for the run, treat as incompatible |

Hardware identity (GPU name, UUID, total memory) MUST be compared and differences listed. Default policy: hardware mismatch ⇒ incompatible.

**Not in the fingerprint:** `BenchmarkConfig.metadata` and other operational labels (REQUIREMENTS §5.1).

### 10.2 Default behaviour

- Compatible → emit metric deltas and ratios only for fields present on both sides; exit success.
- Incompatible → **refuse** comparison: non-zero exit, print/structured list of differing fingerprint fields, do **not** emit equivalence claims or primary metric deltas. Warning-only success on incompatible pairs is **forbidden** in schema 1.0.
- Missing metrics on one side of a *compatible* pair → show as missing; never fill with zero to compute a fake delta.

### 10.3 Force override

If a force flag exists (FR-23):

- This is the **only** exception to §10.2 refusal.
- Comparison MAY proceed after refusal would have occurred.
- Output MUST still list every fingerprint difference.
- Output MUST warn that results are not equivalent configurations.
- Force MUST NOT silence or omit difference lines.
- There is no warning-only default path that skips refusal without an explicit force flag.

## 11. Reproducibility

A run is **methodology-reproducible** when another operator can re-execute the same configuration and obtain comparable statistics within environmental noise. Requirements:

1. Record full config, workload identity, seed, methodology identifiers, and environment metadata.
2. Prefer deterministic synthetic workloads for tests and baseline demos.
3. Do not download models/datasets as a side effect of a default benchmark.
4. Disclose Colab/shared-GPU variability; repeat runs rather than cherry-picking.
5. Keep raw samples available internally; optional artifact export must be complete and untampered.
6. Pin the statistical algorithms via `percentile_method` and stddev definition in the report.

Reproducibility does **not** mean bit-identical GPU timings across machines or Colab sessions.

## 12. Telemetry sampling overhead

- Sampling is optional and interval-configurable.
- Shorter intervals increase host and possibly driver query overhead and may perturb latency.
- The report MUST disclose `telemetry_enabled` and, when enabled, `telemetry_interval_ms`.
- First release does not attempt to subtract telemetry overhead from latency; it discloses the configuration so comparisons keep telemetry settings matched.

**Frozen rule for schema 1.0 fingerprint:** `telemetry_enabled` must match. If both enabled, `telemetry_interval_ms` must match. If both disabled, interval is not compared. Differing enablement or (when enabled) differing intervals ⇒ incompatible under §10.

## 13. Unsupported and unknown metrics

| Situation | Representation |
|---|---|
| Capability not built / not applicable | `unsupported` + reason |
| Capability built but missing in environment | `unavailable` + reason |
| Provider error mid-run | `error` or `unavailable` + reason; warning on report |
| Not requested (telemetry disabled) | omit sampler results; do not fabricate idle samples |

Never use numeric `0` as a sentinel for the above.

## 14. Known measurement limitations

1. Host wall time is not kernel time.
2. Host concurrency is not proof of concurrent GPU kernel execution.
3. NVML utilization is a sampled driver view, not an exact fraction of benchmark kernels.
4. Telemetry queries add overhead; intervals trade resolution for perturbation.
5. Small \(n\) makes p95/p99 unstable; warnings are mandatory under §4.5.
6. Colab T4 sessions vary with shared infrastructure; single-run headlines are insufficient for validation.
7. CPU synthetic workloads validate harness correctness, not GPU performance.
8. PyTorch/CUDA availability differs by machine; absence is a failed requested capability, not a soft fallback.
9. TensorRT is out of scope until implemented and tested.
10. Population stddev with \(n=1\) is zero and must not be read as “no uncertainty.”
11. Inclusive quantiles differ from exclusive or Hyndman-Fan type-7 NumPy defaults; do not cross-compare percentiles computed with other tools without converting methods.
12. Project 01 inspection reports and Project 02 benchmark reports are different schemas and are not interchangeable evidence.

## 15. Fixed test vectors (normative intent for M03)

Implementations MUST unit-test at least:

| Case | Input (ms) | Expectations |
|---|---|---|
| Empty | `[]` | unavailable summary; no zero percentiles |
| Single | `[10.0]` | all percentiles 10.0; pstdev 0.0; warning `latency_single_sample` |
| Two+ | fixed list agreed in tests | `quantiles` inclusive indices 49/94/98 and `pstdev` match stdlib oracle |
| Throughput | known completed counts and window | rates equal quotient; reject `1/mean` as primary |

Exact numeric oracles are generated from the stdlib in tests, not hard-coded from this document's prose.

## 16. Decisions frozen in M01

| Decision ID | Decision |
|---|---|
| DEC-M01-06 | (Authoritative text in REQUIREMENTS §7.) Changing benchmark **calculation semantics** requires a new `schema_version`. Schema compatibility is the versioned contract for those semantics. Editorial non-semantic doc fixes do not by themselves bump the schema. |
| DEC-M01-10 | Percentiles: `statistics.quantiles(..., n=100, method="inclusive")`; p50/p95/p99 at indices 49/94/98. |
| DEC-M01-11 | Standard deviation: `statistics.pstdev` (population). |
| DEC-M01-12 | `percentile_method` string: `stdlib_statistics_quantiles_inclusive_v1`. |
| DEC-M01-13 | Zero samples → unavailable metrics, never synthetic zeros. |
| DEC-M01-14 | Single sample → all percentiles equal that sample; pstdev 0.0; reliability warning required. |
| DEC-M01-15 | No default outlier removal in schema 1.0. |
| DEC-M01-16 | Throughput = completed work / measurement window; not `1/mean_latency`. |
| DEC-M01-17 | Default comparison uses §10 fingerprint; telemetry enablement/interval included. |
| DEC-M01-18 | GPU utilization only from a telemetry provider reading, never inferred. |
| DEC-M01-19 | Small-sample reliability warnings in §4.5 are **mandatory** when their conditions hold. Distinct from DEC-M01-06. |
| DEC-M01-20 | `measurement_iterations` is the offered request budget for every concurrency level (§7.0). |
| DEC-M01-21 | `timeout_seconds` omitted ⇒ no timeout; if present must be `> 0`. |
| DEC-M01-22 | Default compare refuses incompatible fingerprints; force-compare is the only exception. |
| DEC-M01-23 | Semantic `workload_parameters` are in the fingerprint; operational metadata is not. |
| DEC-M01-24 | No separate CLI `validate` subcommand; validation is embedded. |

## 17. Architectural note (no silent redesign)

M00 proposed a flatter module layout (`domain.py`, `engine.py`, …) versus the LLD's multi-package tree. That is a packaging cohesion choice for M02 and does **not** change any methodology rule in this document. If implementation discovers that a methodology rule conflicts with repository safety (for example, a sync policy that would require mutating Project 01), stop and record the conflict in the tracker rather than weakening these definitions.
