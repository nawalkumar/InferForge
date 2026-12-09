# M01 Review Package — InferForge InferenceBench

**Purpose:** External audit package for milestone M01 (requirements and benchmark methodology) before M02 is authorized.  
**Prepared:** 2026-12-07  
**Updated:** 2026-12-07 — §I records post-audit documentation corrections. Sections A–H preserve the original audit findings; treat §I as the authoritative resolution status.  
**Nature:** Documentation audit + correction log. No implementation was performed. M02 was not started.  
**Sources read completely:**

1. `projects/02-inference-bench/docs/REQUIREMENTS.md`
2. `projects/02-inference-bench/docs/BENCHMARK_METHODOLOGY.md`
3. `projects/02-inference-bench/TRACKER.md`

**Also read for cross-document comparison (not modified):**

- `projects/02-inference-bench/HIGH_LEVEL_DESIGN.md`
- `projects/02-inference-bench/LOW_LEVEL_DESIGN.md`

**Integrity statement:** Content below is derived from those documents. No benchmark results, hardware evidence, or implementation claims are invented. Findings cite source paths and section headings.

---

## A. Requirements document

Source: `docs/REQUIREMENTS.md`.

### A.1 Functional requirements (complete)

| ID | Priority | Description |
|---|---|---|
| FR-01 | MUST | Run a benchmark for a declared `workload_id`, `backend`, and `device`. Preflight fails before measurement if any is invalid or unavailable. |
| FR-02 | MUST | Separate warmup iterations from measured iterations. Warmup timings are discarded; never enter latency/throughput numerators. |
| FR-03 | MUST | Report latency distribution with `sample_count`, min, mean, median, p50, p95, p99, max, stddev, and `percentile_method`. |
| FR-04 | MUST | Report throughput with documented numerator, duration, and units. Never derive throughput solely as `1 / mean_latency`. |
| FR-05 | MUST | Record workload identity, model fingerprint (when applicable), and execution configuration in every report. |
| FR-06 | MUST | Capture device telemetry when a provider is available and enabled; otherwise mark telemetry unavailable with reason. Never encode unavailable as zero. |
| FR-07 | MUST | Support controlled concurrency with offered/completed/failed/timed-out/cancelled accounting and separate queue-wait when measured. Host-side scheduler; no false GPU-parallelism claim. |
| FR-08 | MUST | Export versioned JSON (canonical) and CSV (flattened summary) reports. Schema name `inferforge.inference_bench.report`, version `1.0` at first export. |
| FR-09 | MUST | Compare reports only when the compatibility fingerprint matches by default; explain mismatches; any force path must still surface differences. |
| FR-10 | MUST | Expose detected capabilities and limitations without silent fallback. |
| FR-11 | MUST | Provide at least one deterministic synthetic workload usable without network or GPU. |
| FR-12 | MUST | Resolve requested backend and device before measurement; fail with a domain error if unavailable. No silent CPU substitution for requested CUDA. |
| FR-13 | MUST | Distinguish host wall latency from device-event latency in the report model; never label host wall as pure GPU kernel time. |
| FR-14 | MUST | Use monotonic high-resolution host timing for end-to-end durations (`time.perf_counter_ns` or equivalent). |
| FR-15 | MUST | Apply backend synchronization at documented boundaries for the selected timing method. |
| FR-16 | MUST | Validate configuration at the boundary: positive batch size, measurement iterations, and concurrency; warmup ≥ 0; positive telemetry interval and timeout when set. |
| FR-17 | MUST | Aggregate only valid measured samples; preserve raw samples internally and optionally as report artifacts. |
| FR-18 | MUST | Represent unavailable, unsupported, or errored metrics with an availability state and reason; never use numeric zero to mean missing. |
| FR-19 | MUST | Provide a CLI with help, version, inspect, benchmark, report display, and compare. Entry point `inferforge-bench`. |
| FR-20 | MUST | Return non-zero exit codes for invalid input, unsupported requested capability, and failed benchmarks. Exact code table finalized in M08. |
| FR-21 | SHOULD | Write reports atomically (temp file then replace) where the filesystem supports it. |
| FR-22 | SHOULD | Allow configurable telemetry sampling interval and disclose the interval used in the report. |
| FR-23 | MAY | Offer an explicit force-compare that still lists every fingerprint difference. |
| FR-24 | MUST | Capture available environment metadata: Python, OS/platform/arch, package version, GPU identity when available, memory, driver, CUDA, framework versions, Colab indicator when reliably detectable. |
| FR-25 | MUST | Not fail a run solely because an optional metadata field is unavailable. |
| FR-26 | MUST | Include methodology identity in reports: timing method, percentile method, stddev definition, warmup and measurement counts, concurrency, batch size, precision, seed. |
| FR-27 | MUST | Default workloads and tests require no network access and no large downloads. |
| FR-28 | MUST | Never serialize model weights, input tensors, credentials, or secret environment values into reports. |
| FR-29 | MUST | Release workload/backend/telemetry resources in `finally` (or equivalent) on success and failure. |
| FR-30 | MUST | Bound concurrency and honour configured timeouts; isolate per-request failures so one failure does not erase other outcomes. |

Source headings: `REQUIREMENTS.md` §2.1–§2.3.

### A.2 Non-functional requirements (complete)

| ID | Priority | Description |
|---|---|---|
| NFR-01 | MUST | Core package remains importable and usable in CPU-only environments without CUDA, PyTorch, TensorRT, or NVIDIA GPU. |
| NFR-02 | MUST | Measurements use monotonic clocks and documented synchronization; clock choice and sync policy appear in the report. |
| NFR-03 | MUST | Measurement overhead sources under user control (telemetry interval, concurrency) are configurable and disclosed. |
| NFR-04 | MUST | Reports are machine-readable, self-describing, schema-versioned, and round-trippable for the JSON canonical form. |
| NFR-05 | MUST | Optional dependencies are isolated behind lazy imports; core modules must not import torch, TensorRT, or pynvml at import time. |
| NFR-06 | MUST | Failures and unavailable metrics are explicit in CLI output, logs, and report fields. |
| NFR-07 | MUST | Automated tests do not require network access or large model downloads. |
| NFR-08 | MUST | Project 01 source, tests, packaging, approved evidence, and history remain unchanged by Project 02 work. |
| NFR-09 | MUST | Runtime dependency set for the first release is empty; test-only deps follow repository conventions (`pytest`, `pytest-cov`, `jsonschema`). |
| NFR-10 | MUST | Hardware tests are marker-gated (`hardware`), deselected by default, and skipped with an explicit reason when capability is absent. A skip is not a pass. |
| NFR-11 | SHOULD | Follow repository quality gates: ruff check/format, member pytest, coverage gate ≥ 92% branch when coverage is run, `scripts/check_dependencies.py` from repo root. |
| NFR-12 | MUST | License is Apache-2.0; distribution classifier includes `Private :: Do Not Upload` until an explicit release decision. |
| NFR-13 | MUST | No fabricated benchmark values, GPU telemetry, profiler traces, or hardware claims. |
| NFR-14 | SHOULD | Prefer stdlib and existing workspace tooling; do not add a second CLI framework. |
| NFR-15 | MUST | Colab T4 results are labelled with environment metadata and remain unvalidated until owner review. |

Source heading: `REQUIREMENTS.md` §3.

### A.3 Optional / deferred requirements and exclusions

**Exclusions** (`REQUIREMENTS.md` §1.2):

| ID | Exclusion |
|---|---|
| EX-01 | Replacement for NVIDIA Nsight Systems/Compute |
| EX-02 | Production inference server or model serving platform |
| EX-03 | Distributed multi-node benchmarking |
| EX-04 | Automatic large model or dataset downloads |
| EX-05 | Guaranteed TensorRT support on every environment |
| EX-06 | Guaranteed kernel counters / Nsight integration |
| EX-07 | Speedup claims without controlled baselines |
| EX-08 | Project 01 modification or private-API dependency |
| EX-09 | Silent CUDA→CPU fallback |
| EX-10 | Treating Project 01 T4 evidence as Project 02 validation |

**Optional capabilities** (`REQUIREMENTS.md` §1.3):

| ID | Capability | First-release expectation |
|---|---|---|
| OPT-01 | PyTorch adapter | Lazy import; fail if requested and unavailable |
| OPT-02 | NVML telemetry | Lazy import; undeclared dependency; missing → unavailable |
| OPT-03 | TensorRT adapter | Deferred; do not ship a stub that implies support |
| OPT-04 | Device-event timing | Backend-specific; separate from host wall; may be deferred per backend |
| OPT-05 | Concurrent host-side load | Supported with limitations; not GPU kernel parallelism |

**Open items deferred past M01** (`REQUIREMENTS.md` §8):

- Exact CLI exit-code table → M08
- Shared root `known-first-party` + `uv.lock` → owner at M02
- Coverage threshold confirmation → M02/M09 (proposal 92%)
- Whether device-event timing ships for PyTorch in v1 → M04

### A.4 Acceptance criteria (complete)

**Functional** (`REQUIREMENTS.md` §4.1):

| ID | Criterion | Verified by |
|---|---|---|
| AC-FR-01 | Declared workload/backend/device runs end-to-end when available; unavailable combinations fail before measurement with a clear error. | Unit + integration (CPU); hardware when requested |
| AC-FR-02 | Warmup iteration count is recorded; warmup samples are absent from latency and throughput calculations. | Unit tests with fixed fake clock/workload |
| AC-FR-03 | Latency summary fields match the frozen inclusive quantile and population stddev algorithms on fixed vectors, including empty and single-sample cases. | Unit tests |
| AC-FR-04 | Throughput equals completed work ÷ measurement window; rejects `1/mean` substitution in tests. | Unit tests |
| AC-FR-05 | Report contains workload_id, workload_version, input_shape, batch_size, precision, seed, and model_fingerprint when applicable. | Schema + integration |
| AC-FR-06 | With fake telemetry, samples appear; with null provider, availability is unavailable with reason and no zero-filled metrics. | Unit tests |
| AC-FR-07 | Concurrent run records offered/completed/failed/timed-out/cancelled; queue wait separate when measured; docs do not claim GPU kernel parallelism from host concurrency alone. | Unit + docs review |
| AC-FR-08 | JSON validates against schema 1.0; CSV export mode is documented; round-trip JSON preserves required fields. | Unit + integration |
| AC-FR-09 | Compatible reports compare; incompatible fingerprints refuse or warn with field-level diffs; force path still lists diffs. | Unit tests |
| AC-FR-10 | `inspect` (or equivalent) lists available and unavailable backends/devices/providers with reasons. | CLI integration |
| AC-FR-11 | Synthetic workload runs offline on CPU with fixed seed producing deterministic timings under a fake clock. | Unit + integration |
| AC-FR-12 | Requesting CUDA when unavailable exits non-zero without producing a CPU result labelled as CUDA. | Integration / hardware-skip path |
| AC-FR-13 | Report schema separates host-wall and device-event timing fields and records `timing_method`. | Schema + unit |
| AC-FR-14 | Engine uses monotonic ns timestamps for durations; wall-clock used only for report `created_at_utc` and telemetry UTC stamps. | Unit + code review |
| AC-FR-15 | Sync boundaries for each timing mode are documented and covered by tests with a sync-recording fake workload. | Unit + methodology |
| AC-FR-16 | Invalid configs rejected before run (batch_size ≤ 0, measurement_iterations ≤ 0, concurrency ≤ 0, negative warmup, non-positive interval/timeout when set). | Unit tests |
| AC-FR-17 | Aggregation ignores warmup and failed samples as defined; optional raw artifact export does not invent samples. | Unit tests |
| AC-FR-18 | Null metrics carry availability + reason; zeros only when a provider returned a genuine zero reading. | Unit tests |
| AC-FR-19 | CLI exposes `--help`, `version`, `inspect`, `benchmark`, `report`, `compare`. | CLI integration |
| AC-FR-20 | Invalid usage and unsupported requested capability yield non-zero exits distinct from success. | CLI integration |
| AC-FR-21 | Interrupted write does not leave a truncated final path when atomic replace is supported. | Unit / integration |
| AC-FR-22 | Report records `telemetry_interval_ms` when telemetry was enabled. | Schema + unit |
| AC-FR-23 | If force-compare exists, output always includes the full difference list. | Unit tests |
| AC-FR-24 | Environment block present; missing optional fields are null/omitted with no run failure. | Integration |
| AC-FR-25 | Same as AC-FR-24 for optional-only absence. | Integration |
| AC-FR-26 | Methodology fields listed in FR-26 appear in every successful or partial report that contains measurements. | Schema |
| AC-FR-27 | Default test and synthetic paths succeed with network disabled (or with no network calls asserted). | Integration boundary test |
| AC-FR-28 | Report fixtures and serializers never embed tensors/weights/secrets. | Unit / boundary |
| AC-FR-29 | Fake workload `cleanup` is always invoked after prepare, including on invoke failure. | Unit tests |
| AC-FR-30 | One failing concurrent request leaves sibling outcomes intact; timeouts counted separately. | Unit tests |

**Non-functional** (`REQUIREMENTS.md` §4.2):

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

### A.5 Requirements → acceptance criteria traceability

One-to-one mapping as declared in `REQUIREMENTS.md` §2–§4 (each FR/NFR lists its AC ID):

| Requirement | Acceptance |
|---|---|
| FR-01 … FR-30 | AC-FR-01 … AC-FR-30 |
| NFR-01 … NFR-15 | AC-NFR-01 … AC-NFR-15 |

Additional source mapping (`REQUIREMENTS.md` §6): HLD goals/non-goals/principles, LLD domain/protocols/CLI, M00 naming, tracker baseline → FR/NFR clusters; milestone mapping M03–M11.

Workload contract requirements (`REQUIREMENTS.md` §5) are not given separate FR IDs; they are implied by FR-05, FR-11, FR-29 and methodology §10 fingerprint fields. Traceability to AC is primarily AC-FR-05, AC-FR-11, AC-FR-29.

### A.6 Ambiguous, contradictory, incomplete, or weakly testable items

| Issue | Source | Nature |
|---|---|---|
| FR-05 notes say “Workload contract §7 of methodology,” but methodology §7 is **Concurrency semantics**; workload contract lives in `REQUIREMENTS.md` §5. | REQUIREMENTS §2.1 FR-05; BENCHMARK_METHODOLOGY §7 | Broken cross-reference / ambiguity |
| FR-15 cites “Methodology §6” for sync; methodology §6 is **Throughput**; sync is §9. | REQUIREMENTS §2.1 FR-15; BENCHMARK_METHODOLOGY §6 vs §9 | Broken cross-reference |
| FR-18 cites “Methodology §8”; §8 is GPU utilization; unsupported/unknown metrics are §13 (related but imprecise). | REQUIREMENTS §2.1 FR-18; BENCHMARK_METHODOLOGY §8, §13 | Incomplete pointer |
| FR-22 cites “Methodology §9”; §9 is Synchronization; telemetry interval/overhead are §8.3 and §12. | REQUIREMENTS §2.1 FR-22; BENCHMARK_METHODOLOGY §9 vs §8.3/§12 | Broken cross-reference |
| FR-17 cites “Methodology §4–5” for aggregation; those sections are percentiles/stdev, not the aggregation phase (§1). | REQUIREMENTS §2.1 FR-17 | Imprecise pointer |
| AC-FR-09 allows incompatible compare to “refuse **or** warn”; methodology §10.2 says first release **SHOULD refuse**. | REQUIREMENTS §4.1 AC-FR-09; BENCHMARK_METHODOLOGY §10.2 | Soft contradiction |
| AC-FR-25 is defined as “Same as AC-FR-24,” so FR-25 lacks a distinct objective criterion. | REQUIREMENTS §4.1 | Weak testability / redundancy |
| FR-20 / AC-FR-20 require non-zero exits but defer the exact table to M08 → codes are not yet objectively fixed. | REQUIREMENTS §2.1 FR-20, §8 | Incomplete until M08 (explicitly deferred) |
| Concurrent offered-request count vs `measurement_iterations` is not specified as a config field for `concurrency > 1`. | BENCHMARK_METHODOLOGY §2 (`measurement_iterations` “sequential mode”); §6.4; §7 | Incomplete for M06 |
| “Offered” requests are required in aggregates but not defined as precisely as completed/failed. | BENCHMARK_METHODOLOGY §7.2; REQUIREMENTS FR-07 | Incomplete definition |
| Priority rule: SHOULD = “required unless explicitly deferred with tracker rationale” — none of FR-21/FR-22/NFR-11/NFR-14 are marked deferred in tracker, so SHOULD items are effectively mandatory unless later deferred. | REQUIREMENTS §2 priority paragraph | Ambiguous process rule |
| DEC-M01-19 text differs between methodology and tracker (see §C). | BENCHMARK_METHODOLOGY §16; TRACKER §9.2 | Contradiction |

---

## B. Benchmark methodology

Source: `docs/BENCHMARK_METHODOLOGY.md` unless noted.

For each topic: (1) what is specified, (2) implementability, (3) unresolved edges.

### B.1 Host wall-clock latency

1. **Specified:** Monotonic duration from immediately before `invoke` (or request start) until immediately after the sync required by the timing mode. Clock: `time.perf_counter_ns()` (or injected test clock). Report unit: ms = `duration_ns / 1_000_000`. Not pure GPU kernel time. Monotonic stamps are not calendar dates. (`§3.1`)
2. **Implementable:** Yes for sequential host_wall with an explicit sync hook.
3. **Edges:** Whether “request start” for concurrent mode equals `started_at_ns` or includes only execution (aligned with `execution_wall_ms` in §3.3/§7.1). Floating-point ms conversion precision not specified beyond IEEE floats.

### B.2 Device-event latency

1. **Specified:** Backend-native device events when supported; separate field set; never mixed into host-wall percentile arrays; unavailable/unsupported with reason; first release may be host-wall-only (OPT-04); `timing_method` states what was measured. (`§3.2`, §9.1)
2. **Implementable:** Conceptually yes; concrete CUDA-event placement deferred to M04 (REQUIREMENTS §8).
3. **Edges:** Exact event bracketing per backend not frozen; `mixed` method requires both but does not define which summary is “primary” for CLI display.

### B.3 Queue waiting time

1. **Specified:** `queue_wait_ms = started_at_ns - submitted_at_ns` when both recorded; separate from `execution_wall_ms = completed_at_ns - started_at_ns`; if indistinguishable, both null with reason; may still record a single execution wall; not GPU time. (`§3.3`, §7.1)
2. **Implementable:** Yes if the scheduler records the three timestamps.
3. **Edges:** No rule for which latency array feeds p50/p95/p99 under concurrency when both queue and execution exist — §6.4 says “latency percentiles use completed-request **execution** (and queue wait separately),” which is usable but should be confirmed in schema field names.

### B.4 Total measurement-window duration

1. **Specified:** `measurement_window_seconds` = monotonic host duration from measurement window open to close (§1 steps 5–7), excluding warmup. Must be strictly positive to publish rates; else throughput unavailable with `invalid_measurement_window`. (`§6.1`)
2. **Implementable:** Yes.
3. **Edges:** Whether window includes post-last-iteration sync already inside the last sample (yes, if sync is inside each iteration) vs extra trailing work; teardown after window close is excluded by definition. Partial runs: window end semantics on timeout not fully detailed beyond allowing `status = partial` (§1).

### B.5 Throughput (numerator / denominator)

1. **Specified:**  
   - Denominator: `measurement_window_seconds`.  
   - Numerators: `completed_requests` (completed in measurement phase); `completed_items` = sum of batch sizes or `completed_requests * batch_size` if constant.  
   - Rates: `requests_per_second` and `items_per_second` as quotients.  
   - Forbidden as primary: `1/mean_latency`, `1/median_latency`, rates from incomplete submissions. (`§6.2`–§6.3`)  
2. **Implementable:** Yes for sequential and concurrent shared-window cases.
3. **Edges:** Zero completed with positive window → rates 0.0 (allowed) vs “unavailable” not distinguished; empty latency with zero completed still coherent. §4.2’s cross-reference “§5–§6 of requirements” is wrong (requirements have no throughput §§5–6).

### B.6 Concurrency and how it is measured

1. **Specified:** Bounded host-side scheduler; max in-flight = `concurrency`. Per-request timestamps and statuses; aggregates for offered/completed/failed/timed_out/cancelled; rates over shared window; warning `concurrency_not_gpu_parallelism` when concurrency > 1; serialize if backend not thread-safe and document. (`§7`, §4.5)
2. **Implementable:** Partially — accounting model is clear; load-generation stop condition is not.
3. **Edges:** No config for total offered requests when `concurrency > 1`; `measurement_iterations` constrained as “≥ 1 (sequential mode)” only (§2). Definition of **offered** unspecified (submitted? accepted? attempted?). Cancellation trigger undefined. Timeout is “request or run” (§2) without choosing which.

### B.7 GPU utilization and telemetry sampling

1. **Specified:** Utilization = provider-reported SM/GPU utilization at sample time (e.g. NVML); not inferred from duration/throughput/latency. Also memory used/total, temperature, power. Independent nullable fields; genuine zeros only if provider returned them. Sampler independent of invoke loop; interval disclosed; default window = measurement phase only; failure → warning, do not drop latency samples. (`§8`)
2. **Implementable:** Yes with fake/null/NVML providers.
3. **Edges:** Which NVML utilization field (GPU vs memory utilization) not named; multi-GPU device string mapping not specified; “GPU activity” as a distinct concept is only negatively defined (not inferred).

### B.8 Warmup and measurement phases

1. **Specified:** Ordered phases in §1: preflight → environment → prepare → warmup (discard timings) → window open (optional sync, start clocks/sampler) → measurement → window close → cleanup → aggregation → validation → export. Warmup iterations ≥ 0; excluded from statistics. (`§1`, §2, §4.6)
2. **Implementable:** Yes.
3. **Edges:** Whether warmup uses the same sync-per-invoke pattern as measurement (“synchronize as required”) is stated loosely; telemetry excluded from warmup by default.

### B.9 Synchronization boundaries

1. **Specified:** Methods `host_wall`, `device_event`, `mixed` (§9.1). Sequential host_wall: optional sync after warmup; per measured iteration start→invoke→synchronize→end; no micro-sync inside invoke unless documented. Async devices: host_wall must include wait that makes completion observable. (`§9`)
2. **Implementable:** Yes for host_wall with a `synchronize()` protocol hook.
3. **Edges:** “Optional” post-warmup sync vs required pre-window sync is soft; device_event bracketing deferred.

### B.10 Percentiles (`statistics.quantiles`, inclusive)

1. **Specified:** `statistics.quantiles(data, n=100, method="inclusive")`; p50/p95/p99 = indices 49/94/98 of the 99-cut list; `percentile_method = stdlib_statistics_quantiles_inclusive_v1`; no exclusive/NumPy/hand-rolled for schema 1.0. (`§4.1`, DEC-M01-10/12)
2. **Implementable:** Yes for n ≥ 2. Audited locally: for a 10-sample list, `quantiles` returns length 99; n=1 raises `StatisticsError` (matches short-circuit note).
3. **Edges:** Document says inputs MAY be sorted; `quantiles` sorts internally — fine. No normative statement whether NaNs are filtered before aggregation (only “finite and non-negative when present” in §3.4).

### B.11 Zero-sample and single-sample behavior

1. **Specified:**  
   - n=0: no 0.0 percentiles; unavailable/empty summary; reason e.g. `no_measured_samples`; sample_count 0; warning `latency_no_samples`. (`§4.2`, §4.5)  
   - n=1: all summary latency fields = x₁; pstdev 0.0; short-circuit (do not call quantiles); warning `latency_single_sample`. (`§4.3`)  
2. **Implementable:** Yes.
3. **Edges:** Exact JSON shape of “unavailable vs empty-summary object” deferred to M07 schema.

### B.12 Small-sample reliability warnings (p50/p95/p99)

1. **Specified:** Codes for n=0, n=1, 2≤n<10 (`latency_small_sample_set`), 10≤n<30 (`latency_limited_tail_precision`), and concurrency>1. Prefer ≥10; ≥30 recommended for p95/p99 discussion. Warnings do not fail the run. (`§4.5`, DEC-M01-19 in methodology as algorithm-change vs tracker mismatch — see §C)
2. **Implementable:** Yes (threshold table is concrete).
3. **Edges:** Warning text is “intent,” not exact strings; whether warnings are required for every report or only when percentiles are emitted is implied but not schema-bound.

### B.13 Population standard deviation (`statistics.pstdev`)

1. **Specified:** Population formula; use `statistics.pstdev`; not `stdev`; n=0 unavailable; n=1 → 0.0; n≥2 pstdev. Metadata must identify population/pstdev; exact field name in M07. (`§5`, DEC-M01-11)
2. **Implementable:** Yes.
3. **Edges:** Serialization field name not frozen.

### B.14 Telemetry overhead

1. **Specified:** Optional; configurable interval; shorter interval may perturb latency; disclose enablement/interval; do not subtract overhead from latency; fingerprint requires matching `telemetry_enabled` and, if enabled, `telemetry_interval_ms`. (`§12`, DEC-M01-17)
2. **Implementable:** Yes for disclosure and fingerprint.
3. **Edges:** §12 prose also says fingerprint “SHOULD treat differing… as surfaced” / “MAY allow match if both disabled” before the **Frozen rule** — frozen rule wins, but the preceding soft language is confusing.

### B.15 Reproducibility and environment metadata

1. **Specified:** Methodology-reproducible = re-run same config for comparable stats within environmental noise; record config, workload identity, seed, methodology IDs, environment; deterministic synthetic preferred; no default downloads; disclose Colab variability; raw samples internal; pin algorithms. Not bit-identical GPU timings. Environment fields listed in FR-24 / methodology §11. (`§11`; REQUIREMENTS FR-24–FR-26)
2. **Implementable:** Yes as a checklist; Colab detection “when reliably detectable” is intentionally soft.
3. **Edges:** No required minimum repeat count for Colab; left to M10 practice.

### B.16 Comparison fingerprint and compatibility

1. **Specified:** Exact match list in §10.1 (workload_id/version, model_fingerprint, backend, device class + index incompatible by default, precision, batch_size, concurrency, input_shape, timing_method, percentile_method, warmup/measurement policy, framework major when both record framework). Hardware mismatch ⇒ incompatible. Schema version mismatch incompatible. Default: refuse (SHOULD) or structured incompatibility; never zero-fill missing deltas. Force (FR-23) still lists all diffs. Telemetry enablement/interval in fingerprint (frozen §12). (`§10`, §12)
2. **Implementable:** Mostly yes.
3. **Edges:** Device string without index (`cuda` vs `cuda:0`); framework present on one report only; “relevant parameters that change compute” in REQUIREMENTS §5 vs exact fingerprint table — parameters beyond listed fields not in §10.1. AC-FR-09 “refuse or warn” vs §10.2 SHOULD refuse.

### B.17 Measurement limitations

1. **Specified:** Twelve limitations in §14 (host≠kernel; concurrency≠GPU parallel; NVML sampled; telemetry overhead; small-n tails; Colab variability; CPU synthetic≠GPU perf; no soft CUDA fallback; TensorRT OOS; pstdev n=1 caveat; inclusive≠NumPy defaults; Project 01 reports not interchangeable).
2. **Implementable:** As documentation/warnings, yes.
3. **Edges:** None beyond noting they constrain claim language, not code paths.

---

## C. Decision register

Every DEC-M01 ID appearing in REQUIREMENTS, BENCHMARK_METHODOLOGY, or TRACKER is listed. **Do not omit.**

| Decision ID | Decision (as written in primary source) | Reason (stated or clearly implied) | Consequences for implementation | Final / deferred |
|---|---|---|---|---|
| DEC-M01-01 | FR/NFR identifiers in REQUIREMENTS are authoritative; tracker §5 is summary; REQUIREMENTS wins on conflict. | Single source of truth for requirements. | Implementers and tests cite REQUIREMENTS, not tracker summaries. | **Final** (REQUIREMENTS §7; TRACKER §9.2) |
| DEC-M01-02 | Metric algorithms and comparison rules authoritative in BENCHMARK_METHODOLOGY. | Single source of truth for metrics. | Engine/tests implement methodology doc. | **Final** |
| DEC-M01-03 | TensorRT remains OPT-03 / deferred; absence not a first-release defect. | Environment/cost; avoid false support. | No TensorRT module/stub that implies support. | **Final for v1 scope** (capability deferred) |
| DEC-M01-04 | No Project 01 dependency; local capability discovery only. | Workspace project≠project import rule; freeze. | Do not import `gpu_system_inspector` or depend on it. | **Final** |
| DEC-M01-05 | Schema family `inferforge.inference_bench.report` starts at `1.0` with one percentile and stddev definition. | Versioned reports. | First exporters emit 1.0 only. | **Final** |
| DEC-M01-06 | Changing percentile or stddev algorithms requires a new schema version. | Prevent silent metric drift. | Algorithm edits bump schema. | **Final** |
| DEC-M01-07 | *(not assigned)* | — | — | **N/A — unused ID** |
| DEC-M01-08 | *(not assigned)* | — | — | **N/A — unused ID** |
| DEC-M01-09 | *(not assigned)* | — | — | **N/A — unused ID** |
| DEC-M01-10 | Percentiles via `statistics.quantiles(..., n=100, method="inclusive")`; p50/p95/p99 at indices 49/94/98. | Stdlib, reproducible, M00 proposal. | Implement exact API + indices; test vs stdlib oracle. | **Final** (methodology §16) |
| DEC-M01-11 | Stddev via `statistics.pstdev` (population). | Measured set is the whole run. | Use pstdev, not stdev. | **Final** |
| DEC-M01-12 | `percentile_method = stdlib_statistics_quantiles_inclusive_v1`. | Pin algorithm identity in reports. | Constant string in reports/schema. | **Final** |
| DEC-M01-13 | Zero samples → unavailable metrics; never synthetic zeros. | Honest missing data. | Empty-summary path mandatory. | **Final** |
| DEC-M01-14 | Single sample → flat percentiles; pstdev 0.0; reliability warning required. | quantiles needs n≥2; honesty. | Short-circuit + warning. | **Final** |
| DEC-M01-15 | No default outlier removal in schema 1.0. | Avoid silent sample dropping. | All valid completed samples included. | **Final** |
| DEC-M01-16 | Throughput = completed work / measurement window; not `1/mean_latency`. | Correct under batching/concurrency. | Primary rates are quotients only. | **Final** |
| DEC-M01-17 | Default comparison uses §10 fingerprint; telemetry enablement/interval included. | Comparable overhead regimes. | Fingerprint fields include telemetry flags. | **Final** |
| DEC-M01-18 | GPU utilization only from a telemetry provider reading, never inferred. | Evidence integrity. | No util-from-duration heuristics. | **Final** |
| DEC-M01-19 | **CONFLICT — two texts recorded:** Methodology §16: “Algorithm changes require a new schema version.” TRACKER §9.2: “Small-n reliability warnings are mandatory as specified.” | — | Implementers cannot trust a single meaning for DEC-M01-19 without reconciliation. Note: algorithm-change rule is already DEC-M01-06; small-n warnings are specified in methodology §4.5. | **Not final until reconciled** |

M00-related naming/dependency choices referenced by M01 but not DEC-M01-*: distribution `02-inference-bench`, import `inference_bench`, CLI `inferforge-bench` (TRACKER §8.3). Not re-numbered as DEC-M01.

---

## D. Cross-document consistency

Documents compared: REQUIREMENTS, BENCHMARK_METHODOLOGY, TRACKER, HIGH_LEVEL_DESIGN, LOW_LEVEL_DESIGN.

### D.1 Conflicting or diverging definitions

| Topic | Conflict | Sources |
|---|---|---|
| DEC-M01-19 | Methodology vs tracker disagree on the decision text (see §C). | BENCHMARK_METHODOLOGY §16; TRACKER §9.2 |
| Incompatible compare default | AC-FR-09 “refuse or warn”; methodology first release SHOULD refuse; LLD “refuse or prominently warn.” | REQUIREMENTS §4.1; BENCHMARK_METHODOLOGY §10.2; LLD §9 |
| `timeout_seconds` validation | FR-16 / AC-FR-16 / LLD: if set, must be **positive**. Methodology §2: “≥ 0 if set; > 0 when used as a deadline.” | REQUIREMENTS FR-16; LLD §3.2; BENCHMARK_METHODOLOGY §2 |
| Section cross-references | FR-05/15/17/18/22 point at wrong methodology sections. | REQUIREMENTS §2.1; BENCHMARK_METHODOLOGY TOC |
| Package / import naming | LLD proposes `inferforge_inference_bench`; M00/TRACKER/REQUIREMENTS use application style `inference_bench` / `02-inference-bench`. Documented as intentional adaptation, but LLD text is stale. | LLD §2; TRACKER §8.3; REQUIREMENTS FR-19 |
| Project 01 reuse wording | TRACKER §1 still says “Reuse Project 01 only through stable, documented interfaces”; DEC-M01-04 / HLD §10 prefer no private dependency and local abstraction if no stable shared contract. Not a hard API conflict if interpreted as “do not use privates,” but soft tension with “reuse.” | TRACKER §1; DEC-M01-04; HLD §10 |
| Enum serialization precedent | LLD: lowercase enum strings; Project 01 uses uppercase StrEnum values. Project 02 LLD choice stands but differs from Project 01 house style. | LLD §3.1; (Project 01 practice noted in TRACKER §8.2) |

### D.2 Requirements missing from design (or only weakly designed)

| Requirement cluster | Gap |
|---|---|
| FR-20 exit codes | LLD §11 lists error types; no numeric exit table (explicitly deferred M08). |
| NFR-11 coverage 92% | Present in TRACKER M00 sketch and REQUIREMENTS; not in HLD/LLD. |
| Concurrent total request budget | HLD UC-03 and LLD concurrency discuss offered counts; no config field beyond `concurrency` + sequential `measurement_iterations`. |
| CSV export modes | LLD §9 mentions row-per-run vs row-per-sample; REQUIREMENTS FR-08 requires CSV but does not freeze modes. |
| Force-compare CLI flag | FR-23 MAY; LLD mentions force; no flag name. |

### D.3 Design features without matching requirements

| Design feature | Notes |
|---|---|
| LLD `BackendKind.tensorrt` | Covered as OPT-03 deferred / EX-05; not a missing FR, but enum implies future value. |
| LLD multi-package layout (`cli/`, `application/`, …) | Explicitly deferred to M02 packaging vs M00 flat modules (methodology §17; TRACKER §9.3). No FR mandates either layout. |
| HLD “may consume stable public outputs or interfaces from Project 01” | Softened by DEC-M01-04 to local discovery; no FR requires Project 01 integration. |
| LLD error class list | Mapped loosely to FR-12/FR-20/NFR-06; not individually required by ID. |
| Validate subcommand | TRACKER M08 checklist mentions “validate”; FR-19 lists help/version/inspect/benchmark/report/compare — **no FR for `validate`**. | TRACKER §4 M08; REQUIREMENTS FR-19; LLD §10 |

### D.4 Deferred decisions that affect implementation

- TensorRT (OPT-03 / DEC-M01-03)
- Device-event timing for PyTorch v1 (OPT-04 / REQUIREMENTS §8)
- CLI exit-code table (M08)
- Shared root ruff first-party + lockfile (M02 owner)
- Coverage threshold confirmation (M02/M09)
- Schema field names for stddev definition and empty latency summary shape (M07)
- Module layout flat vs LLD packages (M02)
- Concurrent load stop condition / offered request parameter (M06)

### D.5 Metric names, schema, CLI, acceptance mismatches

| Item | Status |
|---|---|
| Schema name `inferforge.inference_bench.report` / version `1.0` | Consistent across REQUIREMENTS FR-08, methodology header, TRACKER §8.3/§9 |
| CLI `inferforge-bench` | Consistent REQUIREMENTS FR-19, LLD §10 (proposed), TRACKER §8.3 |
| Latency field names | Consistent LLD §3.4 and methodology §3.4 / FR-03 |
| Throughput field names | Consistent LLD §3.5 and methodology §6 |
| `percentile_method` string | Frozen in methodology; not repeated in LLD (LLD predates choice) — expected |
| AC-FR-09 vs methodology refuse policy | Soft mismatch (see D.1) |
| TRACKER M08 “validate” vs FR-19 command set | Mismatch |

---

## E. Reviewer attention points

Explicit answers for external review:

### E.1 Are the percentile rules implementable for zero, one, and small sample counts?

**Yes, with documented short-circuits.**  
- n=0: unavailable summary, no zero percentiles, warning code `latency_no_samples` (BENCHMARK_METHODOLOGY §4.2, §4.5).  
- n=1: flat percentiles, pstdev 0.0, do not call `quantiles`, warning `latency_single_sample` (§4.3). Confirmed `statistics.quantiles` rejects n=1.  
- n≥2: inclusive quantiles indices 49/94/98 (§4.1). Small-n warnings at 2–9 and 10–29 (§4.5).  
**Residual:** exact JSON encoding of unavailable summary deferred to M07.

### E.2 Are host latency, device latency, queue waiting time, and measurement-window duration clearly separated?

**Yes at the definition level.**  
Host wall (§3.1), device-event (§3.2), queue wait (§3.3), window (§6.1) are distinct. FR-13 / NFR-02 reinforce separation.  
**Residual:** concurrent “primary” latency field naming vs `execution_wall_ms`; `mixed` timing primary display.

### E.3 Is throughput correctly defined for the measurement window?

**Yes for the primary claim.** Completed requests/items ÷ `measurement_window_seconds`; warmup excluded; `1/mean` forbidden as primary (§6). Aligns with FR-04 / AC-FR-04 / HLD §8 / LLD §6.  
**Residual:** behavior when completed=0 but window>0 (zeros vs unavailable) not explicit.

### E.4 Can concurrency be measured without ambiguity?

**Partially.** Per-request lifecycle and aggregates are clear (§7); GPU-parallelism non-claim is clear.  
**Ambiguities remain:** definition of **offered**; total request budget vs `measurement_iterations` for concurrency>1; request vs run timeout; thread-pool vs async model. These should be fixed before or during M06, preferably before implementation starts coding the scheduler.

### E.5 Is GPU utilization distinguished from GPU activity and sampled telemetry?

**Yes.** Utilization is provider-sampled (NVML-like), not inferred from activity proxies (§8.1, DEC-M01-18). Limitations §14.3 state it is a sampled driver view, not exact kernel fraction. Telemetry is a sample stream with interval, not a latency substitute (§8.3, §12).

### E.6 Can two reports be compared safely using the proposed fingerprint?

**Mostly yes for default path**, if §10.1 + telemetry frozen rule are implemented strictly and incompatible pairs refuse.  
**Risks:** AC-FR-09 allowing “warn” instead of refuse; device string normalization; one-sided framework metadata; workload `parameters` that change compute but are outside fingerprint (§ REQUIREMENTS §5 vs methodology §10.1).

### E.7 Are missing or unsupported hardware metrics represented honestly rather than as zero?

**Yes, as written.** FR-06, FR-18, methodology §8.2, §13, DEC-M01-13, HLD §7.5: null + availability/reason; zero only for genuine provider zeros.

### E.8 Are CPU-only and GPU-capable environments distinguished clearly?

**Yes.** NFR-01 / FR-11 / FR-12 / OPT-01 / hardware marker NFR-10: CPU synthetic path required; requested CUDA fails closed; hardware tests opt-in; reports record actual backend/device. Limitations §14.7–§14.8 reinforce CPU tests ≠ GPU evidence.

### E.9 Are all acceptance criteria objectively testable?

**Mostly yes; exceptions:**

| AC | Concern |
|---|---|
| AC-FR-25 | Duplicate of AC-FR-24; no distinct assertion. |
| AC-FR-09 | “Refuse or warn” allows two behaviors. |
| AC-FR-14 | Allows “code review” in addition to unit tests. |
| AC-FR-20 | Non-zero required but numeric table deferred → testable at class level only until M08. |
| AC-NFR-08 / AC-NFR-13 / AC-NFR-15 | Process/tracker criteria, not code unit tests — still objectively checkable via git/tracker. |
| AC-FR-07 | Includes “docs review” for non-claim language. |

---

## F. Recommended corrections

Only genuine issues. No silent architectural invention.

### F.1 Blocking issues

Fix before treating M01 as implementation-ready input (documentation corrections only; still not M02 code):

1. **Reconcile DEC-M01-19**  
   - **Problem:** TRACKER §9.2 and BENCHMARK_METHODOLOGY §16 assign different meanings.  
   - **Why blocking:** Decision register is inconsistent; algorithm-versioning is already DEC-M01-06.  
   - **Suggested fix direction (for owner/author):** Pick one meaning; if small-n warnings need an ID, assign DEC-M01-19 to warnings and keep algorithm bumps as DEC-M01-06; update the other document.  
   - *This review package does not apply that fix.*

2. **Fix broken methodology section citations in REQUIREMENTS**  
   - FR-05, FR-15, FR-17, FR-18, FR-22 point at wrong or imprecise sections (§A.6).  
   - **Why blocking for implementers:** Wrong section references send readers to throughput/concurrency/sync incorrectly.

3. **Resolve `timeout_seconds = 0` legality**  
   - Methodology §2 vs FR-16 / LLD §3.2 disagree.  
   - **Why blocking:** Config validation tests (AC-FR-16) cannot be written unambiguously.

### F.2 Important clarifications

1. **Concurrent load stop condition:** Define how many requests are offered when `concurrency > 1` (e.g. `measurement_iterations` means total measured requests, or add `total_requests`). Sources: BENCHMARK_METHODOLOGY §2, §6.4, §7; HLD UC-03.
2. **Define `offered` requests** precisely (submitted vs accepted vs started attempts). Source: BENCHMARK_METHODOLOGY §7.2; FR-07.
3. **Harden default compare policy:** Align AC-FR-09 with methodology §10.2 (prefer refuse for first release).
4. **Fingerprint vs workload parameters:** State whether `WorkloadSpec.parameters` that affect compute are inside or outside the fingerprint. Sources: REQUIREMENTS §5; BENCHMARK_METHODOLOGY §10.1.
5. **Remove or rewrite AC-FR-25** so FR-25 has a distinct test (or merge FR-25 into FR-24).
6. **TRACKER M08 `validate` vs FR-19:** Add a requirement or drop `validate` from the checklist.
7. **Stale LLD package name:** Annotate LLD §2 that M00 naming supersedes `inferforge_inference_bench` (documentation hygiene; not a code change).
8. **Clarify §12 soft vs frozen fingerprint language** so only the frozen telemetry match rule remains.

### F.3 Non-blocking observations

1. DEC-M01-07/08/09 unused — harmless gap; document as reserved/unused.
2. Module layout flat vs LLD packages already flagged for M02 (methodology §17; TRACKER §9.3).
3. Exit-code table deferred to M08 — acceptable if FR-20 remains class-level until then.
4. OPT-04 device-event timing deferred — acceptable; host wall remains mandatory.
5. CSV mode details can wait for M07 if FR-08’s “documented mode” is satisfied then.
6. Inclusive quantiles vs NumPy defaults already disclosed in limitations §14.11.
7. Pre-existing dirty git tree outside Project 02 is unrelated to M01 content quality (TRACKER §8.1).

---

## G. Validation checklist (this audit task)

| Check | Result |
|---|---|
| `docs/REQUIREMENTS.md` read completely | Yes |
| `docs/BENCHMARK_METHODOLOGY.md` read completely | Yes |
| `TRACKER.md` read completely | Yes |
| HLD/LLD read for comparison | Yes (not modified) |
| Review package invents benchmark results or hardware claims | No |
| Findings cite paths/section headings | Yes |
| Implementation code changed | No (`src/` still absent) |
| Files outside `projects/02-inference-bench/` modified by this task | No (only new file under `docs/`) |
| Project 01 touched | Untouched by this task |
| M02 started | No |
| Existing M01 requirement/methodology/tracker files edited by this task | No — only added `docs/M01_REVIEW_PACKAGE.md` |

---

## H. Audit conclusion (for external reviewer)

M01 successfully freezes a large, mostly coherent requirements and methodology surface suitable for later implementation. Percentiles, pstdev, zero/single-sample handling, throughput window math, honest missing metrics, and CPU-vs-GPU fail-closed behavior are specified with enough precision to implement and test.

Before authorizing M02 as “requirements locked,” the external reviewer should treat **DEC-M01-19 inconsistency**, **wrong REQUIREMENTS→methodology section pointers**, and **timeout_seconds validation conflict** as documentation defects to correct (or explicitly waive). Concurrent offered-load parameterization is the largest methodological gap affecting a later milestone (M06) and should be clarified before scheduler implementation, even if M02 (package interfaces) can proceed after the blocking doc fixes.

---

## I. Post-audit correction record (2026-12-07)

**Scope:** Documentation corrections only inside `projects/02-inference-bench/`. No implementation. M02 not started.  
**Files updated:** `docs/REQUIREMENTS.md`, `docs/BENCHMARK_METHODOLOGY.md`, `TRACKER.md`, `HIGH_LEVEL_DESIGN.md`, `LOW_LEVEL_DESIGN.md`, this file.

### I.1 Blocking issues

| Original issue | Correction made | Final decision | Affected sections |
|---|---|---|---|
| **DEC-M01-19 conflict** — methodology §16 said “algorithm changes require new schema”; tracker §9.2 said “small-n warnings mandatory.” | Methodology §16 DEC-M01-19 rewritten to mandatory §4.5 warnings. DEC-M01-06 expanded to own calculation-semantics → schema bump, and to distinguish editorial non-semantic edits. Tracker §9.2 aligned. | **DEC-M01-19** = mandatory small-n reliability warnings. **DEC-M01-06** = calculation-semantics changes require new `schema_version` (schema compatibility = that versioned contract). | REQUIREMENTS §7; BENCHMARK_METHODOLOGY §16; TRACKER §9.2, §10 |
| **Broken section references** — FR-05/15/17/18/22 (and related) pointed at wrong methodology sections. | Retargeted all FR methodology notes; verified remaining refs (FR-03→§§3–5, FR-04→§6, FR-06→§8, FR-07→§7, FR-09→§10, FR-13→§3, FR-14→§3.1, FR-16→§2). Fixed methodology §4.2 bad “requirements §§5–6” cross-ref. | Cross-references match actual headings. | REQUIREMENTS §2.1; BENCHMARK_METHODOLOGY §4.2 |
| **`timeout_seconds` conflict** — methodology allowed `≥ 0`; FR-16/LLD required positive if set. | Unified rule: omitted/null = no timeout; if supplied must be `> 0`; `0` invalid. Added methodology §2.1 table; aligned FR-16, AC-FR-16, LLD §3.2; per-request deadline from `submitted_at_ns` in §7.5. | **DEC-M01-21** | REQUIREMENTS FR-16, AC-FR-16, §7; BENCHMARK_METHODOLOGY §2, §2.1, §7.5; LLD §3.2 |

### I.2 Important clarifications

| Original issue | Correction made | Final decision | Affected sections |
|---|---|---|---|
| Concurrent offered budget / offered meaning | `measurement_iterations` is offered request budget at every concurrency; lifecycle table for offered/started/completed/failed/timed_out/cancelled/rejected; invariant `offered = completed+failed+timed_out+cancelled`; throughput no double-count (§6.5). | **DEC-M01-20** | BENCHMARK_METHODOLOGY §2, §6.4–§6.5, §7; REQUIREMENTS FR-07, AC-FR-07; LLD §3.2 |
| AC-FR-09 “refuse or warn” | Default compare **must refuse** incompatible fingerprints; force-compare is sole exception. HLD UC-06 and LLD §9 aligned. | **DEC-M01-22** | REQUIREMENTS FR-09, AC-FR-09; BENCHMARK_METHODOLOGY §10.2–§10.3; HLD UC-06; LLD comparison subsection |
| Workload parameters vs fingerprint | REQUIREMENTS §5.1: semantic `workload_parameters` (JSON-normalized) in fingerprint; operational `metadata` out; dedicated fields win over duplicates. Fingerprint table adds `workload_parameters`, `seed`, telemetry rules. | **DEC-M01-23** | REQUIREMENTS §5.1; BENCHMARK_METHODOLOGY §10.1; LLD WorkloadSpec / metadata notes |
| AC-FR-25 duplicate | Rewrote AC-FR-24 (environment block honesty) and AC-FR-25 (CPU run succeeds with all optional GPU/driver/CUDA/framework/Colab fields absent). FR-25 retained. | Traceability preserved; AC-FR-25 objectively distinct. | REQUIREMENTS §4.1 |
| M08 `validate` vs FR-19 | Removed separate validate from TRACKER M08; FR-19 states validation is embedded; LLD CLI list aligned. | **DEC-M01-24** | REQUIREMENTS FR-19, §7; TRACKER §3 M08, §4 M08; LLD §10 |

### I.3 Additional hygiene in the same pass

- LLD §2 naming note: `inference_bench` supersedes `inferforge_inference_bench`.
- Methodology §12: removed soft contradictory fingerprint prose; frozen rule only.
- HLD §11: notes M00 naming.

### I.4 Remaining non-blocking observations

1. DEC-M01-07/08/09 remain unused IDs.
2. Exact CLI numeric exit-code table still deferred to M08 (FR-20).
3. Device-event timing depth for PyTorch still OPT-04 / M04.
4. CSV export mode details still M07.
5. Exact JSON shape of unavailable latency summary still M07.
6. Module layout flat vs packaged tree still M02.
7. Pre-existing dirty tree outside Project 02 remains unrelated and untouched.
8. Cancellation *triggers* beyond run abort are only sketched; first release may keep cancellation rare — acceptable non-blocking detail for M06 tests to pin.

### I.5 Integrity (correction pass)

| Check | Result |
|---|---|
| Implementation / package / installs | None |
| Root `pyproject.toml`, `uv.lock`, Ruff, shared scripts | Untouched |
| Project 01 | Untouched |
| M02 | Not started |
| M01 acceptance | **Corrections complete; awaiting external re-review — not fully accepted yet** |
