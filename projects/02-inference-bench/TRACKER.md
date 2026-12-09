# InferForge Project 02 — Execution Tracker

**Project:** InferForge InferenceBench  
**Status:** M01–M11 complete. M10 owner-accepted 2026-12-09 (Colab T4). M11 owner-accepted 2026-12-09. No agent commit/push; HEAD remains pre-existing.  
**Target GPU validation:** Google Colab NVIDIA Tesla T4  
**Repository:** `nawalkumar/InferForge`  
**Project directory:** `projects/02-inference-bench/`

> Cursor must update this file at the end of every milestone and after every meaningful implementation session. Never mark a task complete without recorded evidence.

## 1. Non-negotiable constraints

- Project 01 is frozen. Do not modify its source, tests, documentation, approved evidence, or history.
- Do not rewrite Git history, force-push, reset, clean, delete, or overwrite user work.
- Inspect the existing repository and its conventions before designing implementation details.
- Reuse Project 01 only through stable, documented interfaces. Do not create a hard dependency on its private internals.
- No fabricated GPU results, profiler output, speedups, or hardware claims.
- TensorRT, Nsight, and hardware-specific capabilities must be optional and capability-gated.
- CPU-only development and tests must work without CUDA, PyTorch, TensorRT, or an NVIDIA GPU unless a test is explicitly marked hardware-required.
- Do not silently substitute CPU execution for a requested GPU benchmark. Report the actual backend/device.
- Never compare results as equivalent when workload, model, precision, batch size, concurrency, warmup, hardware, software versions, or measurement method differ.
- Do not download large models or datasets automatically. Use small deterministic synthetic workloads by default.
- Ask the owner before adding paid services, credentials, external data uploads, destructive operations, changing Project 01, or making public releases.

## 2. Status legend

- `NOT_STARTED` — not yet investigated or implemented.
- `IN_PROGRESS` — actively being implemented.
- `BLOCKED` — dependency or owner decision prevents progress.
- `DONE` — acceptance criteria met and evidence recorded.
- `DEFERRED` — intentionally postponed with rationale.
- `FAILED` — attempted and failed; retain diagnostic evidence.

## 3. Milestones

| ID | Milestone | Status | Exit evidence |
|---|---|---|---|
| M00 | Repository reconnaissance and safety baseline | DONE | §8 below. Inspected 2026-12-07. No implementation. Project 01 source/tests/pyproject untouched by this session. |
| M01 | Requirements, scope and benchmark methodology | DONE (accepted) | External re-review accepted §10 / M01_REVIEW_PACKAGE §I. Evidence: REQUIREMENTS, BENCHMARK_METHODOLOGY, §9–§10. |
| M02 | Package architecture and public interfaces | DONE | §11. Package `inference_bench`; 46 tests; coverage 95.13%; isolated CPU install; P01 2757 passed / 14 deselected |
| M03 | Core benchmark engine and statistics | DONE | §12. Engine + statistics; 93 tests; coverage 95.63%; DEC-M03; sequential host-wall only |
| M04 | Workload and model adapters | DONE | §13. `synthetic-matmul`; CPU + lazy PyTorch CUDA; 134 tests; coverage 96.02%; DEC-M04 |
| M05 | Device telemetry and sampling | DONE | §14. NVML optional + collector; 157 tests; coverage 93.61%; DEC-M05; fake-NVML only |
| M06 | Concurrency and load generation | DONE | §15. Corrected window/straggler/shutdown; 185 tests; coverage 92.69%; DEC-M06 |
| M07 | Reports, schemas and comparisons | DONE | §16. JSON/CSV + fingerprint compare; 219 tests; coverage 92.29%; DEC-M07 |
| M08 | CLI and user experience | DONE | §17. Full CLI; 245 tests; coverage 92.68%; DEC-M08 |
| M09 | Unit, integration, reliability and quality gates | DONE | §18. `run_quality_gates.py`; 249 passed / 1 deselected; coverage 92.68%; DEC-M09; no CI invented |
| M10 | Colab Tesla T4 validation | DONE (owner-accepted) | §19. Colab T4 evidence `evidence/m10-rerun-02/`; scenarios A–F pass; SHA256 17/17 verified; owner-accepted 2026-12-09 |
| M11 | Documentation, demo and release audit | DONE (owner-accepted) | §20. README/CONTRIBUTING/examples; claim audit; gates 9/9; no public release; no commit; owner-accepted 2026-12-09 |

## 4. Detailed task checklist

### M00 — Repository reconnaissance
- [x] Inspect root tree, `pyproject.toml`, uv workspace configuration and package naming.
- [x] Inspect Project 01 directory and its documented public interfaces only.
- [x] Inspect existing tests, CI, lint/type-check tools, license and contribution conventions.
- [x] Record current Git branch, status, latest commit and untracked files.
- [x] Confirm Project 01 files and evidence are untouched.
- [x] Propose exact Project 02 file layout before creating files.
- [x] Report conflicts or ambiguities; do not guess repository conventions.

### M01 — Requirements and methodology
- [x] Define functional requirements FR-01 onward.
- [x] Define non-functional requirements NFR-01 onward.
- [x] Define latency, throughput, concurrency, memory and utilization precisely.
- [x] Define warmup, synchronization, repetitions and outlier handling.
- [x] Define inference workload contract and workload identity.
- [x] Define comparison compatibility rules.
- [x] Define unsupported/unknown metric behavior.
- [x] Document scope exclusions and optional capabilities.

### M02 — Architecture and interfaces
- [x] Define package boundaries and dependency direction.
- [x] Define typed domain models and protocols.
- [x] Define backend and telemetry adapter contracts.
- [x] Define event/sample lifecycle and error model.
- [x] Define report schema versioning and compatibility.
- [x] Add architecture decision records for material choices.

### M03 — Core benchmark engine
- [x] Implement monotonic high-resolution timing.
- [x] Implement warmup and measured iterations.
- [x] Implement device/backend synchronization where supported.
- [x] Implement p50/p95/p99 and min/mean/max/stddev.
- [x] Implement throughput with clearly defined numerator and duration.
- [x] Separate host wall time from device event time.
- [x] Test empty, tiny, noisy, and deterministic sample sets.

### M04 — Workloads and adapters
- [x] Implement deterministic synthetic workload(s).
- [x] Define a workload protocol independent of framework.
- [x] Implement PyTorch adapter only when dependency is available.
- [x] Detect CUDA availability and actual selected device.
- [x] Make TensorRT an optional future/feature-gated adapter; do not imply it is implemented until tested.
- [x] Fail clearly on unsupported requested backend/device.

### M05 — Device telemetry
- [x] Define telemetry provider protocol.
- [x] Implement unavailable-provider behavior.
- [x] Add optional NVML provider if supported by repository dependencies and environment.
- [x] Capture GPU utilization, memory used/total, temperature and power only when genuinely available.
- [x] Timestamp samples and preserve missing values as null with reason.
- [x] Test with deterministic fake telemetry provider.

### M06 — Concurrency and load
- [x] Define concurrency semantics and request lifecycle.
- [x] Record offered, completed, failed and timed-out requests separately.
- [x] Record queue/wait time separately from execution time where measurable.
- [x] Avoid claiming true parallel GPU execution from host-side concurrent callers.
- [x] Test bounded concurrency, cancellation and error isolation.
- [x] Document limitations of the first implementation.

### M07 — Reporting and comparison
- [x] Define versioned report model.
- [x] Include environment, hardware, software, workload and methodology metadata.
- [x] Export JSON and CSV.
- [x] Validate reports before writing.
- [x] Compare only compatible benchmark records by default.
- [x] Explain incompatible fields and allow explicit override only with warnings.
- [x] Never manufacture missing measurements.

### M08 — CLI
- [x] Provide `--help` and version.
- [x] Provide environment/device inspection (`inspect`).
- [x] Provide benchmark execution with explicit backend/device (includes config preflight validation; no separate `validate` subcommand — DEC-M01-24).
- [x] Provide report display/export.
- [x] Provide report comparison (default refuse on incompatible fingerprint; optional force).
- [x] Use non-zero exit codes for invalid input, failed requested capability, and default incompatible compare.
- [x] Add CLI integration tests.

### M09 — Quality
- [x] Unit tests run without GPU.
- [x] Integration tests use fakes/mocks where possible.
- [x] Hardware tests are marked and skipped with explicit reasons when unavailable.
- [x] Run repository-standard formatter/linter/type checker.
- [x] Run complete test suite.
- [x] Review dependency footprint and license compatibility.
- [x] Review exception handling, resource cleanup and deterministic behavior.

### M10 — Colab T4 validation
- [x] Create reproducible Colab notebook or documented notebook workflow.
- [x] Capture Python, OS, driver, CUDA, framework, GPU name and memory metadata.
- [x] Run a small synthetic inference workload first.
- [x] Run warmup and repeated measurements.
- [x] Capture telemetry where available.
- [x] Save raw report artifacts and execution logs.
- [x] Label the evidence as Colab Tesla T4 and date/time.
- [x] Review all results; do not convert unavailable metrics to zero. *(null policy preserved; no fabricated values)*
- [x] Owner reviews evidence before any hardware-validation status is claimed. *(owner-accepted 2026-12-09)*

### M11 — Finalization
- [x] Complete README installation and quickstart.
- [x] Document CPU-only and Colab paths.
- [x] Document limitations and optional dependencies.
- [x] Prepare concise terminal demo and expected outputs.
- [x] Audit all claims against actual evidence.
- [x] Confirm Project 01 unchanged.
- [x] Summarize completed/deferred/blocked work and exact commit.

## 5. Requirements baseline

Authoritative text: [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md). Metric algorithms: [docs/BENCHMARK_METHODOLOGY.md](docs/BENCHMARK_METHODOLOGY.md). Summary only below.

### Functional requirements (summary)
- **FR-01–FR-04:** Declared run; warmup separated; latency distribution; documented throughput.
- **FR-05–FR-08:** Config/workload metadata; optional telemetry; concurrency accounting; versioned JSON/CSV.
- **FR-09–FR-11:** Compatible compare; honest capabilities; deterministic synthetic workload.
- **FR-12–FR-18:** Explicit backend/device; host vs device timing; monotonic clock; sync; config validation; valid-sample aggregation; no zero-for-missing.
- **FR-19–FR-23:** CLI surface; non-zero exits; atomic write; disclosed telemetry interval; optional force-compare with visible diffs.
- **FR-24–FR-30:** Environment metadata; methodology fields; offline default; no secrets/tensors in reports; cleanup; bounded concurrency.

### Non-functional requirements (summary)
- **NFR-01–NFR-08:** CPU-only core; documented timing; disclosed overhead knobs; self-describing reports; lazy optional deps; explicit failures; offline tests; Project 01 unchanged.
- **NFR-09–NFR-15:** Empty runtime deps; gated hardware tests; repo quality gates; Apache-2.0 / private classifier; no fabricated evidence; argparse only; Colab evidence owner-reviewed.

### Acceptance criteria
Full AC-FR-* and AC-NFR-* tables live in [docs/REQUIREMENTS.md §4](docs/REQUIREMENTS.md). M03+ tests must cite those IDs.

## 6. Decisions requiring owner approval

Cursor must stop and ask before:
- changing Project 01 or shared root configuration in a way that could affect it;
- introducing a new mandatory heavy dependency;
- adding cloud services, API keys, credentials or paid resources;
- downloading large models/datasets;
- deleting files, Docker resources, volumes or images;
- rewriting history, force pushing, tagging a release or publishing;
- making claims that a hardware result is validated without owner review.

## 7. Session log

Append entries in reverse chronological order. Include date, milestone, files changed, commands/tests run, results, unresolved issues and next action.

| Date | Milestone | Summary / evidence | Next action |
|---|---|---|---|
| 2026-12-09 | M11 | **Owner acceptance.** Documentation/demo/release audit accepted. Evidence §20. README install/quickstart + CPU/Colab paths; CONTRIBUTING; `examples/demo_cpu.sh`; DEC-M11; claim audit vs `evidence/m10-rerun-02/`. Quality gates **9/9**. P02 **278 passed** / 2 deselected; coverage 92.51%. Root 34; P01 2757 / 14 deselected. Project 01 source/tests/pyproject untouched; pre-existing Project 01 docs/notebook dirt preserved and not edited in M11. No PyPI publish. No commit/push. HEAD `33de228`. | Owner may commit separately. |
| 2026-12-09 | M11 | Documentation/demo/release audit complete. Evidence §20. README install/quickstart + CPU/Colab paths; CONTRIBUTING; `examples/demo_cpu.sh`; DEC-M11; claim audit vs `evidence/m10-rerun-02/`. Quality gates **9/9**. P02 **278 passed** / 2 deselected; coverage 92.51%. Root 34; P01 2757 / 14 deselected. Project 01 `src/`/`tests/`/`pyproject.toml` untouched. No PyPI publish. No commit/push. HEAD `33de228`. | Owner review of M11 docs; owner may commit separately. |
| 2026-12-09 | M10 | **Owner acceptance.** Hardware: Google Colab Tesla T4. Evidence: `evidence/m10-rerun-02/` (validation summary verdict left as `PASSED_PENDING_OWNER_REVIEW`; acceptance recorded here). Scenarios A–F all passed. CUDA benchmark completed=20. Telemetry: NVML, 2 samples, Tesla T4 UUID correlated; configured interval 100 ms with observed delta ≈8.94 ms (not a 100 ms cadence claim); observed GPU util samples were 0% (not sustained-load evidence). CPU benchmark completed. Concurrency: completed=8 failed=0 timed_out=0. Force compare OK. SHA256SUMS: **17/17** verified in Colab and locally. Telemetry extraction regression: **7 passed**. Checksum-covered evidence files not edited. M11 authorized. No commit/push. | Proceed with M11. |
| 2026-12-08 | M10-CORRECTION | Telemetry evidence extraction fix. Harness wrongly read top-level `telemetry_samples` / `telemetry_interval_ms`; exported reports nest under `telemetry.*` (M07). `scenario_telemetry_observations` corrected; unit regressions added. Early Colab `C_telemetry` fail was a **false negative** (real NVML present). Original Colab evidence not rewritten. M10 still **BLOCKED — HARDWARE EVIDENCE PENDING** until a new Colab run. M11 not started. No commit/push. | Re-run Colab T4 validation after pull. |
| 2026-12-08 | M10 | Hardware validation tooling + CUDA↔NVML identity correction. Evidence §19. `device_identity.py`; `validation/m10_hardware_validation.py`; Colab notebook; `evidence/m10/README.md`; DEC-M10. Agent host: **no nvidia-smi / torch / pynvml** → real GPU scenarios pending. Fake identity tests added. Quality gates re-run in §19. **M11 not started.** No commit/push. | Owner: run Colab T4 workflow; review evidence before HARDWARE_VALIDATED. |
| 2026-12-08 | M09 | Quality gates complete. Evidence §18. `scripts/run_quality_gates.py`; `tests/hardware/` marker stub; DEC-M09. P02: **249 passed**, 1 deselected; coverage **92.68%** (gate 92%). Ruff clean. Isolated 3.11 install/CLI/smoke OK. Root **34 passed**. P01 **2757 passed** / 14 deselected. No CI invented; no mypy. M10 not started. No commit/push. | Independent review. Do not start M10. |
| 2026-12-07 | M08 | Full CLI complete. Evidence §17. `cli.py` commands version/inspect/benchmark/report/compare; exit-code table; DEC-M08. P02: **245 passed**, coverage **92.68%** (gate 92%). Ruff clean. Isolated 3.11 help/version OK. Root/P01 gates in §17. M09 not started. No commit/push. | Independent review. Do not start M09. |
| 2026-12-07 | M07 | Reporting/comparison complete. Evidence §16. `reporting.py`/`comparison.py`/`environment.py` + schema 1.0; default refuse + force-compare; atomic JSON/CSV. P02: **219 passed**, coverage **92.29%** (gate 92%). Ruff clean. Isolated 3.11 import OK. Root/P01 gates recorded in §16. M08 not started. No commit/push. | M08 authorized. |
| 2026-12-07 | M06-CORRECTION | Measurement window closes at terminal boundary (independent of straggler wait); unbounded cleanup wait documented; `supports_concurrent_invokes` contract; executor token-isolation + subprocess hang tests. Evidence §15. P02: **185 passed**, coverage **92.69%** (gate 92%). Ruff clean. Isolated 3.11 import OK. Root 34 passed. P01 2757 passed / 14 deselected. M07 not started. No commit/push. | M07 authorized. |
| 2026-12-07 | M06 | Concurrency complete. Evidence §15. `concurrency.py` ThreadPoolExecutor scheduler; cooperative `CancelToken`; sequential path preserved for `concurrency=1`. P02: **173 passed**, coverage **93.13%** (gate 92%). Ruff clean. Isolated CPU import OK. No force-kill of threads. M07 not started. No commit/push. | Audit found window/shutdown gaps; correction authorized. |
| 2026-12-07 | M05 | Telemetry complete. Evidence §14. `telemetry.py` + `nvml_telemetry.py`; engine measurement-window sampler; DEC-M05. Fake NVML/clock tests only (no real-GPU telemetry evidence). P02: **157 passed**, coverage **93.61%** (gate 92%). Ruff clean. Isolated CPU venv OK without pynvml. Root scripts 34 passed. P01 `src/`/`tests/`/`pyproject.toml` untouched. No commit/push. M06 not started. | Wait for approval. Do not start M06. |
| 2026-12-07 | M04 | Workloads/backends complete. Evidence §13. CPU `synthetic-matmul`; optional lazy PyTorch CUDA (`pytorch_backend` via importlib); DEC-M04. P02: **134 passed**, branch coverage **96.02%** (gate 92%). Ruff clean. No torch base dep. Fake-CUDA unit tests only (no real GPU evidence). P01 `src/`/`tests/`/`pyproject.toml` untouched. No commit/push. M05 not started. | Wait for approval. Do not start M05. |
| 2026-12-07 | M03 | Benchmark engine complete. Evidence §12. Added `engine.py`, `statistics.py`, `clock.py`, `BenchmarkResult`/`BenchmarkWarning`, `docs/adr/DEC-M03.md`. P02: **93 passed**, branch coverage **95.63%** (gate 92%). Ruff clean. Isolated CPU venv OK. Dependency graph: no edges. Root scripts 34 passed. P01 regression **2757 passed**, 14 deselected; P01 `src/`/`tests/`/`pyproject.toml` untouched. No commit/push. M04 not started. | Wait for approval. Do not start M04. |
| 2026-12-07 | M02 | Package foundation complete. Evidence §11. Shared diffs: root `pyproject.toml` (+`inference_bench` known-first-party), `uv.lock` (+member only, no version moves). P02: 46 passed, coverage 95.13%. Isolated CPU venv import OK. Root scripts 34 passed. P01 regression 2757 passed, 14 deselected. No commit/push. | Wait for approval. Do not start M03. |
| 2026-12-07 | M01 | **Accepted** by external re-review of post-audit corrections (M01_REVIEW_PACKAGE §I). | M02 authorized. |
| 2026-12-07 | M01-fix | Post-audit documentation corrections only. Resolved DEC-M01-19, section refs, timeout rule, concurrency offered budget, AC-FR-09 refuse, fingerprint parameters, AC-FR-25, M08 validate discrepancy. Updated REQUIREMENTS, BENCHMARK_METHODOLOGY, TRACKER, HLD, LLD, M01_REVIEW_PACKAGE. No implementation. Details §10. | External re-review accepted. |
| 2026-12-07 | M01 | Requirements and methodology frozen. Added `docs/REQUIREMENTS.md`, `docs/BENCHMARK_METHODOLOGY.md`; updated this tracker and project `README.md` doc index. No implementation code, no installs, no shared root/Project 01 edits. Decisions DEC-M01-01..06 and DEC-M01-10..19 recorded in those docs and §9. | Audit found blocking issues; corrections authorized. |
| 2026-12-07 | M00 | Reconnaissance only. No source, tests, or shared config edited. Git HEAD `33de228` on `feat/gpu-system-inspector-baseline`. Working tree was already dirty (Python 3.11 doc/script migration and Project 01 docs/notebook); those files were not touched. Project 01 `src/`, `tests/`, `pyproject.toml`, `examples/`, `validation/` have no diff. Project 02 is not yet a workspace member (no `pyproject.toml`). Findings in §8. | Owner approved M00; proceed to M01. |
| 2026-12-07 | Specification | Initial execution package prepared; implementation not started | Cursor M00 reconnaissance |

## 8. M00 reconnaissance record (2026-12-07)

No implementation files were created. The only Project 02 edit is this tracker.

### 8.1 Git baseline

| Item | Value |
|---|---|
| Branch | `feat/gpu-system-inspector-baseline` (tracks `origin/feat/gpu-system-inspector-baseline`) |
| HEAD | `33de228c15d26cf787c6f80ab09b351eb960276d` |
| HEAD subject | `perf(gpu-system-inspector): memoize NVML binding metadata` |
| HEAD author / date | nawalkumar, Thu Nov 12 18:57:24 2026 +0530 |
| Also present | local `main` at `3b8d4c8` |
| uv | 0.12.0 |
| Interpreters | CPython 3.12.12 and 3.11.15 (uv-managed); system `python3` is 3.10.12. Workspace floor is 3.11. |

Working tree was dirty before this session. Project 02 must not revert, restage, or edit these paths:

- Modified: root `README.md`, `projects/README.md`, `scripts/_workspace.py`, `scripts/tests/conftest.py`, `scripts/verify_isolated_install.py` (Python 3.11 floor wording and `tomllib`).
- Modified under Project 01: `README.md`, `docs/app_tracker.md`, `docs/data_flow.md`, `docs/demonstration.md`, `docs/good_first_issues.md`, `docs/hardware_validation.md`, `docs/roadmap.md`, `docs/testing_strategy.md`, `notebooks/inferforge_nvidia_gpu_validation.ipynb`.
- Untracked before this session: `docs/python-version-review.md`.
- Untracked specification (this project): `projects/02-inference-bench/*.md`.

`git diff --name-only` on `projects/01-gpu-system-inspector/src`, `tests`, `pyproject.toml`, `examples`, and `validation` is empty. Project 01 source, tests, packaging, and approved evidence files are unchanged relative to HEAD. The dirty Project 01 paths are documentation and the Colab notebook only, and they pre-exist this session.

### 8.2 Existing repository architecture

Virtual uv workspace. Root `pyproject.toml` has no `[project]` table. Members: `packages/*`, `projects/*`. `packages/` contains only `README.md` (intentionally empty). One project member exists: `01-gpu-system-inspector`.

Dependency rule, enforced by `scripts/check_dependencies.py`: `projects → packages → third-party`. Projects must not depend on other projects. Packages are extracted only when a second application needs the same capability. Therefore Project 02 must not import Project 01 and must not shell out to `inferforge-gpu` as a hidden dependency.

Root pytest (`uv run pytest`) runs only `scripts/tests` (`--import-mode=importlib`). Each member runs its own suite from its directory.

Project 01 application conventions (the pattern Project 02 follows):

| Item | Project 01 |
|---|---|
| Directory | `projects/01-gpu-system-inspector/` |
| Distribution | `01-gpu-system-inspector` |
| Import package | `gpu_system_inspector` (`src/` layout, hatchling) |
| CLI | `inferforge-gpu` via argparse (`cli/main.py`), `python -m gpu_system_inspector` |
| Runtime dependency | `nvidia-ml-py>=12.535.108` only. PyTorch is detected, never declared. |
| Tests | `tests/unit`, `tests/integration`, `tests/hardware`; marker `hardware` excluded by default; `host` included |
| Models | frozen `slots=True` `kw_only=True` dataclasses, `StrEnum`, `from __future__ import annotations` |
| Schema | JSON Schema inside the package; `jsonschema>=4` is a test dependency |
| Coverage | branch coverage, `fail_under = 92`, opt-in via `pytest --cov` |
| Public Python API | `gpu_system_inspector.api.inspect` → `InspectionReport` |
| License | Apache-2.0. Classifier `Private :: Do Not Upload`. |

`inferforge_<name>` is the import convention for `packages/`, not for applications.

Quality gates in use: `ruff check` and `ruff format --check` (root config: line length 100, target `py311`, select `E,F,I,B,UP`), `uv lock --check`, `scripts/check_dependencies.py`, member `pytest`, optional `pytest --cov`. No mypy/pyright (Project 01 left OQ-08 open). No GitHub Actions workflows. No pre-commit config. Publication is manual; nothing uploads.

Locked third-party set today: `pytest`, `ruff`, `coverage`, `pytest-cov`, `jsonschema` and its deps, `nvidia-ml-py`, `attrs`, `packaging`, `pluggy`, `iniconfig`, `pygments`, `colorama`, `typing-extensions`. No PyTorch, TensorRT, or second CLI framework.

### 8.3 Proposed Project 02 architecture

Independent application. No Project 01 dependency. CPU core is stdlib-only. Optional capabilities are lazy `importlib` probes, matching Project 01's torch/NVML boundary tests.

Naming, aligned with Project 01 rather than the LLD's package-style name `inferforge_inference_bench`:

| Item | Choice |
|---|---|
| Distribution | `02-inference-bench` |
| Import package | `inference_bench` |
| CLI | `inferforge-bench` |
| Schema name | `inferforge.inference_bench.report` |
| Schema version | `1.0` at first export |

Layers, dependency direction downward only:

`cli → application services → engine / workloads / backends / telemetry / reporting / comparison → domain`

`domain` imports nothing internal. `reporting` and `comparison` do not import backends. `pytorch` and `nvml` modules, when added, are the only modules allowed to load those libraries, and only lazily. `tensorrt.py` is not created until an adapter is actually implemented and tested. Host wall time and device-event time stay separate fields.

Statistics to freeze in M01 (stdlib, one algorithm for schema 1.0): `statistics.quantiles(..., method="inclusive")` for p50/p95/p99, and `statistics.pstdev` (the measured set is the whole run, not a sample drawn from a larger run). Empty samples stay unavailable, never zero.

### 8.4 Required dependencies

| Dependency | Role | Decision |
|---|---|---|
| none at runtime | CPU core, synthetic workload, JSON/CSV, CLI | Required set stays empty |
| `pytest>=8`, `pytest-cov>=5` | test group, same floors as Project 01 | Declare in `[dependency-groups] test`, `default-groups = ["test"]` |
| `jsonschema>=4` | test-only schema validation, already locked | Test group only |
| `nvidia-ml-py` | optional NVML telemetry | Do not declare. Lazy-import `pynvml` when present. Already in the shared venv via Project 01; absent in an isolated Project 02 install unless the user installs it. |
| PyTorch | optional CUDA adapter | Do not declare. Same policy as Project 01. Declaring it would pull a heavy extra into `uv.lock`. |
| TensorRT | optional, deferred | No dependency. No module until implemented. |

No new mandatory third-party package. No second CLI framework (argparse).

### 8.5 Proposed file structure

Created only as each milestone needs them. Empty packages are not added up front. `tensorrt.py` is omitted until implemented.

```text
projects/02-inference-bench/
  pyproject.toml                  # M02; hatchling, src layout, requires-python >=3.11
  README.md                       # exists; installation section waits until the package exists
  TRACKER.md
  HIGH_LEVEL_DESIGN.md
  LOW_LEVEL_DESIGN.md
  CURSOR_AUTONOMOUS_EXECUTION.md
  CONTRIBUTING.md                 # M11
  src/inference_bench/
    __init__.py                   # __version__, names, __all__
    __main__.py
    py.typed
    errors.py
    domain.py                     # enums, dataclasses, protocols
    engine.py                     # clock, warmup, sequential measurement, aggregation
    concurrency.py                # M06
    workloads.py                  # synthetic workload + registry
    backends.py                   # CPU backend; PyTorch branch behind importlib
    telemetry.py                  # protocol, null provider, sampler; NVML behind importlib
    environment.py
    reporting.py                  # schema, JSON, CSV, atomic write
    comparison.py
    cli.py                        # argparse, exit codes
  tests/
    unit/
    integration/
    hardware/                     # marker hardware, deselected by default
  schemas/
    inferforge.inference_bench.report-1.0.json
  examples/
  notebooks/colab_t4_validation.ipynb   # M10
  docs/                           # M01 methodology
```

`pyproject.toml` sketch (not created in M00):

```toml
[build-system]
requires = ["hatchling>=1.27"]
build-backend = "hatchling.build"

[project]
name = "02-inference-bench"
version = "0.1.0"
requires-python = ">=3.11"
license = "Apache-2.0"
dependencies = []
classifiers = ["Programming Language :: Python :: 3 :: Only", "Private :: Do Not Upload"]

[project.scripts]
inferforge-bench = "inference_bench.cli:main"

[tool.hatch.build.targets.wheel]
packages = ["src/inference_bench"]

[dependency-groups]
test = ["pytest>=8", "pytest-cov>=5", "jsonschema>=4"]

[tool.uv]
default-groups = ["test"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "--import-mode=importlib -m 'not hardware'"
markers = ["hardware: requires a real NVIDIA GPU and the requested optional backend"]

[tool.coverage.run]
source = ["inference_bench"]
branch = true

[tool.coverage.report]
fail_under = 92
```

### 8.6 Shared configuration changes and impact

Not applied. Owner approval is required before either edit, because both files are shared with Project 01.

| Change | Needed? | Impact on Project 01 |
|---|---|---|
| Root `[tool.uv.workspace] members` | No. `projects/*` already includes a future `projects/02-inference-bench/pyproject.toml`. | None. |
| Root `pyproject.toml` `known-first-party` | Yes, one added name: `inference_bench`. Same precedent as `gpu_system_inspector` (Project 01 KI-09). | Isort classification only. Project 01 does not import `inference_bench`, so its lint results do not change. No Project 01 reformat. |
| `uv.lock` | Yes, when the member is added. `uv lock` must be reviewed with `git diff`. | Acceptable only if existing package versions and the `01-gpu-system-inspector` block stay identical and the diff is an added member plus references to already-locked test deps. Abort if any existing version moves. |
| Root pytest `testpaths` | No. Stays `scripts/tests`. | None. |
| Root README, `projects/README.md`, `docs/`, `scripts/` | No for M00–M02. Those files are already dirty from the 3.11 migration. | Editing them would mix Project 02 into unrelated uncommitted work. |
| New package under `packages/` | No. Extraction policy forbids a speculative package. | None. |
| GitHub Actions | No. The repo has none. Do not invent CI. | None. |

`uv sync` at the root installs every member into one venv. An empty runtime dependency list keeps that venv's third-party set unchanged apart from the editable Project 02 install. That is why torch and `nvidia-ml-py` stay undeclared.

### 8.7 Risks and unresolved decisions

Resolved from repository conventions (not left open):

- Import name `inference_bench`, distribution `02-inference-bench`, CLI `inferforge-bench`. The LLD name `inferforge_inference_bench` is the package convention and is not used.
- No dependency on Project 01. A project-to-project import is rejected by `check_dependencies.py`.
- No declared torch, TensorRT, or NVML requirement. Capability probes only.
- Percentile and stdev algorithms proposed in §8.3, to be written into the M01 methodology and tested against fixed vectors.
- TensorRT adapter deferred until an environment can actually run it. Colab T4 validation does not promise TensorRT.

Owner review before M01 (this session stops here):

1. Confirm the pre-existing dirty tree stays untouched and Project 02 work continues beside it.
2. Approve the two shared edits when the package is created (M02, not M01): `known-first-party` and a lockfile diff that does not move existing versions.
3. M01 itself can stay inside `projects/02-inference-bench/` (methodology docs and this tracker) with no shared-file edit.

Other risks carried forward:

| Risk | Mitigation |
|---|---|
| Colab T4 variability | Repeated runs, full environment metadata, owner review before any hardware-validated claim |
| Silent CUDA→CPU fallback | Fail before measurement if the requested backend/device is unavailable |
| Lockfile drift | Diff `uv.lock` and stop if Project 01's resolved versions change |
| Accidental Project 01 edit | `git diff --name-only` after every milestone; stop if a Project 01 path appears |
| Telemetry zero-filling | Null plus reason; telemetry failure does not drop completed samples |
| Comparing unlike runs | Compatibility fingerprint; mismatches explained; a force flag may not hide them |

## 9. M01 requirements and methodology record (2026-12-07)

Documentation only. No `src/`, tests, `pyproject.toml`, installs, or shared-root edits.

### 9.1 Documents delivered

| Path | Role |
|---|---|
| [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md) | FR-01–FR-30, NFR-01–NFR-15, EX-*, OPT-*, AC-*, traceability, workload contract |
| [docs/BENCHMARK_METHODOLOGY.md](docs/BENCHMARK_METHODOLOGY.md) | Latency, throughput, concurrency, utilization, warmup, sync, percentiles, pstdev, comparison, limitations |
| [README.md](README.md) | Linked the two new docs |
| This tracker | Milestone DONE, checklist, §5 summary, session log, this section |

### 9.2 Decisions made (routine; no owner blocker)

| ID | Decision |
|---|---|
| DEC-M01-01 | `docs/REQUIREMENTS.md` is authoritative over tracker §5 summaries. |
| DEC-M01-02 | `docs/BENCHMARK_METHODOLOGY.md` is authoritative for metric algorithms. |
| DEC-M01-03 | TensorRT remains deferred (OPT-03); not a first-release defect. |
| DEC-M01-04 | No Project 01 dependency; local capability discovery only. |
| DEC-M01-05 | Schema family `inferforge.inference_bench.report` starts at `1.0`. |
| DEC-M01-06 | Changing benchmark **calculation semantics** requires a new `schema_version`. Schema compatibility is that versioned contract. Editorial non-semantic doc fixes do not by themselves bump the schema. (Expanded in post-audit correction; see REQUIREMENTS §7.) |
| DEC-M01-10 | Percentiles via `statistics.quantiles(..., n=100, method="inclusive")`; p50/p95/p99 at indices 49/94/98. |
| DEC-M01-11 | Stddev via `statistics.pstdev` (population). |
| DEC-M01-12 | `percentile_method = stdlib_statistics_quantiles_inclusive_v1`. |
| DEC-M01-13 | Zero samples → unavailable metrics; never synthetic zeros. |
| DEC-M01-14 | Single sample → flat percentiles; pstdev 0.0; warning required. |
| DEC-M01-15 | No default outlier removal in schema 1.0. |
| DEC-M01-16 | Throughput = completed work / measurement window; not `1/mean_latency`. |
| DEC-M01-17 | Comparison fingerprint includes telemetry enablement/interval. |
| DEC-M01-18 | GPU utilization only from provider readings. |
| DEC-M01-19 | Small-sample reliability warnings in methodology §4.5 are **mandatory**. Distinct from DEC-M01-06. (**Reconciled** post-audit; methodology no longer uses this ID for algorithm bumps.) |
| DEC-M01-20 | `measurement_iterations` is the offered request budget for every concurrency level. |
| DEC-M01-21 | `timeout_seconds` omitted ⇒ no timeout; if present must be `> 0`. |
| DEC-M01-22 | Default compare refuses incompatible fingerprints; force-compare is the only exception. |
| DEC-M01-23 | Semantic `workload_parameters` are in the fingerprint; operational metadata is not. |
| DEC-M01-24 | No separate CLI `validate` subcommand; validation is embedded in benchmark/report/compare. |

### 9.3 Architectural note (non-blocking)

M00's flatter module layout versus the LLD multi-package tree remains an M02 packaging choice. Methodology rules do not depend on that layout. No conflict requiring architecture change was found in M01.

### 9.4 Remaining work after M01

- **M02:** package skeleton, typed interfaces, errors; owner-approved shared `known-first-party` + reviewed `uv.lock` when creating `pyproject.toml`.
- **M03+:** implement and test against AC-FR-03/04 and methodology §§4–6 fixed vectors.
- **Deferred:** TensorRT; exact CLI exit-code table (M08); device-event timing depth per backend (M04).

### 9.5 Integrity check (end of M01)

Commands: `git status --short`; `git diff --name-only`.

Expected Project 02 paths touched this milestone: `docs/REQUIREMENTS.md`, `docs/BENCHMARK_METHODOLOGY.md`, `TRACKER.md`, `README.md`.

Must remain untouched by this milestone: Project 01; root `pyproject.toml`; `uv.lock`; Ruff config; shared scripts.

## 10. M01 post-audit documentation corrections (2026-12-07)

Documentation only. No `src/`, installs, or shared-root edits. Full correction log: [docs/M01_REVIEW_PACKAGE.md](docs/M01_REVIEW_PACKAGE.md) §I.

### 10.1 Blocking issues — resolved

| Issue | Final rule |
|---|---|
| DEC-M01-19 conflict | DEC-M01-19 = mandatory small-n warnings (§4.5). DEC-M01-06 alone owns calculation-semantics → schema bump. |
| Broken FR methodology pointers | FR-04/05/06/07/09/13–18/22 retargeted; all REQUIREMENTS methodology refs verified. |
| `timeout_seconds` | Omitted = no timeout; if supplied must be `> 0`; `0` invalid. |

### 10.2 Important clarifications — resolved

| Topic | Final rule |
|---|---|
| Offered budget | `measurement_iterations` = measurement-phase offered request count at every concurrency. |
| Request vocabulary | offered/started counters; terminal completed/failed/timed_out/cancelled; rejected = not offered. |
| AC-FR-09 | Default refuse; force-only exception. |
| Fingerprint parameters | Semantic `workload_parameters` in; operational `metadata` out. |
| AC-FR-25 | Distinct CPU-optional-metadata-absence success criterion. |
| M08 validate | Removed; DEC-M01-24. |

### 10.3 M01 status after corrections

**Accepted** by external re-review (2026-12-07). M02 authorized and completed; see §11.

## 11. M02 package architecture record (2026-12-07)

### 11.1 Baseline (before edits)

- HEAD: `33de228c15d26cf787c6f80ab09b351eb960276d`
- Pre-existing dirty paths preserved (root/P01 docs/scripts 3.11 migration + untracked `docs/python-version-review.md`).
- Snapshot: `/tmp/inferforge-m02-baseline/`.

### 11.2 Delivered tree

```text
projects/02-inference-bench/
  pyproject.toml
  docs/adr/DEC-M02.md
  src/inference_bench/
    __init__.py  __main__.py  py.typed
    domain.py  protocols.py  errors.py  cli.py
  tests/unit/…  tests/integration/test_import_cpu.py
```

### 11.3 DEC-M02

See [docs/adr/DEC-M02.md](docs/adr/DEC-M02.md) (DEC-M02-01 … DEC-M02-10).

### 11.4 Shared configuration (authorized only)

| File | Change | Constraint check |
|---|---|---|
| Root `pyproject.toml` | Added `inference_bench` to `known-first-party` | Only that line |
| `uv.lock` | Added member `02-inference-bench` + its test group refs | No existing package version moves; P01 block unchanged |

### 11.5 Test evidence

| Gate | Result |
|---|---|
| `cd projects/02-inference-bench && uv run pytest -q --cov` | **46 passed**; coverage **95.13%** (gate 92%) |
| `uv run ruff check projects/02-inference-bench` | clean |
| `uv run ruff format --check projects/02-inference-bench` | clean |
| `uv lock --check` | clean |
| `uv run python scripts/check_dependencies.py --graph` | 2 members, no edges; passed |
| Root `uv run pytest` | **34 passed** |
| P01 `uv run pytest -q -m 'not hardware'` | **2757 passed**, 14 deselected |
| Isolated CPU venv (`/tmp/inferforge-isolated-02`, CPython 3.11.15) | editable install; import OK; torch/pynvml/tensorrt/gpu_system_inspector **absent**; `inferforge-bench version` OK; **46 passed** |

### 11.6 Project 01 integrity

- `git diff --name-only` on P01 `src/`, `tests/`, `pyproject.toml`: empty.
- Pre-existing dirty P01 docs/notebook unchanged by intent (still dirty vs HEAD; not edited in M02).
- No `gpu_system_inspector` / `inferforge-gpu` references in Project 02 source (boundary tests).

### 11.7 Carry-forward (do not implement in M02)

**M03:** mandatory small-sample warnings; 30 samples ≠ reliable p99 guarantee; explicit handling of invalid/non-finite measurement samples.  
**M06:** timeout/cancel/late-completion/cleanup; no false interruption claims; no double-counting terminals; bounded resources after timeout.  
**M07:** normalize semantic fingerprint parameters; hardware identity compatibility; missing required compatibility metadata; default refuse incompatible reports.  
**M09:** repeat isolated CPU install and dependency-boundary checks.

### 11.8 Remaining limitations / not in M02

- No benchmark engine, workloads, telemetry sampling, concurrency scheduler, or full CLI.
- No TensorRT module/stub.
- CLI exit codes deferred to M08.
- Aggregation algorithms deferred to M03.
- Full report JSON schema file deferred to M07.

### 11.9 Owner decisions

None blocking. M03 completed afterward; see §12.

## 12. M03 evidence (2026-12-07)

### 12.1 Deliverables

| Path | Role |
|---|---|
| `src/inference_bench/engine.py` | Sequential host-wall `BenchmarkEngine` / `run_benchmark` |
| `src/inference_bench/statistics.py` | Pure latency/throughput aggregation (methodology §§4–6) |
| `src/inference_bench/clock.py` | `PerfCounterClock` (`time.perf_counter_ns`) |
| `src/inference_bench/domain.py` | Added `BenchmarkWarning`, `BenchmarkResult` |
| `docs/adr/DEC-M03.md` | M03 decisions (sequential, host_wall, timeout classification) |
| `tests/unit/test_statistics.py` | Percentile/pstdev/warning/throughput vectors |
| `tests/unit/test_engine.py` | Lifecycle, accounting, timeout, concurrency reject |
| `tests/unit/test_clock.py` | Default clock smoke |
| `tests/unit/fakes.py` | Deterministic `FakeClock` / `FakeWorkload` |
| `README.md` | M03 API + CPU-only usage example |

### 12.2 Behaviour frozen in M03

- Lifecycle: prepare → warmup (discard) → pre-window sync → measurement window → cleanup (`finally`) → aggregate.
- Statistics: `statistics.quantiles(..., n=100, method="inclusive")` indices 49/94/98; `statistics.pstdev`; §4.5 warning codes.
- Throughput: completed requests/items ÷ measurement-window seconds; never `1/mean_latency`.
- `concurrency != 1` and non-`host_wall` timing → `ConfigurationError` before run.
- `timeout_seconds`: post-completion deadline from `submitted_at_ns`; no cancellation claim (DEC-M03-04).
- Invalid/non-finite/negative durations → `failed` outcomes; never coerced to zero.
- Telemetry enabled → warning `telemetry_skipped_m03`; no sampler.

### 12.3 Test evidence

| Gate | Result |
|---|---|
| `cd projects/02-inference-bench && uv run pytest -q --cov=inference_bench --cov-branch` | **93 passed**; coverage **95.63%** (gate 92%) |
| `uv run ruff check projects/02-inference-bench/src projects/02-inference-bench/tests` | clean |
| `uv run ruff format --check ...` | clean |
| `uv run python scripts/check_dependencies.py --graph` | 2 members, no edges; passed |
| Root `uv run pytest` | **34 passed** |
| P01 `uv run pytest -q -m 'not hardware'` | **2757 passed**, 14 deselected |
| Isolated CPU venv (`/tmp/inferforge-isolated-m03`, CPython 3.11.15) | editable install; engine/statistics import OK; forbidden modules absent; `inferforge-bench version` OK |

### 12.4 Project 01 integrity

- `git diff --name-only` on P01 `src/`, `tests/`, `pyproject.toml`: empty.
- Pre-existing dirty P01 docs/notebook unchanged by this session.
- No `gpu_system_inspector` / `inferforge-gpu` imports in Project 02 source.

### 12.5 Carry-forward / deferred

**M04:** completed afterward; see §13.  
**M05:** telemetry sampling.  
**M06:** concurrency scheduler; true in-flight timeout/cancellation protocol if needed.  
**M07:** full report schema, fingerprint normalization, export.  
**Nested Mapping deep-freeze:** deferred (engine does not mutate caller mappings; broader immutability optional).  
**DeviceKind:** still unused publicly; no duplicate device representation introduced.

### 12.6 Remaining limitations / not in M03

- No GPU backends, TensorRT, NVML, or Project 01 runtime dependency.
- No concurrent execution; concurrency>1 rejected.
- No device-event timing path.
- Timeout does not interrupt `invoke()`.
- No report persistence/CLI benchmark command (M07–M08).

### 12.7 Owner decisions

None blocking. M04 completed afterward; see §13.

## 13. M04 evidence (2026-12-07)

### 13.1 Deliverables

| Path | Role |
|---|---|
| `src/inference_bench/workloads.py` | `synthetic-matmul` identity + stdlib CPU workload |
| `src/inference_bench/backends.py` | `CpuBackendAdapter`, `resolve_backend`, `create_workload_for_config` |
| `src/inference_bench/pytorch_backend.py` | Optional CUDA adapter + CUDA matmul workload (lazy `importlib`) |
| `docs/adr/DEC-M04.md` | Adapter/dependency/device decisions |
| `tests/unit/test_workloads.py` | Spec identity, determinism, CPU lifecycle |
| `tests/unit/test_backends.py` | CPU capabilities, engine integration, no fallback |
| `tests/unit/test_pytorch_backend.py` | Fake-torch capability/device/error/engine paths |
| `tests/unit/fake_torch.py` | Injectable torch surface |
| `README.md` | Backend/workload lists, CPU + CUDA examples, limitations |

### 13.2 Behaviour frozen in M04

- Workload: `synthetic-matmul` v1.0.0; deterministic for fixed seed; no network/downloads.
- CPU backend always available; CPU-class devices only.
- PyTorch CUDA resolved only when requested; torch never a base dependency; never imported by `__init__` / domain / engine / workloads.
- No CUDA→CPU fallback; missing torch/CUDA/invalid index → domain errors.
- Host-wall timing with `torch.cuda.synchronize` on CUDA path; device-event timing deferred.
- No TensorRT module; no telemetry (M05).

### 13.3 Test evidence

| Gate | Result |
|---|---|
| `cd projects/02-inference-bench && uv run pytest -q --cov=inference_bench --cov-branch` | **134 passed**; coverage **96.02%** (gate 92%) |
| `uv run ruff check` / `ruff format --check` on P02 src+tests | clean |
| `uv run python scripts/check_dependencies.py --graph` | 2 members, no edges |
| Root `uv run pytest` | **34 passed** |
| P01 `uv run pytest -q -m 'not hardware'` | **2757 passed**, 14 deselected |
| Isolated CPU venv (`/tmp/inferforge-isolated-m04`, CPython 3.11.15) | editable install; CPU backend OK; `pytorch_backend` importable without torch; forbidden modules absent |
| CUDA unit tests | **fake torch only**; no real NVIDIA GPU evidence claimed |
| Hardware marker suite | not required for M04 acceptance; none claimed as passed |

### 13.4 Project 01 integrity

- `git diff --name-only` on P01 `src/`, `tests/`, `pyproject.toml`: empty (verified in session).
- Pre-existing dirty P01 docs/notebook preserved.
- No Project 01 imports in Project 02 source.

### 13.5 Carry-forward

**M05:** completed afterward; see §14.  
**M06:** concurrency.  
**M07:** reports.  
**OPT-04:** device-event timing still deferred.  
**TensorRT:** still deferred (no module).

### 13.6 Owner decisions

None blocking. M05 completed afterward; see §14.

## 14. M05 evidence (2026-12-07)

### 14.1 Deliverables

| Path | Role |
|---|---|
| `src/inference_bench/telemetry.py` | Unavailable provider, collector, resolve helper, default interval 100ms |
| `src/inference_bench/nvml_telemetry.py` | Optional NVML provider (lazy `importlib`) |
| `src/inference_bench/engine.py` | Measurement-window telemetry integration |
| `src/inference_bench/domain.py` | `TelemetrySample` identity fields; `BenchmarkResult` telemetry fields |
| `docs/adr/DEC-M05.md` | Sampling/NVML/availability decisions |
| `tests/unit/test_telemetry.py` | Collector + CPU unavailable integration |
| `tests/unit/test_nvml_telemetry.py` | Fake-pynvml provider/device/metric tests |
| `tests/unit/fake_pynvml.py` | Injectable NVML surface |
| `README.md` | Telemetry docs, install, zero-vs-missing |

### 14.2 Behaviour frozen in M05

- Measurement-window-only sampling; warmup excluded.
- Synchronous interval-gated collector (no threads).
- CPU → unsupported/unavailable GPU telemetry; benchmark continues.
- NVML index matches `cuda:N`; no silent GPU 0 switch.
- Missing metrics are `None`; never sentinel zeros.
- Telemetry failures → warnings; latency samples preserved.
- Default interval 100ms when enabled and omitted; disclosed on result.

### 14.3 Test evidence

| Gate | Result |
|---|---|
| P02 pytest + branch coverage | **157 passed**; coverage **93.61%** (gate 92%) |
| Ruff check / format | clean |
| `scripts/check_dependencies.py --graph` | 2 members, no edges |
| Root `uv run pytest` | **34 passed** |
| Isolated CPU venv (`/tmp/inferforge-isolated-m05`, 3.11.15) | import OK; `resolve_telemetry_provider("cpu")` unavailable; `nvml_telemetry` importable without loading pynvml |
| P01 `uv run pytest -q -m 'not hardware'` | **2757 passed**, 14 deselected |
| CUDA/NVML unit tests | **fake bindings only**; no real NVIDIA telemetry claimed |

### 14.4 Project 01 integrity

- `git diff --name-only` on P01 `src/`, `tests/`, `pyproject.toml`: empty.
- Pre-existing dirty P01 docs/notebook preserved.

### 14.5 Carry-forward

**M06:** completed afterward; see §15.  
**M07:** reports including telemetry serialization.  
**Hardware:** real NVML/Colab evidence deferred to M10 owner review.  
**M05 follow-ups (not redesigned in M06):** `CUDA_VISIBLE_DEVICES`↔NVML index mapping; sync telemetry interval misses during long invokes.

### 14.6 Owner decisions

None blocking. M06 completed afterward; see §15.

## 15. M06 evidence (2026-12-07; corrected same day)

### 15.1 Deliverables

| Path | Role |
|---|---|
| `src/inference_bench/concurrency.py` | Scheduler; CancelToken; window-close at terminal boundary; straggler grace warning; unbounded cleanup wait |
| `src/inference_bench/engine.py` | Uses concurrent `window_close_ns`; concurrency opt-in contract check |
| `src/inference_bench/domain.py` | Optional `straggler_grace_seconds` |
| `src/inference_bench/workloads.py` / `pytorch_backend.py` | `supports_concurrent_invokes=True` on synthetic matmul |
| `docs/adr/DEC-M06.md` | Corrected DEC-M06-08/11/12 |
| `tests/unit/test_concurrency.py` | Window/throughput, grace, token isolation, hang subprocess, contract |
| `README.md` | Concurrency usage and honest shutdown limits |

### 15.2 Behaviour frozen in M06 (post-correction)

- Offered budget = `measurement_iterations` (not × concurrency).
- `concurrency=1` sequential; `concurrency>1` bounded threads + `supports_concurrent_invokes` required.
- Timeout from `submitted_at_ns`; pending→`timed_out`; running→`timed_out` + cooperative cancel request.
- No force-kill; late results ignored for accounting.
- Measurement window closes at terminal-accounting boundary; straggler wait is post-window and does not enlarge throughput.
- Cleanup waits for outstanding workers; after `straggler_grace_seconds` emit `concurrency_unbounded_straggler_wait` but **continue waiting** (unbounded if blocked forever).
- Warning `concurrency_not_gpu_parallelism` when concurrency > 1.
- Telemetry remains M05 sync collector (ticks only during active measurement loop).

### 15.3 Test evidence (post-correction)

| Gate | Result |
|---|---|
| P02 pytest + branch coverage | **185 passed**; coverage **92.69%** (gate 92%) |
| Ruff check / format | clean |
| `scripts/check_dependencies.py --graph` | 2 members, no edges |
| Root `uv run pytest` | **34 passed** |
| Isolated CPU venv (`/tmp/inferforge-isolated-m06c`, 3.11.15) | import + CancelToken OK without torch/pynvml |
| P01 `uv run pytest -q -m 'not hardware'` | **2757 passed**, 14 deselected |
| Real GPU concurrency tests | **not claimed** |

### 15.4 Project 01 integrity

- P01 `src/` / `tests/` / `pyproject.toml` untouched.
- Pre-existing dirty files preserved.

### 15.5 Known limitations

- Permanently blocked workers can hang `BenchmarkEngine.run()` forever; not claimed as bounded shutdown.
- Non-cooperative callables cannot be interrupted; may finish after `timed_out`.
- Concurrent-safe opt-in is declarative; CUDA kernel overlap still unproven.
- M05 NVML ordinal mapping / telemetry interval misses unchanged.

### 15.6 Owner decisions

None blocking. M07 completed afterward; see §16.

## 16. M07 evidence (2026-12-07)

### 16.1 Deliverables

| Path | Role |
|---|---|
| `src/inference_bench/environment.py` | Host/runtime metadata capture (FR-24/25) |
| `src/inference_bench/reporting.py` | Build/validate/serialize JSON+CSV; atomic write |
| `src/inference_bench/comparison.py` | Fingerprint diff; default refuse; force-compare |
| `src/inference_bench/domain.py` | `BenchmarkReport`, `normalize_json_value`, fingerprint normalization |
| `src/inference_bench/schemas/inferforge.inference_bench.report-1.0.json` | Packaged JSON Schema |
| `docs/adr/DEC-M07.md` | Reporting/comparison decisions |
| `tests/unit/test_reporting.py` / `test_comparison.py` / `test_environment.py` | M07 coverage |

### 16.2 Public library APIs

- `build_report`, `dumps_report`, `loads_report`, `write_report_json`, `write_report_csv`
- `compare_reports(..., force=False)`, `IncompatibleReportsError.differences`
- `collect_environment_metadata`

### 16.3 Behaviour frozen in M07

- Schema remains `inferforge.inference_bench.report` / `1.0` (no calculation-semantics change).
- Deterministic JSON (`sort_keys`, `allow_nan=False`); null for missing metrics.
- Default compare refuses fingerprint mismatch with field diffs; force opt-in still lists all diffs.
- Operational `metadata` excluded from fingerprint.
- No CLI report/compare commands (M08).

### 16.4 Test evidence

| Gate | Result |
|---|---|
| P02 pytest + branch coverage | **219 passed**; coverage **92.29%** (gate 92%) |
| Ruff check / format | clean |
| `scripts/check_dependencies.py --graph` | 2 members, no edges |
| Root `uv run pytest` | **34 passed** |
| Isolated CPU venv (`/tmp/inferforge-isolated-m07`, 3.11.15) | reporting/comparison/schema import OK without torch/pynvml |
| P01 `uv run pytest -q -m 'not hardware'` | **2757 passed**, 14 deselected |

### 16.5 Known limitations

- CLI export/compare UX deferred to M08.
- Environment GPU/framework fields are null unless injected; no eager CUDA/NVML probe in M07.
- Force-compare metric deltas are informational only; not statistical significance claims.

### 16.6 Owner decisions

None blocking. M08 completed afterward; see §17.

## 17. M08 evidence (2026-12-07)

### 17.1 Deliverables

| Path | Role |
|---|---|
| `src/inference_bench/cli.py` | Full argparse CLI + exit codes |
| `docs/adr/DEC-M08.md` | Commands and exit-code policy |
| `tests/unit/test_cli.py` | Help, inspect, benchmark, report, compare, error mapping |
| `README.md` | End-to-end CLI workflow |

### 17.2 Commands

- `inferforge-bench version` / `--version`
- `inferforge-bench inspect [--json]`
- `inferforge-bench benchmark --backend … --device … [options] [-o JSON] [--csv …]`
- `inferforge-bench report PATH [--json] [--csv …]`
- `inferforge-bench compare BASELINE CANDIDATE [--force] [--json]`

No separate `validate` subcommand.

### 17.3 Exit codes

0 success · 1 benchmark partial/failed · 2 usage/config · 3 capability · 4 report I/O/validation · 5 incompatible compare · 6 internal · 130 interrupted

### 17.4 Test evidence

| Gate | Result |
|---|---|
| P02 pytest + branch coverage | **245 passed**; coverage **92.68%** (gate 92%) |
| Ruff check / format | clean |
| `scripts/check_dependencies.py --graph` | 2 members, no edges |
| Root `uv run pytest` | **34 passed** |
| Isolated CPU venv (`/tmp/inferforge-isolated-m08`, 3.11.15) | `inferforge-bench version` / `--help` OK; cli import without torch/pynvml |
| P01 `uv run pytest -q -m 'not hardware'` | **2757 passed**, 14 deselected |

### 17.5 Known limitations

- Real CUDA hardware success not claimed.
- Permanently blocked M06 workers can still hang `benchmark` until threads finish.
- No separate machine-readable progress protocol beyond `--json` inspect/compare/report.

### 17.6 Owner decisions

None blocking. M08 ready for review (not marked owner-accepted). M09 authorized and completed in §18.

## 18. M09 evidence — Quality gates and automated validation

### 18.1 Architecture

| Component | Role |
|---|---|
| `scripts/run_quality_gates.py` | Unified local orchestrator (fail-fast; non-zero on any required gate failure) |
| `docs/adr/DEC-M09.md` | Decisions: reuse existing tools; no CI invention; no mypy; 92% branch gate preserved |
| `tests/hardware/test_cuda_hardware_gate.py` | `hardware`-marked stub; explicit skip reasons; deselected by default |
| `tests/unit/test_quality_gates_m09.py` | Marker/deselection, gate-script help, packaged schema presence |

**Not added:** GitHub Actions / other CI, mypy/pyright, pre-commit, new linters, dependency upgrades, PyPI publish.

### 18.2 Exact local commands

Prerequisites: repository root checkout; Python ≥ 3.11; [uv](https://docs.astral.sh/uv/) installed; `uv sync` once for the workspace.

```bash
# Unified Project 02 gates (default: lock, deps, ruff, pytest+cov, wheel, isolated CPU)
uv run python projects/02-inference-bench/scripts/run_quality_gates.py

# Same + root scripts/tests + Project 01 non-hardware regression
uv run python projects/02-inference-bench/scripts/run_quality_gates.py --with-regressions --python 3.11

# Individual gates (equivalent pieces)
uv lock --check
uv run python scripts/check_dependencies.py --graph
uv run ruff check projects/02-inference-bench/src projects/02-inference-bench/tests projects/02-inference-bench/scripts
uv run ruff format --check projects/02-inference-bench/src projects/02-inference-bench/tests projects/02-inference-bench/scripts
cd projects/02-inference-bench && uv run pytest -q --cov=inference_bench --cov-branch

# Hardware marker (explicit; not part of default suite)
cd projects/02-inference-bench && uv run pytest -q -m hardware tests/hardware -rA
```

Coverage threshold: **92% branch** (`[tool.coverage.report] fail_under = 92`). Hardware tests: marker `hardware`, `addopts = "-m 'not hardware'"`.

### 18.3 Results (executed 2026-12-08)

| Gate | Result |
|---|---|
| `uv lock --check` | clean |
| `scripts/check_dependencies.py --graph` | 2 members, no edges |
| Ruff check / format (P02 src+tests+scripts) | clean (46 files) |
| P02 pytest + branch coverage | **249 passed**, **1 deselected**; coverage **92.68%** (gate 92%) |
| Wheel packaging | `02_inference_bench-0.1.0-py3-none-any.whl`; schema + `inferforge-bench` entry point present (25 files) |
| Isolated CPU (CPython **3.11.15**, `/tmp/inferforge-isolated-m09-i598l6lw`) | import core/CLI/reporting/comparison OK; no torch/pynvml; `--help` / `version` / `inspect --json` / CPU smoke benchmark + `report` OK; invalid backend non-zero |
| Root `uv run pytest -q` | **34 passed** |
| P01 `uv run pytest -q -m 'not hardware'` | **2757 passed**, **14 deselected** |
| `pytest -m hardware tests/hardware -rA` | **1 skipped** — `nvidia-smi not found…` (explicit reason) |
| Unified script `--with-regressions --python 3.11` | **9/9 gates passed** |

### 18.4 Dependency / license review

- Runtime dependencies remain **empty**; optional torch / pynvml stay undeclared and lazy.
- Test group unchanged: pytest, pytest-cov, jsonschema.
- License: Apache-2.0; classifier `Private :: Do Not Upload`.
- Lockfile not rewritten; `uv lock --check` only.
- Project 01 `src/` / `tests/` / `pyproject.toml` untouched by M09.

### 18.5 Known limitations

- No CI provider in repository; quality gates are local-command based (DEC-M09-04).
- No type checker configured (DEC-M09-03 / Project 01 OQ-08).
- Isolated gate verifies install/import/CLI smoke, not a full pytest re-run inside the temp venv.
- Hardware stub does not claim Colab T4 or CUDA correctness; M10 remains pending owner authorization.
- CPU-only suite does not establish real CUDA correctness.

### 18.6 Acceptance status

M09 implementation and recorded evidence complete; ready for owner review (not marked owner-accepted). M10 authorized separately; see §19.

## 19. M10 evidence — Colab Tesla T4 (owner-accepted 2026-12-09)

### 19.1 Scope completed in-repo

| Item | Path / note |
|---|---|
| CUDA↔NVML identity module | `src/inference_bench/device_identity.py` (UUID first; CVD mapping; fail closed) |
| NVML provider update | `src/inference_bench/nvml_telemetry.py` uses identity resolution |
| Validation entry point | `validation/m10_hardware_validation.py` |
| Colab notebook | `notebooks/colab_t4_validation.ipynb` |
| Evidence layout + instructions | `evidence/m10/README.md` (+ gitignore for generated artifacts) |
| ADR | `docs/adr/DEC-M10.md` |
| Fake identity / dry-run tests | `tests/unit/test_device_identity.py`, `tests/unit/test_m10_validation_script.py` |
| Hardware tests | `tests/hardware/test_cuda_hardware_gate.py` (skip without GPU; real run when CUDA present) |

### 19.2 Critical findings (code + local probes)

**CUDA↔NVML mapping (pre-fix):** `NvmlTelemetryProvider.sample` used logical `cuda:N` as NVML index `N` (unsafe under `CUDA_VISIBLE_DEVICES` remapping / multi-GPU).

**Post-fix (DEC-M10-03):** prefer torch UUID ↔ NVML UUID; else CVD token map; else single-GPU safe path; else refuse with explicit reason (no silent wrong-GPU telemetry).

**Telemetry sampling:** unchanged synchronous interval-gated collector (DEC-M05-03). Long invokes can delay ticks; configured 100 ms ≠ observed cadence. Validation script records configured interval, sample count, timestamps, and observed deltas when hardware evidence exists.

**M10-CORRECTION (harness):** First Colab T4 run had real NVML under `telemetry.samples`, but `C_telemetry` failed because the script read non-existent top-level `telemetry_samples` / `telemetry_interval_ms` / `telemetry_provider`. Fixed to use nested `telemetry.*` (DEC-M10-10). That Colab failure is a documented false negative; artifacts were not fabricated or overwritten.

**Accepted Colab re-run:** `evidence/m10-rerun-02/` (2026-12-09). Validation summary file verdict remains `PASSED_PENDING_OWNER_REVIEW`; owner acceptance is recorded in this tracker (2026-12-09), not by rewriting that file.

### 19.3 Commands executed here

```bash
# Identity + NVML unit tests
cd projects/02-inference-bench && uv run pytest -q tests/unit/test_device_identity.py tests/unit/test_nvml_telemetry.py

# Dry-run validation (no GPU)
uv run python projects/02-inference-bench/validation/m10_hardware_validation.py \
  --output-dir /tmp/inferforge-m10-dry --allow-missing-gpu

# Full Project 02 quality gates + regressions (recorded below)
uv run python projects/02-inference-bench/scripts/run_quality_gates.py --with-regressions --python 3.11

# Hardware marker (expect skip on this host)
cd projects/02-inference-bench && uv run pytest -q -m hardware tests/hardware -rA
```

### 19.4 Accepted Colab evidence (`evidence/m10-rerun-02/`)

| Fact | Value |
|---|---|
| Hardware | Google Colab **Tesla T4** |
| Validation summary verdict (file, unchanged) | `PASSED_PENDING_OWNER_REVIEW` |
| Owner acceptance | **2026-12-09** (this tracker) |
| Scenarios | A–F all **pass** |
| CUDA benchmark | `completed=20`, backend `pytorch_cuda` |
| Telemetry | provider `nvml`, **2** samples, device name Tesla T4, UUID correlated |
| Configured telemetry interval | 100 ms |
| Observed sample spacing | ≈ **8.94 ms** (do **not** claim continuous 100 ms cadence) |
| Observed GPU utilization in samples | **0%** / **0%** (do **not** imply sustained GPU load) |
| CPU benchmark | completed |
| Concurrency | concurrency=2, completed=8, failed=0, timed_out=0 |
| Force compare | produced successfully |
| SHA256SUMS | **17/17** entries verified (Colab and local re-check 2026-12-09) |
| Telemetry extraction regression | **7 passed** |

Checksum-covered evidence files under `evidence/m10-rerun-02/` were **not** edited during acceptance recording. Earlier `evidence/m10/` layout/README remains as historical tooling notes; the accepted run is **`m10-rerun-02`**.

### 19.5 Quality-gate / regression results (harness era)

| Gate | Result |
|---|---|
| P02 pytest + branch coverage (post M10-CORRECTION) | **278 passed**, **2 deselected**; coverage **92.51%** (gate 92%) |
| Focused telemetry extraction tests | **7 passed** (`tests/unit/test_m10_telemetry_extraction.py`) |
| Ruff check / format (incl. `validation/`) | clean |
| Root `uv run pytest -q` | **34 passed** |
| P01 non-hardware (prior baseline) | **2757 passed**, **14 deselected** |

### 19.6 Acceptance status

**DONE (owner-accepted 2026-12-09).** Hardware evidence path: `projects/02-inference-bench/evidence/m10-rerun-02/`. Qualifications in §19.4 apply. M11 completed in §20.

## 20. M11 evidence — Documentation, demo and release audit

### 20.1 Deliverables

| Item | Path |
|---|---|
| README install/quickstart, CPU + Colab paths, optional deps, limitations | `README.md` |
| Contributor guide | `CONTRIBUTING.md` |
| CPU terminal demo | `examples/demo_cpu.sh`, `examples/README.md` |
| Decisions | `docs/adr/DEC-M11.md` |

### 20.2 Claim audit (against `evidence/m10-rerun-02/`)

| Claim area | Evidence / disposition |
|---|---|
| Colab Tesla T4 identity | `environment/environment.json` + `nvidia-smi.txt`; owner-accepted |
| CUDA execution | `benchmarks/cuda-benchmark.json` backend `pytorch_cuda`, completed=20 |
| NVML telemetry present | `telemetry/telemetry-observations.json` provider=nvml, samples=2, UUID match |
| Continuous 100 ms sampling | **Not claimed** — configured 100 ms, observed delta ≈8.94 ms |
| Sustained GPU load / util | **Not claimed** — sample util values were 0% |
| CPU path works | Local `examples/demo_cpu.sh` run 2026-12-09; also scenario D in evidence |
| Concurrency accounting | scenario E: completed=8 failed=0 timed_out=0 |
| Force compare | `validation/compare-force.json` |
| Manifest integrity | SHA256SUMS **17/17** verified locally 2026-12-09 |
| Synthetic matmul = production inference | **Not claimed** |
| GPU superiority vs CPU | **Not claimed** |

Validation summary file verdict left as `PASSED_PENDING_OWNER_REVIEW`; acceptance remains tracker-only.

### 20.3 Project 01 safety

Project 01 **source**, **tests**, and **pyproject** were unchanged during M11 (`git diff --name-only` on `projects/01-gpu-system-inspector/{src,tests,pyproject.toml,examples,validation}` is empty). Pre-existing Project 01 **documentation** and **notebook** changes were preserved and not edited during M11.

### 20.4 Quality gates (executed 2026-12-09)

| Gate | Result |
|---|---|
| Unified `--with-regressions --python 3.11` | **9/9 PASS** |
| P02 pytest + coverage | **278 passed**, 2 deselected; **92.51%** |
| Root pytest | **34 passed** |
| P01 non-hardware | **2757 passed**, 14 deselected |
| CPU demo script | exit 0; version/inspect/benchmark/report OK |

### 20.5 Completed / deferred / commit state

**Completed:** M00–M11 for Project 02 documentation and accepted T4 evidence recording.

**Deferred:** TensorRT; device-event CUDA timing; background telemetry; CI/mypy; public PyPI upload.

**Commit state:** Branch `feat/gpu-system-inspector-baseline`, HEAD `33de228c15d26cf787c6f80ab09b351eb960276d`. **No commit or push** by the agent. Owner may create a commit separately. Workspace remains dirty with pre-existing root/P01 doc changes and untracked `projects/02-inference-bench/`.

### 20.6 Acceptance status

**DONE (owner-accepted 2026-12-09).** Not a public release.
