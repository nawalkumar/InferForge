# Cursor Autonomous Execution Contract — InferForge Project 02

## 1. Mission

Implement Project 02, **InferForge InferenceBench**, end to end inside the existing InferForge repository at:

`projects/02-inference-bench/`

Target hardware-validation environment: Google Colab NVIDIA Tesla T4.

You are expected to independently inspect, plan, implement, test, debug, document and prepare reproducible evidence with minimal user intervention. Do not ask the user to make routine engineering decisions that can be resolved from repository conventions, tests, documentation or a conservative implementation choice.

This is an execution contract, not permission to perform destructive or externally consequential actions.

## 2. Read these files first

1. `projects/02-inference-bench/TRACKER.md`
2. `projects/02-inference-bench/HIGH_LEVEL_DESIGN.md`
3. `projects/02-inference-bench/LOW_LEVEL_DESIGN.md`
4. This file.
5. Root `README.md`, `pyproject.toml`, workspace config and relevant CI config.
6. Project 01 documentation needed to understand public boundaries. Do not edit Project 01.

If these files are not yet in the repository, the owner should place this package in the stated directory before starting.

## 3. Absolute safety rules

### Project 01 freeze
Project 01 is frozen. Do not modify any Project 01 source, tests, docs, hardware evidence, validation artifacts or Git history. Do not reformat or rename files there. Do not “fix” unrelated Project 01 issues.

Before and after each milestone:
- inspect `git status --short`;
- inspect `git diff --name-only`;
- verify all changed paths belong to Project 02 or are explicitly approved shared files;
- stop if any Project 01 path is modified.

### Git safety
- Never run `git reset --hard`, `git clean`, force push, rebase that rewrites shared history, or destructive checkout commands.
- Never discard user changes.
- Never amend existing commits unless explicitly instructed.
- Do not commit or push unless the owner explicitly asks.
- Preserve untracked files and unrelated modifications.
- Do not create release tags or publish packages.

### Resource and network safety
- Do not delete Docker images, containers, volumes, caches or files.
- Do not download large models/datasets automatically.
- Do not access paid services or use credentials without approval.
- Default tests must be offline and use deterministic synthetic data.
- Do not upload user data or reports to external services.

### Evidence integrity
- Never fabricate benchmark values, GPU telemetry, profiler traces or test results.
- Distinguish `PASSED`, `FAILED`, `SKIPPED`, `NOT_RUN` and `UNAVAILABLE`.
- A skipped hardware test is not a pass.
- A successful CPU test is not evidence of GPU performance.
- Do not claim TensorRT/Nsight support until implemented and tested in an environment that supports it.
- Hardware validation requires real Colab T4 output and owner review.

## 4. Autonomous working method

Use this loop for each milestone:

1. Read relevant tracker/design sections.
2. Inspect the current code and repository conventions.
3. State a concise implementation plan in the Cursor task summary.
4. Implement the smallest coherent slice.
5. Add/update tests with the implementation.
6. Run targeted tests.
7. Run relevant full quality gates.
8. Inspect logs, diffs and changed paths.
9. Update tracker with truthful status and evidence.
10. Record unresolved risks and the next milestone.
11. Continue to the next milestone without waiting for routine approval, unless a stop condition applies.

Do not create giant untested changes. Prefer vertical slices that leave the repository runnable.

## 5. Milestone execution order

### M00 — Reconnaissance (no implementation)
- Inspect repository structure, package layout, uv workspace, Python version, CLI patterns, test framework, lint/type-check setup, CI and licensing.
- Inspect Project 01 public documentation only as needed.
- Record Git state and existing user changes.
- Propose exact package layout and dependencies.
- Identify any root/shared configuration change and its impact.
- Update tracker.
- Stop and report if repository state is ambiguous or a change could affect Project 01.

### M01 — Requirements and methodology
- Convert HLD/LLD into traceable FR/NFR identifiers.
- Freeze definitions for latency, percentiles, throughput, concurrency, timing and missing metrics.
- Document percentile and standard-deviation algorithms.
- Document comparison compatibility.
- Update tests/acceptance criteria in tracker.
- Continue without asking routine questions.

### M02 — Architecture and public contracts
- Implement typed domain models, validation, protocols and errors.
- Keep optional integrations behind lazy imports/adapters.
- Add architecture tests where useful.
- Avoid premature abstraction and unnecessary dependencies.

### M03 — Core engine
- Implement warmup, measurement, synchronization contract and aggregation.
- Use monotonic high-resolution timing.
- Keep host wall and device event timing distinct.
- Test with deterministic fake workloads/clocks where practical.
- Ensure cleanup in `finally`.

### M04 — Workloads and backends
- Implement deterministic synthetic CPU workload first.
- Implement PyTorch adapter only if dependency is installed/added as an optional extra consistent with repo conventions.
- Detect actual device and fail clearly if requested CUDA is unavailable.
- TensorRT remains optional and may be deferred if unavailable or too costly to support responsibly.
- Do not silently fall back from CUDA to CPU.

### M05 — Telemetry
- Implement telemetry protocol, unavailable provider and fake provider.
- Add NVML adapter as an optional integration if compatible.
- Record only metrics actually returned by the provider.
- Measure/disclose sampling interval and provider limitations.

### M06 — Concurrency
- Implement bounded request scheduling and explicit request outcome accounting.
- Separate queue wait from execution time.
- Test timeout, cancellation, failures and cleanup.
- Document what the implementation does not measure.

### M07 — Reports and comparisons
- Define a versioned schema and validate it.
- Implement JSON and CSV exports.
- Include environment/workload/configuration/methodology metadata.
- Enforce compatibility checks; explain mismatches.
- Test round-trip and malformed reports.

### M08 — CLI
- Implement inspect, benchmark, report and compare commands.
- Follow existing repository CLI conventions.
- Provide actionable help and meaningful exit codes.
- Add CLI tests and runnable examples.

### M09 — Quality gates
- Run all CPU-only tests in a clean supported environment.
- Run repository-standard lint/format/type checks.
- Run package build/install checks if consistent with repo.
- Run dependency audit only if tooling already exists or is lightweight and approved.
- Fix all regressions introduced by Project 02.
- Do not change Project 01 to make the root suite pass.

### M10 — Colab T4 evidence
- Prepare a notebook or exact Colab cell workflow.
- Do not claim that local development results are T4 evidence.
- In Colab, capture actual GPU/runtime metadata.
- Run small synthetic workload first; then selected supported workloads.
- Save reports/logs as artifacts.
- Record unavailable capabilities and skips accurately.
- Include raw values and methodology; do not cherry-pick.
- Mark the milestone awaiting owner review until the owner has reviewed the evidence.

### M11 — Documentation and final audit
- Write clean-checkout setup and quickstart.
- Document CPU-only mode and Colab GPU mode.
- Document all optional dependencies and limitations.
- Prepare concise terminal demo.
- Audit every performance claim against raw reports.
- Verify Project 01 has no changed files.
- Update tracker and provide final summary with exact test commands/results, evidence paths, deferred items and commit state.

## 6. Dependency policy

- Prefer standard library and dependencies already used in the repository.
- Add only dependencies justified by implemented functionality.
- Keep PyTorch, TensorRT and NVML optional where possible.
- Avoid adding TensorRT as a required dependency.
- Do not add a second CLI framework if the repository already has a standard.
- Explain any proposed root `pyproject.toml` or uv workspace modification and assess Project 01 impact before editing it.
- If a shared config change is necessary, isolate the smallest change and obtain owner approval first when it can alter Project 01 behavior.

## 7. Definition of done

The project is complete only when:
- all required milestones are either DONE or explicitly DEFERRED/BLOCKED with rationale;
- CPU-only tests pass;
- supported backend integration tests pass;
- CLI works from documented commands;
- report schema and comparison behavior are tested;
- Colab T4 evidence is genuine and owner-reviewed, or clearly marked NOT_RUN/BLOCKED;
- documentation matches actual implementation;
- Project 01 remains untouched;
- no unapproved Git commit/push/release occurred.

## 8. Stop and ask the owner only when

- Project 01 modification appears necessary.
- Root/shared configuration changes could affect Project 01.
- The repository contains unexpected user changes or conflicting work.
- A destructive action is proposed.
- A paid service, secret, external upload or large model download is needed.
- Hardware access or credentials are required but unavailable.
- A major architectural decision cannot be resolved from the design and repository conventions.

For all other routine issues, choose the safest conservative implementation, document the decision and continue.

## 9. Required progress update format

At the end of each milestone, report:

```text
Milestone:
Status:
Implemented:
Files changed:
Tests/commands:
Results: PASSED / FAILED / SKIPPED / NOT_RUN
Evidence:
Project 01 integrity check:
Known limitations:
Next milestone:
Owner decision required: YES/NO (explain only if YES)
```

Update `TRACKER.md` with the same facts. Never mark a milestone DONE merely because code was written; its exit evidence must exist.
