# InferForge InferenceBench

GPU inference benchmarking and profiling engine — Project 02 in the InferForge series.

**Current status:** M01–M11 complete. M10 Colab Tesla T4 evidence owner-accepted (`evidence/m10-rerun-02/`, 2026-12-09). See `TRACKER.md`.

## Objective

Measure inference latency distributions, throughput and controlled concurrency; capture available GPU telemetry; export reproducible JSON/CSV reports; and compare compatible benchmark runs.

## Target validation environment

Google Colab NVIDIA Tesla T4. CPU-only development and tests are also required.

## Documents

- `TRACKER.md` — milestones, acceptance criteria and progress.
- `HIGH_LEVEL_DESIGN.md` — architecture and use cases.
- `LOW_LEVEL_DESIGN.md` — technical interfaces, algorithms and schemas.
- `CURSOR_AUTONOMOUS_EXECUTION.md` — autonomous execution and safety contract.
- `docs/REQUIREMENTS.md` — frozen FR/NFR (M01).
- `docs/BENCHMARK_METHODOLOGY.md` — frozen metric definitions (M01).
- `docs/adr/DEC-M02.md` … `DEC-M11.md` — package through documentation/release-audit decisions.
- `CONTRIBUTING.md` — local setup and quality gates.
- `examples/` — CPU demo script.

## Important boundaries

- Project 01 is frozen and must remain unchanged.
- No fabricated benchmark or hardware evidence.
- TensorRT is **not** implemented. NVML telemetry is optional and lazy-loaded.
- No automatic large model downloads.
- Colab Tesla T4 evidence is owner-accepted (2026-12-09) under `evidence/m10-rerun-02/` with the qualifications in that tracker section.
- Core package has **empty** runtime dependencies. PyTorch and `pynvml`/`nvidia-ml-py` are optional and never required to import `inference_bench` or run the CPU backend.

## Installation and quickstart

### CPU-only (default development path)

From the InferForge repository root (Python 3.11+, [uv](https://docs.astral.sh/uv/)):

```bash
uv sync
cd projects/02-inference-bench
uv run pytest
uv run inferforge-bench --help
uv run inferforge-bench version
bash examples/demo_cpu.sh   # from repo root: bash projects/02-inference-bench/examples/demo_cpu.sh
```

No CUDA, PyTorch, or NVML is required for this path.

### Colab / NVIDIA GPU path

1. Use a Colab runtime with an NVIDIA GPU (validated: **Tesla T4**).
2. Install optional stacks and the editable package, then run the M10 entry point (see Hardware validation below) or `notebooks/colab_t4_validation.ipynb`.
3. Do not treat CPU demo timings as T4 evidence.

## Quality gates (M09)

From the repository root (CPU-only; no GPU required):

```bash
# Default Project 02 gates: lock, deps, ruff, pytest+cov (≥92% branch),
# wheel packaging, isolated CPU install/CLI smoke
uv run python projects/02-inference-bench/scripts/run_quality_gates.py

# Also run root scripts/tests + Project 01 non-hardware regression
uv run python projects/02-inference-bench/scripts/run_quality_gates.py --with-regressions --python 3.11
```

- Hardware tests under `tests/hardware/` use marker `hardware` and are **deselected by default**.
- Type checking is not configured (same as Project 01 OQ-08). No CI workflow is invented.
- See `docs/adr/DEC-M09.md` and `TRACKER.md` §18 for acceptance evidence.

## Hardware validation (M10 — Colab T4, owner-accepted)

**Accepted evidence directory:** [`evidence/m10-rerun-02/`](evidence/m10-rerun-02/) (Google Colab Tesla T4, 2026-12-09).  
Validation summary file verdict remains `PASSED_PENDING_OWNER_REVIEW`; **owner acceptance is recorded in `TRACKER.md`** (do not rewrite checksum-covered artifacts).

Verified highlights (see tracker §19.4 for full qualifications):

- Scenarios A–F passed; CUDA benchmark `completed=20`; NVML telemetry with 2 samples; CPU + concurrency scenarios completed; force compare OK.
- SHA256SUMS: **17/17** verified.
- Configured telemetry interval was **100 ms**; observed sample spacing was ≈**8.94 ms** — **not** a continuous 100 ms cadence claim.
- Observed GPU utilization samples were **0%** — **not** evidence of sustained GPU load.
- Workload is synthetic matmul, **not** production model inference.

Re-run on a GPU host (writes a new evidence tree; do not overwrite `m10-rerun-02` lightly):

```bash
pip install -q nvidia-ml-py
pip install -q -e projects/02-inference-bench
python projects/02-inference-bench/validation/m10_hardware_validation.py \
  --output-dir /tmp/inferforge-m10-evidence \
  --matrix-size 256 \
  --measurement-iterations 20
```

Notebook: `notebooks/colab_t4_validation.ipynb`. Decisions: `docs/adr/DEC-M10.md`.

CUDA↔NVML correlation prefers GPU UUID / `CUDA_VISIBLE_DEVICES` and fails closed when identity is ambiguous.

## CLI workflow (M08)

There is **no** separate `validate` command; validation is part of `benchmark` / `report` / `compare`.

```bash
# 1) Help / version
uv run inferforge-bench --help
uv run inferforge-bench version

# 2) Inspect workloads, backends, telemetry probes
uv run inferforge-bench inspect
uv run inferforge-bench inspect --json

# 3) CPU benchmark + JSON/CSV export
uv run inferforge-bench benchmark \
  --workload synthetic-matmul \
  --backend cpu \
  --device cpu \
  --warmup-iterations 2 \
  --measurement-iterations 20 \
  --concurrency 1 \
  --matrix-size 32 \
  --output run.json \
  --csv run.csv \
  --csv-mode summary

# 4) Display / re-export a saved report
uv run inferforge-bench report run.json
uv run inferforge-bench report run.json --csv samples.csv --csv-mode samples

# 5) Compare two reports (default refuse on fingerprint mismatch)
uv run inferforge-bench compare baseline.json candidate.json

# 6) Explicit force-compare (still lists every difference)
uv run inferforge-bench compare baseline.json candidate.json --force
```

### Exit codes

| Code | Meaning |
|---|---|
| 0 | Success |
| 1 | Benchmark status `partial` / `failed` |
| 2 | Usage or configuration error |
| 3 | Requested capability unavailable/unsupported |
| 4 | Report validation or I/O error |
| 5 | Default compare refused (incompatible fingerprints) |
| 6 | Unexpected internal error |
| 130 | Interrupted |

CUDA/`pytorch_cuda` requires optional PyTorch in the environment; without it the CLI exits with a capability/usage error and does **not** silently fall back to CPU. Real-GPU evidence: see `evidence/m10-rerun-02/` (owner-accepted).

## Supported backends (M04)

| Backend | Config value | Devices | Dependency |
|---|---|---|---|
| CPU | `cpu` | `cpu` | none |
| PyTorch CUDA | `pytorch_cuda` | `cuda` / `cuda:N` | optional `torch` (undeclared) |

## Supported workloads (M04)

| Workload id | Description |
|---|---|
| `synthetic-matmul` | Deterministic square matmul; stdlib on CPU, PyTorch tensors on CUDA |

## Telemetry (M05)

Architecture:

- `TelemetryProvider` protocol (M02) → `UnavailableTelemetryProvider` / `NvmlTelemetryProvider`
- `TelemetryCollector` — synchronous, interval-gated sampling during the **measurement window only**
- Engine attaches samples to `BenchmarkResult` without changing latency/throughput math

### Supported metrics (when NVML returns them)

| Field | Meaning | Missing representation |
|---|---|---|
| `gpu_utilization_percent` | NVML GPU util 0–100 | `None` (never sentinel `0`) |
| `memory_used_bytes` / `memory_total_bytes` | NVML memory info | `None` each |
| `temperature_c` | GPU temperature | `None` |
| `power_watts` | Power draw (mW→W) | `None` |
| `device_name` / `device_uuid` | GPU identity | `None` |

Sample-level `availability` is `available` / `unavailable` / `unsupported` / `error`. One failed metric does not zero the others.

Memory *utilization percent* is not a separate schema field; when both used and total are present, callers may derive `used/total`.

### Sampling interval

- Enable with `telemetry_enabled=True`
- `telemetry_interval_ms` optional; default **100** when omitted (DEC-M05-02)
- Disclosed on `BenchmarkResult.telemetry_interval_ms`
- Samples at measurement window open, on interval ticks after measured requests, and at window close
- **No background threads**; sampling is synchronous and may add query overhead (not subtracted from latency)

### Device selection

- CPU device → unsupported GPU telemetry (`cpu_device_no_gpu_telemetry`); benchmark still runs
- CUDA `cuda` / `cuda:N` → NVML device resolved by **UUID** and/or `CUDA_VISIBLE_DEVICES` (DEC-M10-03); multi-GPU without reliable identity fails closed (no silent wrong-GPU telemetry)
- CUDA usable without NVML; NVML usable without PyTorch — capabilities are independent

### Optional NVML install

InferenceBench does **not** declare `nvidia-ml-py` / `pynvml`:

```bash
pip install nvidia-ml-py
```

### Example (illustrative fixture — not real hardware evidence)

```python
from datetime import UTC, datetime

from inference_bench.domain import BackendKind, BenchmarkConfig, MetricAvailability
from inference_bench.engine import run_benchmark
from inference_bench.nvml_telemetry import NvmlTelemetryProvider
from inference_bench.workloads import SYNTHETIC_MATMUL_ID, build_synthetic_matmul_spec
from inference_bench.backends import create_workload_for_config

# In unit tests, inject a fake pynvml module instead of a real GPU.
provider = NvmlTelemetryProvider()  # lazy-loads pynvml; fails clearly if missing

config = BenchmarkConfig(
    workload_id=SYNTHETIC_MATMUL_ID,
    backend=BackendKind.PYTORCH_CUDA,
    device="cuda:0",
    batch_size=1,
    warmup_iterations=2,
    measurement_iterations=20,
    telemetry_enabled=True,
    telemetry_interval_ms=100,
)
# ... create CUDA workload, then:
# result = run_benchmark(config, workload, telemetry_provider=provider)
# assert result.telemetry_samples[0].availability in {
#     MetricAvailability.AVAILABLE, MetricAvailability.ERROR, ...
# }
```

CPU-only with telemetry enabled records an explicit unavailable/unsupported sample and a `telemetry_unavailable` warning — never fabricated zeros.

### Telemetry vs zero

| Situation | Representation |
|---|---|
| Telemetry disabled | no samples; `telemetry_interval_ms is None` |
| Provider missing / CPU device | warning + unavailable/unsupported sample; metric fields `None` |
| Provider returned 0% util | `gpu_utilization_percent == 0.0` **only** when genuinely returned |
| Temperature unsupported | `temperature_c is None` while other fields may remain available |

## CPU usage example

```python
from inference_bench.backends import create_workload_for_config, resolve_backend
from inference_bench.domain import BackendKind, BenchmarkConfig
from inference_bench.engine import run_benchmark
from inference_bench.workloads import SYNTHETIC_MATMUL_ID, build_synthetic_matmul_spec

spec = build_synthetic_matmul_spec(batch_size=1, matrix_size=32, seed=0)
config = BenchmarkConfig(
    workload_id=SYNTHETIC_MATMUL_ID,
    backend=BackendKind.CPU,
    device="cpu",
    batch_size=1,
    warmup_iterations=2,
    measurement_iterations=20,
    seed=0,
)
workload = create_workload_for_config(config, spec)
result = run_benchmark(config, workload)
print(result.status, result.latency.p50_ms, result.throughput.requests_per_second)
```

## Concurrency (M06)

- `concurrency=1` — sequential path (unchanged M03 FakeClock behavior).
- `concurrency>1` — `ThreadPoolExecutor` with `max_workers=concurrency`.
- Workloads used with `concurrency>1` must set `supports_concurrent_invokes=True` (built-in synthetic matmul does).
- `measurement_iterations` is the **total** offered budget (not × concurrency).
- Timeout is measured from `submitted_at_ns` (includes queue wait).
- Cancellation is **cooperative** via `CancelToken` / `get_current_cancel_token()`; running Python threads are **not** force-killed.
- The measurement window closes when every offered request has a terminal status; post-window straggler waiting does **not** enlarge throughput’s window.
- Late completions after timeout are ignored for accounting; workers are still awaited before cleanup (that wait is **unbounded** if a worker never returns).
- `straggler_grace_seconds` only controls when `concurrency_unbounded_straggler_wait` is warned (default: `timeout_seconds`, else 30s).
- Warning `concurrency_not_gpu_parallelism` is attached when `concurrency > 1`.

```python
config = BenchmarkConfig(
    workload_id=SYNTHETIC_MATMUL_ID,
    backend=BackendKind.CPU,
    device="cpu",
    batch_size=1,
    warmup_iterations=2,
    measurement_iterations=100,  # offered budget
    concurrency=4,  # max in-flight
    timeout_seconds=2.0,  # from submitted_at_ns; omit for no timeout
    straggler_grace_seconds=5.0,  # optional; warning threshold only
)
```

## Reporting and comparison (M07)

Library APIs (no CLI yet):

```python
from datetime import UTC, datetime
from inference_bench.environment import collect_environment_metadata
from inference_bench.reporting import (
    build_report,
    dumps_report,
    write_report_json,
    write_report_csv,
)
from inference_bench.comparison import compare_reports
from inference_bench.errors import IncompatibleReportsError

env = collect_environment_metadata()
report = build_report(result, environment=env, created_at_utc=datetime.now(tz=UTC))
write_report_json("run.json", report)
write_report_csv("run.csv", report, mode="summary")  # or mode="samples"

# Default compare refuses incompatible fingerprints.
try:
    comparison = compare_reports(report_a, report_b)
except IncompatibleReportsError as exc:
    for diff in exc.differences:
        print(diff.field, diff.left, diff.right)

# Explicit force still lists every fingerprint difference.
comparison = compare_reports(report_a, report_b, force=True)
```

- Schema: `inferforge.inference_bench.report` / `1.0` (unchanged calculation semantics).
- Missing telemetry/statistics remain JSON `null` (never coerced to zero).
- Operational `config.metadata` is excluded from the compatibility fingerprint.

## Optional dependencies

| Package | Role | Declared? |
|---|---|---|
| (none) | CPU core, CLI, reporting | runtime deps stay empty |
| `torch` (CUDA build) | `pytorch_cuda` backend | **no** — optional / lazy |
| `nvidia-ml-py` (`pynvml`) | NVML telemetry | **no** — optional / lazy |
| `pytest`, `pytest-cov`, `jsonschema` | tests | test dependency group |

TensorRT is **not** implemented.

## Known limitations

- Synchronous telemetry sampling can miss intervals during long invokes; configured interval ≠ observed cadence.
- M06 cannot force-stop a non-cooperative running callable; permanently blocked workers can hang shutdown.
- M09 local gates do not invent CI or type checking.
- Device-event CUDA timing deferred; TensorRT deferred.
- Accepted T4 run recorded 0% GPU util on both telemetry samples and ≈8.94 ms sample spacing at a 100 ms configured interval — interpret carefully.
- Distribution classifier includes `Private :: Do Not Upload` (not a public PyPI release).

Track progress in `TRACKER.md`.
