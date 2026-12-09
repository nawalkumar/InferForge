# Contributing to InferenceBench (InferForge Project 02)

Status lives in [`TRACKER.md`](TRACKER.md). Methodology is frozen in
[`docs/REQUIREMENTS.md`](docs/REQUIREMENTS.md) and
[`docs/BENCHMARK_METHODOLOGY.md`](docs/BENCHMARK_METHODOLOGY.md).

## Ground rules

1. **Project 01 is frozen.** Do not modify `projects/01-gpu-system-inspector/` source, tests, packaging, or approved evidence.
2. **Missing is not zero.** Unavailable telemetry and statistics stay JSON `null` with reasons; never coerce to numeric zero.
3. **No silent CPU fallback.** Requested `pytorch_cuda` must fail clearly when CUDA/torch is unavailable.
4. **No fabricated hardware claims.** Fakes and CPU runs are not Colab T4 evidence. Owner-reviewed evidence is under `evidence/m10-rerun-02/`.
5. **Empty runtime dependencies.** Optional `torch` and `nvidia-ml-py`/`pynvml` stay undeclared and lazy-loaded.
6. **Do not invent CI or type checkers** unless the owner authorizes them (M09 left both out).
7. **Preserve accepted methodology** (percentiles, `pstdev`, throughput, timeouts, fingerprint refuse-by-default).

## Development setup

Requirements: Python 3.11+, [uv](https://docs.astral.sh/uv/). No GPU required for the default suite.

```bash
git clone https://github.com/nawalkumar/InferForge.git && cd InferForge
uv sync
cd projects/02-inference-bench
uv run inferforge-bench version
uv run pytest
```

## Quality gates

From the repository root:

```bash
uv run python projects/02-inference-bench/scripts/run_quality_gates.py
uv run python projects/02-inference-bench/scripts/run_quality_gates.py --with-regressions --python 3.11
```

| Marker | Default | Need |
|---|---|---|
| (none) | yes | CPU-only fakes |
| `hardware` | **deselected** | Real NVIDIA GPU + optional torch/NVML |

Branch coverage gate: **92%** (`fail_under = 92`).

## Optional GPU stacks

```bash
pip install nvidia-ml-py          # NVML telemetry
# Install a CUDA-enabled torch build separately when validating pytorch_cuda
```

Colab T4 workflow: `notebooks/colab_t4_validation.ipynb` and
`validation/m10_hardware_validation.py`.

## Where things live

```
src/inference_bench/     package (engine, backends, telemetry, reporting, CLI)
tests/unit|integration|hardware/
validation/              M10 hardware entry point
evidence/m10-rerun-02/   owner-accepted Colab T4 artifacts
examples/                CPU demo script
docs/adr/                milestone decisions
```

## Pull requests

- Prefer Project 02-only diffs.
- Do not weaken coverage or skip failing tests to greenwash a change.
- Record evidence commands and results in `TRACKER.md` when changing milestone status.
- Do not commit or push secrets, Colab tokens, or unrelated dirty root/Project 01 files.
