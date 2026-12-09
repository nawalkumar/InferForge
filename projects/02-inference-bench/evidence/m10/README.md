# M10 evidence — InferenceBench hardware validation

Target environment: **Google Colab — NVIDIA Tesla T4**.

## Status

| Kind | Status |
|---|---|
| Unit / fake CUDA↔NVML identity tests | Executed in the default CPU suite |
| Local Cursor/WSL GPU execution | **Not available** in the M10 agent environment (`nvidia-smi` missing; no torch/pynvml) |
| Colab T4 raw artifacts | Accepted run is **`../m10-rerun-02/`** (not this directory) |
| Owner review | **Owner-accepted 2026-12-09** (recorded in `TRACKER.md` §19) |

This directory intentionally does **not** contain fabricated GPU reports.

### Note on an earlier Colab run

An early Colab T4 execution produced real NVML samples in `benchmarks/cuda-benchmark.json` under nested `telemetry.samples`, but scenario `C_telemetry` failed because the validation script incorrectly looked for top-level `telemetry_samples`. That was a **harness false negative**. Do not treat that failed summary as proof that NVML was absent. Re-run the validation entry point with the corrected script; do not rewrite the original evidence in place.

## How to produce real evidence

On a Colab T4 runtime (or any NVIDIA GPU host) with the InferForge tree available:

```bash
# Install optional GPU stacks (versions vary by Colab image)
pip install -q torch nvidia-ml-py
pip install -e projects/02-inference-bench

python projects/02-inference-bench/validation/m10_hardware_validation.py \
  --output-dir projects/02-inference-bench/evidence/m10 \
  --matrix-size 256 \
  --measurement-iterations 20
```

Or open `notebooks/colab_t4_validation.ipynb` and run all cells.

Expected layout after a successful run:

```text
evidence/m10/
├── README.md
├── environment/
│   ├── environment.json
│   ├── nvidia-smi.txt
│   └── package-versions.txt
├── capability/
│   ├── inspect-output.txt
│   └── inspect.json
├── benchmarks/
│   ├── cuda-benchmark.json
│   ├── cuda-benchmark.csv
│   ├── cpu-benchmark.json
│   └── concurrency-benchmark.json
├── telemetry/
│   ├── telemetry-report.json
│   └── telemetry-observations.json
├── validation/
│   ├── validation-summary.json
│   ├── validation-log.txt
│   └── compare-force.json
└── SHA256SUMS.txt
```

## Interpretation rules

- Configured `telemetry_interval_ms=100` is **not** proof of an observed 100 ms sampling cadence.
- `supports_concurrent_invokes` does **not** prove overlapping GPU kernels or speedup.
- CPU vs CUDA functional comparison is **not** a general performance claim.
- Synthetic matmul is **not** real-world model inference.
- Owner review is required before any hardware-validated tracker claim.

## Dry run on CPU-only machines

```bash
python projects/02-inference-bench/validation/m10_hardware_validation.py \
  --output-dir /tmp/inferforge-m10-dry \
  --allow-missing-gpu
```

Exit 0 with verdict `BLOCKED_HARDWARE_EVIDENCE_PENDING` means prerequisites were checked and reported; it is **not** hardware success.
