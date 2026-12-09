# DEC-M10 — Real GPU hardware validation and CUDA↔NVML identity

**Status:** Implemented 2026-12-08 for tooling + identity correction; **hardware evidence pending** Colab T4 execution and owner review (not owner-accepted; not HARDWARE_VALIDATED).

| ID | Decision |
|---|---|
| DEC-M10-01 | Target validation environment remains **Google Colab NVIDIA Tesla T4**. Local Cursor/WSL without NVIDIA GPU cannot complete hardware evidence. |
| DEC-M10-02 | Single hardware entry point: `validation/m10_hardware_validation.py` (Colab notebook `notebooks/colab_t4_validation.ipynb` wraps it). Evidence lands in `evidence/m10/`. |
| DEC-M10-03 | CUDA↔NVML correlation prefers **GPU UUID** (torch device property UUID ↔ NVML UUID). Next: `CUDA_VISIBLE_DEVICES` token mapping (index or UUID). Index equality alone is allowed only for the **single-NVML-device** case when CVD is unset and no CUDA UUID is available. Multi-GPU without identity → telemetry correlation **fails closed** (unavailable/ambiguous); never silently attach another GPU’s metrics. |
| DEC-M10-04 | Missing / unusable UUIDs, empty CVD, CVD token out of range, lookup failures, and ambiguous UUID matches are explicit failure reasons — not numeric zeros. |
| DEC-M10-05 | Telemetry sampling remains **synchronous interval-gated** (DEC-M05-03). M10 does **not** introduce a background sampler. Evidence must record configured interval, sample count, timestamps, and observed deltas; a configured 100 ms interval is never proof of observed 100 ms cadence. |
| DEC-M10-06 | Concurrency validation uses the existing engine contract. `supports_concurrent_invokes` does not imply overlapping GPU kernels or throughput speedup. |
| DEC-M10-07 | Synthetic matmul CUDA runs are functional hardware checks, **not** real-world model inference claims. CPU vs CUDA comparisons are functional, not general superiority claims. |
| DEC-M10-08 | No silent CUDA→CPU fallback when `backend=pytorch_cuda` is requested. Missing GPU → exit 3 (or dry-run `--allow-missing-gpu` with verdict `BLOCKED_HARDWARE_EVIDENCE_PENDING`). |
| DEC-M10-09 | M10 may be marked tracker-complete for **tooling** while status remains **BLOCKED — HARDWARE EVIDENCE PENDING** until real Colab artifacts exist and the owner reviews them. M11 is not started. |

## Corrective change vs M05

DEC-M05-06 required the monitored NVML index to match `cuda:N` with no silent GPU-0 substitution. M10 preserves “no silent wrong GPU” and **tightens** mapping: logical ordinals are correlated via UUID / CVD rather than assuming physical index equality under multi-GPU or remapped visibility.

## Evidence limitations (agent environment)

- No `nvidia-smi`, no torch, no pynvml in the M10 agent host → real Scenarios A–F **not executed** here.
- Unit tests cover identity correlation with fakes only.
- Owner must run the Colab workflow and review `evidence/m10/` before any hardware-validated claim.

## Correction — telemetry extraction (DEC-M10-10)

| ID | Decision |
|---|---|
| DEC-M10-10 | `scenario_telemetry_observations` must read the **exported report** nested object `telemetry.samples` / `telemetry.interval_ms` / `telemetry.provider` (M07 JSON schema). Flat engine fields `telemetry_samples` / `telemetry_interval_ms` / `telemetry_provider` are **not** present at the report root and must not be used. |

**Incident:** An early Colab T4 run produced real NVML samples under `telemetry.samples`, but scenario `C_telemetry` failed because the harness looked for top-level `telemetry_samples`. That failure was a **validation-harness false negative**, not missing NVML data. The original Colab artifacts are not rewritten; a fresh Colab run after this fix is required before claiming C_telemetry PASS on hardware.
