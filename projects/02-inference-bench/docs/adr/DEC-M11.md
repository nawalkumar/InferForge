# DEC-M11 — Documentation, demo and release audit

**Status:** Implemented 2026-12-09; ready for owner review (not a public release).

| ID | Decision |
|---|---|
| DEC-M11-01 | M11 delivers in-repo documentation and a CPU demo only. It does **not** publish to PyPI, create GitHub Releases, invent CI, or force-commit the dirty workspace. |
| DEC-M11-02 | Accepted hardware evidence path is `evidence/m10-rerun-02/` (owner-accepted 2026-12-09). Validation summary file verdict remains `PASSED_PENDING_OWNER_REVIEW`; acceptance is recorded in `TRACKER.md`. |
| DEC-M11-03 | README / CONTRIBUTING document both CPU-only and Colab paths, optional deps (`torch`, `nvidia-ml-py`), and explicit non-claims (no 100 ms cadence guarantee; M10 util samples were 0%; synthetic matmul ≠ production inference). |
| DEC-M11-04 | Terminal demo is `examples/demo_cpu.sh` (CPU-only). CUDA demo remains the M10 validation entry point / Colab notebook. |
| DEC-M11-05 | Claim audit (TRACKER §20) must cite raw evidence paths; no new performance superiority claims. |
| DEC-M11-06 | No Project 01 edits; no root shared-config edits in M11 unless the owner explicitly authorizes a named change. |
| DEC-M11-07 | “Exact commit” in the M11 checklist means documenting current HEAD and that **no** M11 commit was created by the agent (owner commits separately). |

## Deferred / out of scope

- Public packaging polish beyond the existing `Private :: Do Not Upload` classifier.
- Device-event CUDA timing; TensorRT.
- Background telemetry threads.
- New report schema versions.
