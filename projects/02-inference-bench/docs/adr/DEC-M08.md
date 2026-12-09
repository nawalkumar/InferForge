# DEC-M08 — CLI surface and exit codes

**Status:** Implemented 2026-12-07; ready for owner review (not owner-accepted).

| ID | Decision |
|---|---|
| DEC-M08-01 | CLI entry remains `inferforge-bench` (argparse only; no second CLI framework). |
| DEC-M08-02 | Commands: `version`, `inspect`, `benchmark`, `report`, `compare`. **No** separate `validate` command (DEC-M01-24). |
| DEC-M08-03 | `benchmark` validates config via domain constructors/`BenchmarkConfig` before engine run; constructs workload via `create_workload_for_config`; runs `BenchmarkEngine`; optionally writes JSON/CSV via M07 APIs. |
| DEC-M08-04 | `inspect` lists workloads, backend capabilities (lazy resolve), and telemetry probe results for cpu/cuda device classes. Optional GPU deps are not imported at CLI module import time. |
| DEC-M08-05 | `report` loads/validates a JSON report and prints a human summary (or `--json` re-emit); optional `--csv`. |
| DEC-M08-06 | `compare` loads two reports and calls `compare_reports`; default refusal maps to exit 5; `--force` still lists every fingerprint difference. |
| DEC-M08-07 | Exit-code table (FR-20): `0` success; `1` benchmark status partial/failed; `2` usage/config; `3` capability unavailable/unsupported; `4` report validation/I/O; `5` incompatible compare; `6` internal; `130` interrupted. |
| DEC-M08-08 | Ordinary domain/input errors print concise messages on stderr without Python tracebacks. Unexpected exceptions print traceback and exit `6`. |
| DEC-M08-09 | Human summaries use `N/A` for missing numeric fields; underlying report nulls are unchanged. |

## Trade-offs

- Top-level invocation with no args prints help and exits `2` (explicit `version` / `--version` required for version-only).
- `inspect` may lazily load optional NVML adapter code when probing CUDA telemetry; import of `inference_bench.cli` itself remains free of torch/pynvml.
- CUDA hardware success paths are not claimed without real-GPU evidence.
