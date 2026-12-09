# DEC-M03 — Benchmark engine decisions

**Status:** Accepted for M03 (2026-12-07)

| ID | Decision |
|---|---|
| DEC-M03-01 | M03 runs **sequential host-wall** benchmarks only (`concurrency` must be 1; `timing_method` must be `host_wall`). Other values are rejected with `ConfigurationError` before measurement. |
| DEC-M03-02 | Statistics: `statistics.quantiles(..., n=100, method="inclusive")` indices 49/94/98; `statistics.pstdev`; single-sample short-circuit; mandatory §4.5 warning codes. |
| DEC-M03-03 | Throughput = completed requests/items ÷ measurement-window seconds (window open→close). Never `1/mean_latency`. |
| DEC-M03-04 | Configured `timeout_seconds` is a **post-completion deadline check** from `submitted_at_ns`. Exceeding it classifies the request as `timed_out` and discards its latency sample. M03 does **not** interrupt or cancel an in-flight `invoke()`. |
| DEC-M03-05 | Engine never mutates caller-owned nested mappings (`metadata` / `parameters`); it reads them without writing. |
| DEC-M03-06 | Non-finite or negative measured durations are terminal `failed` outcomes, not completed samples, and never become zeros. |
