# DEC-M06 — Concurrent execution, timeout, and cancellation

**Status:** Corrected 2026-12-07 (M06-CORRECTION); ready for owner review (not owner-accepted).

| ID | Decision |
|---|---|
| DEC-M06-01 | Concurrency uses `concurrent.futures.ThreadPoolExecutor` with `max_workers=concurrency`. Stdlib-only; compatible with sync `Workload.invoke()`. |
| DEC-M06-02 | `concurrency=1` keeps the existing sequential measurement path (M03 FakeClock regression). `concurrency>1` uses the concurrent scheduler. |
| DEC-M06-03 | `measurement_iterations` remains the total offered budget (not × concurrency). |
| DEC-M06-04 | Requests are offered into a pending queue at measurement-window open (`submitted_at_ns`). Workers pull when a slot is free (`started_at_ns`). `queue_wait_ms = started − submitted`. Latency percentiles use **execution** wall (`execution_wall_ms`). |
| DEC-M06-05 | Timeout is per-request from `submitted_at_ns` (includes queue wait). Pending past deadline → `timed_out` without start. Running past deadline → `timed_out`, cooperative cancel requested if available; **threads are not force-killed**. |
| DEC-M06-06 | Cancellation is cooperative via `CancelToken` + `contextvars`. The ContextVar is set **inside** the worker (`_invoke_with_token`), so `ThreadPoolExecutor` context propagation is not required. Confirmed cancel before start / cooperative `CancelledError` may account as `cancelled`; deadline expiry uses `timed_out`. Never claim force-interrupt of a running Python thread. |
| DEC-M06-07 | Late completion after a terminal timeout/cancel is ignored for accounting and samples (no double terminal). Outstanding futures are still awaited **before** `workload.cleanup()`. |
| DEC-M06-08 | **Measurement window** opens with the engine lifecycle. The window **closes** when every offered request has a terminal accounting decision (`completed` / `failed` / `timed_out` / `cancelled`), even if some timed-out workers are still running. Throughput uses `completed / measurement_window_seconds` over that window. **Post-window straggler waiting does not enlarge the window.** |
| DEC-M06-09 | Emit warning `concurrency_not_gpu_parallelism` when `concurrency > 1`. Host concurrency ≠ GPU kernel parallelism. |
| DEC-M06-10 | Telemetry remains the M05 synchronous collector (tick from the scheduler thread during the active measurement loop only). No background telemetry threads. Interval guarantees during long invokes remain an M05 limitation. |
| DEC-M06-11 | Workloads used with `concurrency>1` **must** set `supports_concurrent_invokes=True` and ensure concurrent `invoke`/`synchronize` safety. The engine rejects `concurrency>1` otherwise. Built-in synthetic CPU/CUDA matmul declare support for concurrent host submits; that does **not** claim GPU parallelism. M06 does not silently install an undocumented global lock or fake concurrency via serialization. |
| DEC-M06-12 | **Post-window shutdown policy:** after window close, wait for outstanding worker futures before cleanup. Optional `straggler_grace_seconds` (default: `timeout_seconds` if set, else `30s`) only controls when warning `concurrency_unbounded_straggler_wait` is emitted. **The wait remains unbounded** if a worker never returns. Python cannot safely force-stop an arbitrary thread; abandoning workers would make shared workload/backend cleanup unsafe. Therefore M06 does **not** claim bounded `run()` return under permanently blocked workloads. |

## Lifecycle (concurrent path)

1. Offer all `measurement_iterations` requests at window open (`submitted_at_ns`).
2. Dispatch up to `concurrency` workers; expire pending/running per DEC-M06-05.
3. When every offered request has a terminal → stamp `window_close_ns` (DEC-M06-08).
4. Stop active scheduling / telemetry ticks for the measurement phase.
5. Await stragglers (DEC-M06-12); late results do not mutate accounting (DEC-M06-07).
6. `executor.shutdown(wait=True)`; then engine `finally` runs telemetry close + `workload.cleanup()`.

## Remaining limitations

- Permanently blocked non-cooperative workers can hang `BenchmarkEngine.run()` indefinitely.
- No process isolation; no force-kill; `Future.cancel()` is not used as a false interrupt claim.
- CUDA concurrent host submits are opt-in via `supports_concurrent_invokes` but GPU overlap is unproven.
- M05 NVML ordinal mapping / sync telemetry interval misses unchanged.
