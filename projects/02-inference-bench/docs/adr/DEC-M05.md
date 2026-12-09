# DEC-M05 — GPU telemetry decisions

**Status:** Accepted for M05 (2026-12-07)

| ID | Decision |
|---|---|
| DEC-M05-01 | Telemetry samples only during the **measurement window** (not warmup/prepare), matching methodology §8.3. |
| DEC-M05-02 | Default `telemetry_interval_ms` when enabled and omitted is **100**. The effective interval is disclosed on `BenchmarkResult.telemetry_interval_ms`. |
| DEC-M05-03 | Sampling is **synchronous** and interval-gated inside the sequential engine (tick after each measured request + sample at window open/close). No background threads (avoids M06). Overhead is disclosed, not subtracted from latency. |
| DEC-M05-04 | CPU devices use an unavailable/unsupported provider (`cpu_device_no_gpu_telemetry`); NVML is never claimed. |
| DEC-M05-05 | NVML provider is optional, loaded via `importlib` (`pynvml`). Missing bindings/driver/init → unavailable with reason; never mandatory. |
| DEC-M05-06 | Monitored NVML index must match the requested `cuda` / `cuda:N` device. No silent GPU 0 substitution. |
| DEC-M05-07 | Per-metric nulls remain independent; sample-level `availability` covers provider-wide failures. Missing metrics are never encoded as numeric zero. |
| DEC-M05-08 | Telemetry failures emit warnings and never discard completed latency/throughput samples. |
| DEC-M05-09 | Optional `device_name` / `device_uuid` on `TelemetrySample` for GPU identity when the provider returns them. |
