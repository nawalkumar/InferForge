# DEC-M07 — Reporting, schema, and comparison

**Status:** Implemented 2026-12-07; ready for owner review (not owner-accepted).

| ID | Decision |
|---|---|
| DEC-M07-01 | Canonical report format is JSON for schema family `inferforge.inference_bench.report` version **`1.0`**. M07 is the first exporter of the already-frozen M01 schema; calculation semantics are unchanged, so the schema version is **not** bumped. |
| DEC-M07-02 | Module split: `environment.py` (metadata capture), `reporting.py` (assemble/validate/serialize/CSV/atomic write), `comparison.py` (fingerprint diff + compare). Domain models remain in `domain.py` (`BenchmarkReport`, fingerprint helpers). |
| DEC-M07-03 | Runtime validation is pure-Python structural checking (empty runtime deps). Packaged JSON Schema under `inference_bench.schemas` is used by tests via `jsonschema` (test-only dependency). |
| DEC-M07-04 | Serialization is deterministic: `json.dumps(..., sort_keys=True, allow_nan=False)`; enums as stable `.value` strings; datetimes as UTC ISO-8601 with `Z`; missing metrics remain JSON `null`. |
| DEC-M07-05 | CSV export modes: `summary` (one row per report) and `samples` (one row per latency sample). JSON remains full-fidelity. |
| DEC-M07-06 | Writes use temp-file + `os.replace` atomic replace (FR-21). |
| DEC-M07-07 | Compatibility fingerprint uses methodology §10 fields via `build_compatibility_fingerprint`, with JSON-normalized `workload_parameters` / `input_shape` (`normalize_json_value`). Operational `config.metadata` is excluded. |
| DEC-M07-08 | Default `compare_reports` **refuses** incompatible fingerprints by raising `IncompatibleReportsError` with field-level diffs (DEC-M01-22). No metric deltas on refusal. |
| DEC-M07-09 | `force=True` is the sole exception (FR-23): comparison proceeds, still lists every fingerprint difference, sets `forced=True`, and warns that configurations are not equivalent. |
| DEC-M07-10 | Unsupported `schema_name` / `schema_version` values are rejected; there is no silent migration path for schema 1.0. |
| DEC-M07-11 | CLI report/compare commands remain M08. M07 exposes library APIs only. |

## Trade-offs

- Atomic write cannot guarantee durability on every filesystem; best-effort `fsync` + replace.
- Force-compare still computes metric deltas for inspection; callers must not treat them as equivalent-config claims.
- Environment GPU/framework fields are caller-injected or null; M07 does not eagerly probe CUDA/NVML.
