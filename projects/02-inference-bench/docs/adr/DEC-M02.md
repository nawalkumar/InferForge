# DEC-M02 — Package architecture decisions

**Status:** Accepted for M02 (2026-12-07)  
**Context:** M01 requirements/methodology accepted; implement package contracts only.

| ID | Decision |
|---|---|
| DEC-M02-01 | Distribution name `02-inference-bench`; import package `inference_bench`; CLI entry `inferforge-bench`. |
| DEC-M02-02 | Flat modular `src/inference_bench/` layout for M02 (`domain.py`, `protocols.py`, `errors.py`, `cli.py`). Further splits only when a milestone needs them. |
| DEC-M02-03 | Runtime `dependencies = []`. Optional torch/NVML/TensorRT stay undeclared and must not be imported by domain/core modules. |
| DEC-M02-04 | Domain models use frozen, slotted, keyword-only dataclasses and lowercase `StrEnum` values. |
| DEC-M02-05 | No Project 01 import or `inferforge-gpu` subprocess dependency. |
| DEC-M02-06 | No TensorRT module or support stub in M02. |
| DEC-M02-07 | Report schema family `inferforge.inference_bench.report` version `1.0`; percentile/stddev identity strings match methodology. |
| DEC-M02-08 | Branch coverage gate `fail_under = 92` for the package when coverage is run. |
| DEC-M02-09 | CLI in M02 is version-only; full commands deferred to M08 (DEC-M01-24). |
| DEC-M02-10 | Shared root change limited to adding `inference_bench` to Ruff `known-first-party` and a reviewed `uv.lock` member registration without moving existing versions. |
