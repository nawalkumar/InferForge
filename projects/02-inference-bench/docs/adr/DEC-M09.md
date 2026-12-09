# DEC-M09 — Quality gates and automated validation

**Status:** Implemented 2026-12-08; ready for owner review (not owner-accepted).

| ID | Decision |
|---|---|
| DEC-M09-01 | Project 02 quality workflow is orchestrated by `scripts/run_quality_gates.py` (member-local). It reuses existing repo tools; it does not add CI, mypy/pyright, pre-commit, or new linters. |
| DEC-M09-02 | Default gates (fail-fast, non-zero on failure): `uv lock --check`; `scripts/check_dependencies.py --graph`; `ruff check` + `ruff format --check` on Project 02 `src`/`tests`/`scripts`; member `pytest` with branch coverage (`fail_under = 92`); wheel build packaging checks; isolated CPU-only install/import/CLI smoke. |
| DEC-M09-03 | Type checking is **not** added. Project 01 left OQ-08 open; no mypy/pyright is configured in this repository. M09 preserves that decision. |
| DEC-M09-04 | No GitHub Actions (or other CI) workflow is invented. The repository has none; M00/TRACKER forbid inventing CI. Local commands are the authoritative gate. |
| DEC-M09-05 | Hardware tests live under `tests/hardware/`, marked `hardware`, deselected by default via `addopts = "-m 'not hardware'"`. Skips use explicit reasons. Presence of local CUDA does **not** claim Colab T4 / M10 validation. |
| DEC-M09-06 | Root `scripts/verify_isolated_install.py` remains package-only (`kind == "package"`). Project 02 CPU isolation is implemented inside the M09 gate script (temporary venv outside the repo; empty runtime deps; no torch/pynvml). |
| DEC-M09-07 | `--with-regressions` optionally runs root `scripts/tests` and Project 01 `pytest -m 'not hardware'`. Project 01 source/tests/config remain untouched. |
| DEC-M09-08 | Branch coverage threshold stays **92%** (`[tool.coverage.report] fail_under = 92`). No new coverage exclusions. |
| DEC-M09-09 | Quality gates must not rewrite tracked sources, delete evidence, publish wheels, or require physical GPU hardware for the default CPU workflow. |

## Trade-offs

- Isolated install verifies import/CLI/smoke after wheel install; it does not re-run the full pytest suite inside the temp venv (workspace pytest + coverage remains the test gate).
- CI remains absent by design; owners may add a provider later without changing gate semantics if they call the same script.
- The hardware stub always avoids claiming M10 evidence even when a GPU is visible.
