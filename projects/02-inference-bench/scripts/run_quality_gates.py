#!/usr/bin/env python3
"""Project 02 quality gates (M09).

Orchestrates the repository-standard checks for InferenceBench without inventing
CI, type checkers, or extra tooling. Fail-fast by default; each gate prints a
clear PASS/FAIL line and returns a non-zero process exit status on failure.

Usage (from repository root or this project directory):

    uv run python projects/02-inference-bench/scripts/run_quality_gates.py
    uv run python projects/02-inference-bench/scripts/run_quality_gates.py --with-regressions
    uv run python projects/02-inference-bench/scripts/run_quality_gates.py --skip-isolated

Gates (default):
  1. uv lock --check
  2. scripts/check_dependencies.py
  3. ruff check (Project 02 src/tests/scripts)
  4. ruff format --check
  5. pytest + branch coverage (fail_under=92, hardware deselected)
  6. wheel build + packaged schema/entry-point check
  7. isolated CPU-only install, import, and CLI smoke (no torch/pynvml)

Optional:
  --with-regressions  also run root scripts/tests and Project 01 non-hardware tests
  --skip-isolated     skip the temporary venv install/CLI smoke gate
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[1]
REPO_ROOT = SCRIPT_PATH.parents[3]
SCHEMA_NAME = "inferforge.inference_bench.report-1.0.json"
DIST_NAME = "02-inference-bench"
IMPORT_PACKAGE = "inference_bench"
CLI_NAME = "inferforge-bench"


@dataclass(frozen=True)
class GateResult:
    name: str
    ok: bool
    detail: str


def _clean_env() -> dict[str, str]:
    env = dict(os.environ)
    for var in ("PYTHONPATH", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT", "PYTHONHOME"):
        env.pop(var, None)
    return env


def _run(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    print("$ " + " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        check=check,
        text=True,
        capture_output=False,
    )


def _uv() -> str:
    uv = shutil.which("uv")
    if uv is None:
        raise SystemExit("error: 'uv' is required (https://docs.astral.sh/uv/)")
    return uv


def gate_lock(uv: str) -> GateResult:
    try:
        _run([uv, "lock", "--check"], cwd=REPO_ROOT)
    except subprocess.CalledProcessError as exc:
        return GateResult("uv lock --check", False, f"exit {exc.returncode}")
    return GateResult("uv lock --check", True, "lockfile consistent")


def gate_dependencies(uv: str) -> GateResult:
    script = REPO_ROOT / "scripts" / "check_dependencies.py"
    try:
        _run([uv, "run", "python", str(script), "--graph"], cwd=REPO_ROOT)
    except subprocess.CalledProcessError as exc:
        return GateResult("check_dependencies", False, f"exit {exc.returncode}")
    return GateResult("check_dependencies", True, "workspace graph valid")


def _p02_paths() -> list[str]:
    paths = [
        str(PROJECT_ROOT / "src"),
        str(PROJECT_ROOT / "tests"),
        str(PROJECT_ROOT / "scripts"),
    ]
    validation = PROJECT_ROOT / "validation"
    if validation.is_dir():
        paths.append(str(validation))
    return paths


def gate_ruff_check(uv: str) -> GateResult:
    try:
        _run([uv, "run", "ruff", "check", *_p02_paths()], cwd=REPO_ROOT)
    except subprocess.CalledProcessError as exc:
        return GateResult("ruff check", False, f"exit {exc.returncode}")
    return GateResult("ruff check", True, "clean")


def gate_ruff_format(uv: str) -> GateResult:
    try:
        _run([uv, "run", "ruff", "format", "--check", *_p02_paths()], cwd=REPO_ROOT)
    except subprocess.CalledProcessError as exc:
        return GateResult("ruff format --check", False, f"exit {exc.returncode}")
    return GateResult("ruff format --check", True, "clean")


def gate_pytest_coverage(uv: str) -> GateResult:
    cmd = [
        uv,
        "run",
        "pytest",
        "-q",
        "--cov=inference_bench",
        "--cov-branch",
        "--cov-report=term-missing:skip-covered",
    ]
    try:
        _run(cmd, cwd=PROJECT_ROOT)
    except subprocess.CalledProcessError as exc:
        return GateResult("pytest + branch coverage", False, f"exit {exc.returncode}")
    return GateResult(
        "pytest + branch coverage",
        True,
        "passed (hardware deselected by addopts; fail_under=92)",
    )


def gate_wheel_packaging(uv: str) -> GateResult:
    with tempfile.TemporaryDirectory(prefix="inferforge-p02-wheel-") as tmp:
        out = Path(tmp)
        try:
            _run(
                [uv, "build", "--wheel", "--out-dir", str(out), str(PROJECT_ROOT)],
                cwd=REPO_ROOT,
                env=_clean_env(),
            )
        except subprocess.CalledProcessError as exc:
            return GateResult("wheel build", False, f"exit {exc.returncode}")

        wheels = list(out.glob("*.whl"))
        if len(wheels) != 1:
            return GateResult("wheel build", False, f"expected 1 wheel, found {len(wheels)}")
        wheel = wheels[0]
        with zipfile.ZipFile(wheel) as zf:
            names = zf.namelist()
        schema_path = f"{IMPORT_PACKAGE}/schemas/{SCHEMA_NAME}"
        if schema_path not in names:
            return GateResult("wheel packaging", False, f"missing {schema_path}")
        if f"{IMPORT_PACKAGE}/cli.py" not in names:
            return GateResult("wheel packaging", False, "missing cli.py")
        if f"{IMPORT_PACKAGE}/py.typed" not in names:
            return GateResult("wheel packaging", False, "missing py.typed")
        # Metadata / entry point
        meta_names = [n for n in names if n.endswith(".dist-info/METADATA")]
        entry_names = [n for n in names if n.endswith(".dist-info/entry_points.txt")]
        if not meta_names:
            return GateResult("wheel packaging", False, "missing METADATA")
        if not entry_names:
            return GateResult("wheel packaging", False, "missing entry_points.txt")
        with zipfile.ZipFile(wheel) as zf:
            entry = zf.read(entry_names[0]).decode("utf-8")
            meta = zf.read(meta_names[0]).decode("utf-8")
        if CLI_NAME not in entry or f"{IMPORT_PACKAGE}.cli:main" not in entry:
            return GateResult("wheel packaging", False, "entry point missing")
        if DIST_NAME not in meta and "02_inference_bench" not in meta:
            return GateResult("wheel packaging", False, "distribution name missing from METADATA")
        return GateResult(
            "wheel packaging",
            True,
            f"{wheel.name}; schema+entry-point present ({len(names)} files)",
        )


def gate_isolated_cpu(uv: str, python: str | None) -> GateResult:
    """CPU-only install outside the repo; prove imports/CLI without torch/pynvml."""
    env = _clean_env()
    workdir = Path(tempfile.mkdtemp(prefix="inferforge-isolated-m09-", dir="/tmp"))
    if workdir.resolve().is_relative_to(REPO_ROOT.resolve()):
        return GateResult("isolated CPU install", False, "temp dir must be outside repository")

    try:
        wheels_dir = workdir / "wheels"
        wheels_dir.mkdir()
        _run(
            [uv, "build", "--wheel", "--out-dir", str(wheels_dir), str(PROJECT_ROOT)],
            cwd=REPO_ROOT,
            env=env,
        )
        wheels = sorted(wheels_dir.glob("*.whl"))
        if not wheels:
            return GateResult("isolated CPU install", False, "no wheel produced")

        venv = workdir / "venv"
        py = python or sys.executable
        _run([uv, "venv", str(venv), "--python", py], cwd=workdir, env=env)
        venv_python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        _run(
            [uv, "pip", "install", "--python", str(venv_python), str(wheels[0])],
            cwd=workdir,
            env=env,
        )

        probe = r"""
import importlib
import pathlib
import sys

forbidden = {"torch", "tensorrt", "pynvml", "gpu_system_inspector"}
loaded_before = forbidden & set(sys.modules)
assert not loaded_before, f"preloaded: {sorted(loaded_before)}"

modules = [
    "inference_bench",
    "inference_bench.engine",
    "inference_bench.cli",
    "inference_bench.reporting",
    "inference_bench.comparison",
    "inference_bench.backends",
    "inference_bench.workloads",
    "inference_bench.concurrency",
    "inference_bench.telemetry",
    "inference_bench.environment",
]
for name in modules:
    importlib.import_module(name)

loaded_after = forbidden & set(sys.modules)
assert not loaded_after, f"eager optional import: {sorted(loaded_after)}"

root = pathlib.Path(importlib.import_module("inference_bench").__file__).resolve().parent
assert "/site-packages/" in str(root).replace("\\", "/") or "site-packages" in str(root), root
schema = root / "schemas" / "inferforge.inference_bench.report-1.0.json"
assert schema.is_file(), schema
print("ISOLATED_IMPORT_OK", sys.version.split()[0], root)
"""
        _run([str(venv_python), "-c", probe], cwd=workdir, env=env)

        cli = venv / ("Scripts" if os.name == "nt" else "bin") / CLI_NAME
        if not cli.exists():
            return GateResult("isolated CPU install", False, f"missing console script {cli}")
        for args in (
            ["--help"],
            ["version"],
            ["inspect", "--json"],
        ):
            _run([str(cli), *args], cwd=workdir, env=env)

        # Invalid args must be non-zero
        bad = subprocess.run(
            [str(cli), "benchmark", "--backend", "not-a-backend", "--device", "cpu"],
            cwd=str(workdir),
            env=env,
            text=True,
            capture_output=True,
        )
        if bad.returncode == 0:
            return GateResult("isolated CPU install", False, "invalid backend exited 0")

        # Cheap CPU smoke benchmark
        out_json = workdir / "smoke.json"
        _run(
            [
                str(cli),
                "benchmark",
                "--workload",
                "synthetic-matmul",
                "--backend",
                "cpu",
                "--device",
                "cpu",
                "--warmup-iterations",
                "0",
                "--measurement-iterations",
                "2",
                "--matrix-size",
                "8",
                "--output",
                str(out_json),
            ],
            cwd=workdir,
            env=env,
        )
        _run([str(cli), "report", str(out_json)], cwd=workdir, env=env)

        # Still no optional GPU modules
        _run(
            [
                str(venv_python),
                "-c",
                "import sys; bad={'torch','pynvml'}&set(sys.modules); "
                "assert not bad, bad; print('STILL_CPU_ONLY')",
            ],
            cwd=workdir,
            env=env,
        )
        return GateResult(
            "isolated CPU install",
            True,
            f"{workdir} python={py}; import+CLI+smoke OK; no torch/pynvml",
        )
    except subprocess.CalledProcessError as exc:
        return GateResult(
            "isolated CPU install",
            False,
            f"exit {exc.returncode}; workdir={workdir}",
        )
    except Exception as exc:  # noqa: BLE001 — surface unexpected probe failures clearly
        return GateResult(
            "isolated CPU install",
            False,
            f"{type(exc).__name__}: {exc}; workdir={workdir}",
        )


def gate_root_tests(uv: str) -> GateResult:
    try:
        _run([uv, "run", "pytest", "-q"], cwd=REPO_ROOT)
    except subprocess.CalledProcessError as exc:
        return GateResult("root scripts/tests", False, f"exit {exc.returncode}")
    return GateResult("root scripts/tests", True, "passed")


def gate_project01_tests(uv: str) -> GateResult:
    p01 = REPO_ROOT / "projects" / "01-gpu-system-inspector"
    try:
        _run([uv, "run", "pytest", "-q", "-m", "not hardware"], cwd=p01)
    except subprocess.CalledProcessError as exc:
        return GateResult("project 01 non-hardware", False, f"exit {exc.returncode}")
    return GateResult("project 01 non-hardware", True, "passed (hardware deselected)")


def _print_summary(results: list[GateResult]) -> int:
    print()
    print("=== Project 02 quality gates (M09) ===")
    failed = 0
    for result in results:
        status = "PASS" if result.ok else "FAIL"
        print(f"[{status}] {result.name}: {result.detail}")
        if not result.ok:
            failed += 1
    print(f"=== {len(results) - failed}/{len(results)} gates passed ===")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-isolated",
        action="store_true",
        help="Skip temporary CPU-only venv install/CLI smoke",
    )
    parser.add_argument(
        "--with-regressions",
        action="store_true",
        help="Also run root scripts/tests and Project 01 non-hardware pytest",
    )
    parser.add_argument(
        "--python",
        default=None,
        help="Interpreter for isolated venv (default: current sys.executable)",
    )
    parser.add_argument(
        "--continue-on-fail",
        action="store_true",
        help="Run remaining gates after a failure (still exits non-zero)",
    )
    args = parser.parse_args(argv)

    if not (REPO_ROOT / "pyproject.toml").is_file():
        print(f"error: expected repository root at {REPO_ROOT}", file=sys.stderr)
        return 2
    if not (PROJECT_ROOT / "pyproject.toml").is_file():
        print(f"error: expected Project 02 at {PROJECT_ROOT}", file=sys.stderr)
        return 2

    uv = _uv()
    results: list[GateResult] = []

    def run_gate(fn, *a, **kw) -> bool:
        result = fn(*a, **kw)
        results.append(result)
        print(f"--> {'PASS' if result.ok else 'FAIL'}: {result.name} ({result.detail})", flush=True)
        if not result.ok and not args.continue_on_fail:
            return False
        return True

    steps = [
        lambda: run_gate(gate_lock, uv),
        lambda: run_gate(gate_dependencies, uv),
        lambda: run_gate(gate_ruff_check, uv),
        lambda: run_gate(gate_ruff_format, uv),
        lambda: run_gate(gate_pytest_coverage, uv),
        lambda: run_gate(gate_wheel_packaging, uv),
    ]
    if not args.skip_isolated:
        steps.append(lambda: run_gate(gate_isolated_cpu, uv, args.python))
    if args.with_regressions:
        steps.append(lambda: run_gate(gate_root_tests, uv))
        steps.append(lambda: run_gate(gate_project01_tests, uv))

    for step in steps:
        if not step():
            break

    return _print_summary(results)


if __name__ == "__main__":
    raise SystemExit(main())
