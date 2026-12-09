"""M09 quality-gate scaffolding checks (CPU-only; no network)."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
HARDWARE_DIR = PROJECT_ROOT / "tests" / "hardware"
GATE_SCRIPT = PROJECT_ROOT / "scripts" / "run_quality_gates.py"


def test_hardware_directory_has_marked_tests():
    files = sorted(HARDWARE_DIR.glob("test_*.py"))
    assert files, "expected at least one tests/hardware/test_*.py file"
    marked = 0
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        text = path.read_text(encoding="utf-8")
        assert "pytest.mark.hardware" in text or "mark.hardware" in text
        marked += 1
        assert isinstance(tree, ast.Module)
    assert marked >= 1


def test_default_pytest_deselects_hardware():
    """Collect-only under project addopts must deselect hardware tests."""
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            str(PROJECT_ROOT / "tests"),
        ],
        cwd=str(PROJECT_ROOT),
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    combined = (proc.stdout + proc.stderr).lower()
    assert "deselected" in combined


def test_quality_gate_script_help():
    assert GATE_SCRIPT.is_file()
    proc = subprocess.run(
        [sys.executable, str(GATE_SCRIPT), "--help"],
        cwd=str(PROJECT_ROOT),
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Project 02 quality gates" in proc.stdout or "quality gates" in proc.stdout.lower()
    assert "--with-regressions" in proc.stdout
    assert "--skip-isolated" in proc.stdout


def test_packaged_schema_resource_exists():
    from inference_bench.reporting import load_schema_document

    schema = load_schema_document()
    assert schema["$id"].endswith("inferforge.inference_bench.report-1.0.json")
    assert "properties" in schema
    assert "schema_name" in schema["required"]
