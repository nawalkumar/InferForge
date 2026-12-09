"""CPU-only checks for the M10 validation entry point (no GPU required)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = PROJECT_ROOT / "validation" / "m10_hardware_validation.py"


def test_m10_validation_script_help():
    assert SCRIPT.is_file()
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        cwd=str(PROJECT_ROOT),
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--allow-missing-gpu" in proc.stdout
    assert "--output-dir" in proc.stdout


def test_m10_validation_dry_run_without_gpu(tmp_path: Path):
    out = tmp_path / "m10-dry"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--output-dir",
            str(out),
            "--allow-missing-gpu",
        ],
        cwd=str(PROJECT_ROOT),
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    summary = json.loads((out / "validation" / "validation-summary.json").read_text())
    assert summary["verdict"] == "BLOCKED_HARDWARE_EVIDENCE_PENDING"
    assert (out / "environment" / "environment.json").is_file()
    assert (out / "SHA256SUMS.txt").is_file()


def test_telemetry_sampling_contract_documented():
    """Configured interval is disclosed; continuous cadence is not claimed (DEC-M05-03)."""
    from inference_bench.telemetry import DEFAULT_TELEMETRY_INTERVAL_MS, TelemetryCollector

    assert DEFAULT_TELEMETRY_INTERVAL_MS == 100
    assert "Interval-gated" in (TelemetryCollector.__doc__ or "")
