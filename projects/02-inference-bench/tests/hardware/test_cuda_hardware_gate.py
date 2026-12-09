"""Hardware-gated checks for InferenceBench (deselected by default).

Default suite uses ``-m 'not hardware'`` (see ``pyproject.toml``). Run explicitly:

    cd projects/02-inference-bench
    uv run pytest -m hardware tests/hardware -rA

Or produce Colab/GPU evidence via:

    python validation/m10_hardware_validation.py --output-dir evidence/m10

A skipped hardware test is **not** a pass and does **not** establish Colab T4 or
CUDA correctness. Owner review is required before any HARDWARE_VALIDATED claim.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.hardware

_WSL_NVIDIA_SMI = "/usr/lib/wsl/lib/nvidia-smi"
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_VALIDATION = _PROJECT_ROOT / "validation" / "m10_hardware_validation.py"


def _cuda_visible() -> tuple[bool, str]:
    """Best-effort local CUDA visibility probe (no torch import required)."""
    smi = shutil.which("nvidia-smi")
    if smi is None and Path(_WSL_NVIDIA_SMI).is_file():
        smi = _WSL_NVIDIA_SMI
    if smi is None:
        return False, "nvidia-smi not found on PATH (or WSL helper path)"
    try:
        proc = subprocess.run(
            [smi, "-L"],
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except OSError as exc:
        return False, f"nvidia-smi could not run: {exc}"
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip()
        return False, f"nvidia-smi -L exited {proc.returncode}: {detail}"
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        return False, "nvidia-smi -L produced no GPU lines"
    return True, f"{len(lines)} GPU line(s) from nvidia-smi"


def test_hardware_prerequisites_or_skip():
    """Skip with an explicit reason when CUDA hardware is unavailable."""
    available, reason = _cuda_visible()
    if not available:
        pytest.skip(f"CUDA hardware unavailable for InferenceBench hardware gate: {reason}")

    torch_spec = importlib.util.find_spec("torch")
    if torch_spec is None:
        pytest.skip("CUDA device visible via nvidia-smi, but optional PyTorch is not installed")

    import torch

    if not torch.cuda.is_available():
        pytest.skip("torch installed but torch.cuda.is_available() is False")


def test_m10_validation_script_on_real_gpu(tmp_path: Path):
    """Execute the M10 validation entry point when CUDA is truly available."""
    available, reason = _cuda_visible()
    if not available:
        pytest.skip(f"CUDA hardware unavailable: {reason}")
    torch_spec = importlib.util.find_spec("torch")
    if torch_spec is None:
        pytest.skip("PyTorch not installed")
    import torch

    if not torch.cuda.is_available():
        pytest.skip("torch.cuda.is_available() is False")

    assert _VALIDATION.is_file()
    out = tmp_path / "evidence-m10"
    proc = subprocess.run(
        [
            sys.executable,
            str(_VALIDATION),
            "--output-dir",
            str(out),
            "--matrix-size",
            "64",
            "--measurement-iterations",
            "4",
            "--skip-concurrency",
        ],
        cwd=str(_PROJECT_ROOT),
        text=True,
        capture_output=True,
        check=False,
        timeout=600,
    )
    summary_path = out / "validation" / "validation-summary.json"
    assert summary_path.is_file(), proc.stdout + proc.stderr
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert proc.returncode == 0, (proc.returncode, proc.stdout, proc.stderr, summary)
    assert summary["verdict"] in {"PASSED_PENDING_OWNER_REVIEW", "FAILED"}
    assert summary["verdict"] == "PASSED_PENDING_OWNER_REVIEW"
    cuda_report = out / "benchmarks" / "cuda-benchmark.json"
    assert cuda_report.is_file()
    document = json.loads(cuda_report.read_text(encoding="utf-8"))
    assert document["config"]["backend"] == "pytorch_cuda"
    assert not str(document["config"]["device"]).startswith("cpu")
