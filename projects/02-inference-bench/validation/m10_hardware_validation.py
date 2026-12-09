#!/usr/bin/env python3
"""M10 hardware validation entry point for InferenceBench.

Runs on a machine with a real NVIDIA GPU (target: Google Colab Tesla T4).
Produces evidence under ``evidence/m10/`` and a machine-readable summary.

Exit codes:
  0  required hardware scenarios passed
  2  usage / configuration error
  3  hardware prerequisites missing (GPU / CUDA / requested capability)
  4  report validation / I/O failure
  5  one or more required hardware scenarios failed
  6  unexpected internal error

This script never silently falls back to CPU when CUDA was requested.
Missing GPU is reported as a prerequisite failure (or explicit skip when
``--allow-missing-gpu`` is set for dry documentation runs), never as success.

Usage (Colab or GPU host), from the InferForge repo root or Project 02 tree:

    python projects/02-inference-bench/validation/m10_hardware_validation.py \\
        --output-dir projects/02-inference-bench/evidence/m10

    # Documentation / CI-less prep on a CPU-only machine:
    python .../m10_hardware_validation.py --allow-missing-gpu --output-dir /tmp/m10-dry
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import traceback
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class ScenarioResult:
    name: str
    status: str  # pass | fail | skip | pending
    detail: str
    artifacts: list[str] = field(default_factory=list)


@dataclass
class ValidationSummary:
    milestone: str = "M10"
    created_at_utc: str = ""
    verdict: str = "PENDING"
    environment_label: str = "unknown"
    scenarios: list[ScenarioResult] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "milestone": self.milestone,
            "created_at_utc": self.created_at_utc,
            "verdict": self.verdict,
            "environment_label": self.environment_label,
            "scenarios": [asdict(s) for s in self.scenarios],
            "notes": list(self.notes),
        }


def _run_cmd(cmd: list[str], *, timeout: int = 120) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except FileNotFoundError as exc:
        return 127, "", str(exc)
    except subprocess.TimeoutExpired as exc:
        return 124, exc.stdout or "", f"timeout after {timeout}s"


def collect_environment(out_dir: Path) -> dict[str, Any]:
    env_dir = out_dir / "environment"
    env_dir.mkdir(parents=True, exist_ok=True)

    info: dict[str, Any] = {
        "captured_at_utc": _utc_now(),
        "platform": platform.platform(),
        "python_version": sys.version,
        "executable": sys.executable,
        "cwd": str(Path.cwd()),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "colab": Path("/content").is_dir(),
    }

    smi = shutil.which("nvidia-smi") or (
        "/usr/lib/wsl/lib/nvidia-smi" if Path("/usr/lib/wsl/lib/nvidia-smi").is_file() else None
    )
    if smi:
        code, stdout, stderr = _run_cmd([smi])
        _write_text(env_dir / "nvidia-smi.txt", stdout + (("\n" + stderr) if stderr else ""))
        info["nvidia_smi_path"] = smi
        info["nvidia_smi_exit"] = code
        code_l, stdout_l, _ = _run_cmd([smi, "-L"])
        info["nvidia_smi_L"] = stdout_l.strip().splitlines() if code_l == 0 else []
    else:
        _write_text(env_dir / "nvidia-smi.txt", "nvidia-smi not found\n")
        info["nvidia_smi_path"] = None
        info["nvidia_smi_exit"] = None
        info["nvidia_smi_L"] = []

    packages: dict[str, str | None] = {}
    for name in ("torch", "pynvml", "nvidia_ml_py", "inference_bench"):
        try:
            mod = __import__(name if name != "nvidia_ml_py" else "pynvml")
            packages[name] = getattr(mod, "__version__", "unknown")
        except Exception:
            packages[name] = None
    info["packages"] = packages
    _write_text(
        env_dir / "package-versions.txt",
        "\n".join(f"{k}={v}" for k, v in sorted(packages.items())) + "\n",
    )

    torch_info: dict[str, Any] = {"available": False}
    try:
        import torch

        torch_info = {
            "available": True,
            "version": torch.__version__,
            "cuda_is_available": bool(torch.cuda.is_available()),
            "cuda_device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
            "cuda_runtime_version": getattr(torch.version, "cuda", None),
            "cudnn_version": (
                int(torch.backends.cudnn.version())
                if torch.cuda.is_available() and torch.backends.cudnn.is_available()
                else None
            ),
            "devices": [],
        }
        if torch.cuda.is_available():
            for index in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(index)
                torch_info["devices"].append(
                    {
                        "index": index,
                        "name": torch.cuda.get_device_name(index),
                        "total_memory_bytes": int(props.total_memory),
                        "major": int(props.major),
                        "minor": int(props.minor),
                        "uuid": str(getattr(props, "uuid", None)),
                    }
                )
    except Exception as exc:  # noqa: BLE001
        torch_info = {"available": False, "error": f"{type(exc).__name__}: {exc}"}
    info["torch"] = torch_info

    nvml_info: dict[str, Any] = {"available": False}
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            count = int(pynvml.nvmlDeviceGetCount())
            devices = []
            for index in range(count):
                handle = pynvml.nvmlDeviceGetHandleByIndex(index)
                name = pynvml.nvmlDeviceGetName(handle)
                if isinstance(name, bytes):
                    name = name.decode("utf-8", errors="replace")
                uuid = pynvml.nvmlDeviceGetUUID(handle)
                if isinstance(uuid, bytes):
                    uuid = uuid.decode("utf-8", errors="replace")
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                devices.append(
                    {
                        "index": index,
                        "name": name,
                        "uuid": uuid,
                        "memory_total_bytes": int(mem.total),
                        "memory_used_bytes": int(mem.used),
                    }
                )
            nvml_info = {
                "available": True,
                "version": getattr(pynvml, "__version__", "unknown"),
                "device_count": count,
                "devices": devices,
            }
        finally:
            pynvml.nvmlShutdown()
    except Exception as exc:  # noqa: BLE001
        nvml_info = {"available": False, "error": f"{type(exc).__name__}: {exc}"}
    info["nvml"] = nvml_info

    # Identity correlation preview (logical cuda:0).
    correlation: dict[str, Any] = {"attempted": False}
    try:
        from inference_bench.device_identity import lookup_torch_cuda_uuid, resolve_nvml_device
        from inference_bench.nvml_telemetry import NvmlTelemetryProvider

        if nvml_info.get("available"):
            provider = NvmlTelemetryProvider()
            nvml = provider._ensure_nvml()  # noqa: SLF001 — validation probe only
            resolution = resolve_nvml_device(
                logical_index=0,
                nvml=nvml,
                read_uuid=lambda module, handle: provider._read_uuid(module, handle),  # noqa: SLF001
                cuda_uuid_lookup=lookup_torch_cuda_uuid,
            )
            correlation = {
                "attempted": True,
                "ok": resolution.ok,
                "method": resolution.method,
                "reason": resolution.reason,
                "nvml_index": resolution.nvml_index,
                "cuda_uuid": resolution.cuda_uuid,
                "nvml_uuid": resolution.nvml_uuid,
            }
            provider.close()
    except Exception as exc:  # noqa: BLE001
        correlation = {"attempted": True, "ok": False, "error": f"{type(exc).__name__}: {exc}"}
    info["cuda_nvml_correlation_cuda0"] = correlation

    _write_json(env_dir / "environment.json", info)
    return info


def _cli() -> list[str]:
    return [sys.executable, "-m", "inference_bench"]


def scenario_inspect(out_dir: Path) -> ScenarioResult:
    code, stdout, stderr = _run_cmd([*_cli(), "inspect"])
    path = out_dir / "capability" / "inspect-output.txt"
    _write_text(path, stdout + (("\nSTDERR:\n" + stderr) if stderr else ""))
    code_j, stdout_j, stderr_j = _run_cmd([*_cli(), "inspect", "--json"])
    path_j = out_dir / "capability" / "inspect.json"
    if code_j == 0:
        _write_text(path_j, stdout_j)
    else:
        _write_text(path_j, json.dumps({"error": stderr_j or stdout_j}, indent=2))
    if code != 0:
        return ScenarioResult("A_inspect", "fail", f"inspect exit {code}", [str(path)])
    return ScenarioResult("A_inspect", "pass", "inspect completed", [str(path), str(path_j)])


def scenario_cuda_benchmark(out_dir: Path, *, matrix_size: int, iterations: int) -> ScenarioResult:
    report = out_dir / "benchmarks" / "cuda-benchmark.json"
    csv_path = out_dir / "benchmarks" / "cuda-benchmark.csv"
    cmd = [
        *_cli(),
        "benchmark",
        "--workload",
        "synthetic-matmul",
        "--backend",
        "pytorch_cuda",
        "--device",
        "cuda:0",
        "--warmup-iterations",
        "2",
        "--measurement-iterations",
        str(iterations),
        "--concurrency",
        "1",
        "--matrix-size",
        str(matrix_size),
        "--telemetry",
        "--telemetry-interval-ms",
        "100",
        "--output",
        str(report),
        "--csv",
        str(csv_path),
        "--csv-mode",
        "summary",
    ]
    code, stdout, stderr = _run_cmd(cmd, timeout=600)
    log = out_dir / "benchmarks" / "cuda-benchmark.log"
    _write_text(log, f"$ {' '.join(cmd)}\nexit={code}\n{stdout}\n{stderr}")
    if code != 0:
        return ScenarioResult(
            "B_cuda_benchmark",
            "fail",
            f"CUDA benchmark exit {code}; stderr={stderr.strip()[:400]}",
            [str(log)],
        )
    if not report.is_file():
        return ScenarioResult("B_cuda_benchmark", "fail", "report missing", [str(log)])
    document = json.loads(report.read_text(encoding="utf-8"))
    if document.get("config", {}).get("backend") != "pytorch_cuda":
        return ScenarioResult(
            "B_cuda_benchmark", "fail", "backend not pytorch_cuda in report", [str(report)]
        )
    if str(document.get("config", {}).get("device", "")).startswith("cpu"):
        return ScenarioResult(
            "B_cuda_benchmark", "fail", "silent CPU fallback detected", [str(report)]
        )
    return ScenarioResult(
        "B_cuda_benchmark",
        "pass",
        (
            f"status={document.get('status')} "
            f"completed={document.get('accounting', {}).get('completed')}"
        ),
        [str(report), str(csv_path), str(log)],
    )


def scenario_cpu_benchmark(out_dir: Path, *, matrix_size: int, iterations: int) -> ScenarioResult:
    report = out_dir / "benchmarks" / "cpu-benchmark.json"
    cmd = [
        *_cli(),
        "benchmark",
        "--workload",
        "synthetic-matmul",
        "--backend",
        "cpu",
        "--device",
        "cpu",
        "--warmup-iterations",
        "1",
        "--measurement-iterations",
        str(iterations),
        "--matrix-size",
        str(matrix_size),
        "--output",
        str(report),
    ]
    code, stdout, stderr = _run_cmd(cmd, timeout=300)
    log = out_dir / "benchmarks" / "cpu-benchmark.log"
    _write_text(log, f"$ {' '.join(cmd)}\nexit={code}\n{stdout}\n{stderr}")
    if code != 0 or not report.is_file():
        return ScenarioResult("D_cpu_benchmark", "fail", f"exit {code}", [str(log)])
    return ScenarioResult("D_cpu_benchmark", "pass", "cpu report written", [str(report), str(log)])


def scenario_concurrency(out_dir: Path, *, matrix_size: int) -> ScenarioResult:
    report = out_dir / "benchmarks" / "concurrency-benchmark.json"
    cmd = [
        *_cli(),
        "benchmark",
        "--workload",
        "synthetic-matmul",
        "--backend",
        "pytorch_cuda",
        "--device",
        "cuda:0",
        "--warmup-iterations",
        "1",
        "--measurement-iterations",
        "8",
        "--concurrency",
        "2",
        "--matrix-size",
        str(matrix_size),
        "--telemetry",
        "--output",
        str(report),
    ]
    code, stdout, stderr = _run_cmd(cmd, timeout=600)
    log = out_dir / "benchmarks" / "concurrency-benchmark.log"
    _write_text(log, f"$ {' '.join(cmd)}\nexit={code}\n{stdout}\n{stderr}")
    if code != 0 or not report.is_file():
        return ScenarioResult("E_concurrency", "fail", f"exit {code}", [str(log)])
    document = json.loads(report.read_text(encoding="utf-8"))
    accounting = document.get("accounting", {})
    detail = (
        f"concurrency={document.get('config', {}).get('concurrency')} "
        f"completed={accounting.get('completed')} "
        f"failed={accounting.get('failed')} "
        f"timed_out={accounting.get('timed_out')}"
    )
    return ScenarioResult("E_concurrency", "pass", detail, [str(report), str(log)])


def _extract_report_telemetry(
    document: dict[str, Any],
) -> tuple[list[dict[str, Any]] | None, int | None, str | None, str | None]:
    """Read nested report ``telemetry`` object (M07 schema), not flat engine fields.

    Returns ``(samples, interval_ms, provider, error_detail)``. On structural
    failure ``samples`` is ``None`` and ``error_detail`` explains the problem.
    """
    raw = document.get("telemetry")
    if raw is None:
        return None, None, None, "missing telemetry object in CUDA report"
    if not isinstance(raw, dict):
        return None, None, None, f"telemetry must be an object, got {type(raw).__name__}"

    interval_ms = raw.get("interval_ms")
    if interval_ms is not None and not isinstance(interval_ms, int):
        # JSON numbers may decode as int; reject bool (bool is a subclass of int).
        if isinstance(interval_ms, bool) or not isinstance(interval_ms, (int, float)):
            return None, None, None, "telemetry.interval_ms must be a number or null"
        interval_ms = int(interval_ms)

    provider = raw.get("provider")
    if provider is not None and not isinstance(provider, str):
        return None, None, None, "telemetry.provider must be a string or null"

    samples_raw = raw.get("samples")
    if samples_raw is None:
        return None, interval_ms, provider, "missing telemetry.samples array"
    if not isinstance(samples_raw, list):
        return None, interval_ms, provider, "telemetry.samples must be an array"

    samples: list[dict[str, Any]] = []
    for index, item in enumerate(samples_raw):
        if not isinstance(item, dict):
            return (
                None,
                interval_ms,
                provider,
                f"telemetry.samples[{index}] must be an object, got {type(item).__name__}",
            )
        samples.append(item)
    return samples, interval_ms, provider, None


def scenario_telemetry_observations(out_dir: Path, cuda_report: Path) -> ScenarioResult:
    """Extract telemetry observations from a packaged CUDA JSON report.

    Report schema (M07) nests fields under ``telemetry``::

        telemetry.interval_ms / telemetry.provider / telemetry.samples[]

    Top-level ``telemetry_samples`` / ``telemetry_interval_ms`` are engine/result
    attributes and are **not** present in exported JSON reports.
    """
    if not cuda_report.is_file():
        return ScenarioResult("C_telemetry", "skip", "cuda report missing", [])
    document = json.loads(cuda_report.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        return ScenarioResult("C_telemetry", "fail", "CUDA report root must be a JSON object", [])

    samples, interval_ms, provider, error = _extract_report_telemetry(document)
    path = out_dir / "telemetry" / "telemetry-observations.json"
    report_copy = out_dir / "telemetry" / "telemetry-report.json"
    report_copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cuda_report, report_copy)

    if error is not None or samples is None:
        _write_json(
            path,
            {
                "configured_interval_ms": interval_ms,
                "provider": provider,
                "sample_count": 0,
                "timestamps_utc": [],
                "elapsed_ms": [],
                "observed_deltas_ms": [],
                "device_names": [],
                "device_uuids": [],
                "extraction_error": error,
                "sampling_note": (
                    "Sampling is synchronous and interval-gated between engine ticks "
                    "(DEC-M05-03). A configured 100 ms interval is not proof of a 100 ms "
                    "observed cadence during long invokes."
                ),
            },
        )
        return ScenarioResult(
            "C_telemetry",
            "fail",
            error or "telemetry extraction failed",
            [str(path), str(report_copy)],
        )

    # Preserve null optional metrics as null; never coerce missing values to zero.
    timestamps = [s.get("timestamp_utc") for s in samples]
    elapsed_values = [s.get("elapsed_ms") for s in samples]
    deltas: list[float] = []
    for left, right in zip(elapsed_values, elapsed_values[1:], strict=False):
        if (
            isinstance(left, (int, float))
            and not isinstance(left, bool)
            and isinstance(right, (int, float))
            and not isinstance(right, bool)
        ):
            deltas.append(float(right) - float(left))

    device_names: list[str] = []
    device_uuids: list[str] = []
    for sample in samples:
        name = sample.get("device_name")
        if isinstance(name, str) and name:
            device_names.append(name)
        uid = sample.get("device_uuid")
        if isinstance(uid, str) and uid:
            device_uuids.append(uid)
    device_names = sorted(set(device_names))
    device_uuids = sorted(set(device_uuids))

    observations = {
        "configured_interval_ms": interval_ms,
        "provider": provider,
        "sample_count": len(samples),
        "timestamps_utc": timestamps,
        "elapsed_ms": elapsed_values,
        "observed_deltas_ms": deltas,
        "device_names": device_names,
        "device_uuids": device_uuids,
        "sampling_note": (
            "Sampling is synchronous and interval-gated between engine ticks "
            "(DEC-M05-03). A configured 100 ms interval is not proof of a 100 ms "
            "observed cadence during long invokes."
        ),
    }
    _write_json(path, observations)
    if not samples:
        return ScenarioResult(
            "C_telemetry",
            "fail",
            "telemetry.samples is empty",
            [str(path), str(report_copy)],
        )
    return ScenarioResult(
        "C_telemetry",
        "pass",
        f"samples={len(samples)} provider={provider}",
        [str(path), str(report_copy)],
    )


def scenario_report_compare(out_dir: Path, baseline: Path, candidate: Path) -> ScenarioResult:
    if not baseline.is_file() or not candidate.is_file():
        return ScenarioResult("F_compare", "skip", "missing reports for compare", [])
    code, stdout, stderr = _run_cmd(
        [*_cli(), "compare", str(baseline), str(candidate), "--force", "--json"],
        timeout=120,
    )
    path = out_dir / "validation" / "compare-force.json"
    _write_text(path, stdout if code in (0, 5) else (stderr or stdout))
    # force compare should succeed (exit 0) even when fingerprints differ
    if code != 0:
        return ScenarioResult("F_compare", "fail", f"force compare exit {code}", [str(path)])
    return ScenarioResult("F_compare", "pass", "force compare produced output", [str(path)])


def write_checksums(out_dir: Path) -> Path:
    lines: list[str] = []
    for path in sorted(p for p in out_dir.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt"):
        rel = path.relative_to(out_dir).as_posix()
        lines.append(f"{_sha256_file(path)}  {rel}")
    target = out_dir / "SHA256SUMS.txt"
    _write_text(target, "\n".join(lines) + ("\n" if lines else ""))
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Evidence directory (e.g. projects/02-inference-bench/evidence/m10)",
    )
    parser.add_argument("--matrix-size", type=int, default=256)
    parser.add_argument("--measurement-iterations", type=int, default=20)
    parser.add_argument(
        "--allow-missing-gpu",
        action="store_true",
        help="Exit 0 with verdict BLOCKED when CUDA GPU is absent (prep / dry run)",
    )
    parser.add_argument(
        "--skip-concurrency",
        action="store_true",
        help="Skip scenario E",
    )
    args = parser.parse_args(argv)

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = ValidationSummary(created_at_utc=_utc_now())
    log_lines: list[str] = [f"M10 validation start {_utc_now()}"]

    try:
        env = collect_environment(out_dir)
        cuda_ok = bool(env.get("torch", {}).get("cuda_is_available"))
        gpu_name = None
        devices = env.get("torch", {}).get("devices") or []
        if devices:
            gpu_name = devices[0].get("name")
        summary.environment_label = gpu_name or ("no-cuda" if not cuda_ok else "cuda-unknown-name")
        if gpu_name and "t4" in str(gpu_name).lower():
            summary.notes.append("GPU name suggests Tesla T4")
        elif cuda_ok:
            summary.notes.append(
                f"GPU present but not labeled T4 in torch name: {gpu_name!r}; "
                "still valid hardware evidence if owner accepts the device"
            )

        if not cuda_ok:
            detail = "PyTorch CUDA unavailable or torch missing"
            summary.scenarios.append(
                ScenarioResult("prereq_cuda", "skip" if args.allow_missing_gpu else "fail", detail)
            )
            summary.verdict = "BLOCKED_HARDWARE_EVIDENCE_PENDING"
            summary.notes.append(
                "Real NVIDIA GPU execution was not performed in this environment. "
                "Run this script on Google Colab with a T4 (or other NVIDIA GPU) runtime."
            )
            _write_json(out_dir / "validation" / "validation-summary.json", summary.to_dict())
            _write_text(
                out_dir / "validation" / "validation-log.txt",
                "\n".join(log_lines + [detail, summary.verdict]) + "\n",
            )
            write_checksums(out_dir)
            return 0 if args.allow_missing_gpu else 3

        summary.scenarios.append(ScenarioResult("prereq_cuda", "pass", f"cuda ok: {gpu_name}"))
        summary.scenarios.append(scenario_inspect(out_dir))
        cuda_result = scenario_cuda_benchmark(
            out_dir,
            matrix_size=args.matrix_size,
            iterations=args.measurement_iterations,
        )
        summary.scenarios.append(cuda_result)
        cuda_report = out_dir / "benchmarks" / "cuda-benchmark.json"
        summary.scenarios.append(scenario_telemetry_observations(out_dir, cuda_report))
        summary.scenarios.append(
            scenario_cpu_benchmark(
                out_dir,
                matrix_size=min(args.matrix_size, 128),
                iterations=min(args.measurement_iterations, 10),
            )
        )
        if args.skip_concurrency:
            summary.scenarios.append(
                ScenarioResult("E_concurrency", "skip", "skipped by --skip-concurrency")
            )
        else:
            summary.scenarios.append(
                scenario_concurrency(out_dir, matrix_size=min(args.matrix_size, 128))
            )
        summary.scenarios.append(
            scenario_report_compare(
                out_dir,
                out_dir / "benchmarks" / "cpu-benchmark.json",
                cuda_report,
            )
        )

        failed = [s for s in summary.scenarios if s.status == "fail"]
        summary.verdict = "FAILED" if failed else "PASSED_PENDING_OWNER_REVIEW"
        if not failed:
            summary.notes.append(
                "Hardware scenarios passed locally/Colab; owner must review evidence "
                "before claiming HARDWARE_VALIDATED."
            )
        _write_json(out_dir / "validation" / "validation-summary.json", summary.to_dict())
        for scenario in summary.scenarios:
            log_lines.append(f"{scenario.status.upper()} {scenario.name}: {scenario.detail}")
        _write_text(out_dir / "validation" / "validation-log.txt", "\n".join(log_lines) + "\n")
        write_checksums(out_dir)
        return 5 if failed else 0
    except Exception as exc:  # noqa: BLE001
        summary.verdict = "ERROR"
        summary.notes.append(f"{type(exc).__name__}: {exc}")
        _write_json(out_dir / "validation" / "validation-summary.json", summary.to_dict())
        _write_text(
            out_dir / "validation" / "validation-log.txt",
            "\n".join(log_lines) + "\n" + traceback.format_exc(),
        )
        return 6


if __name__ == "__main__":
    raise SystemExit(main())
