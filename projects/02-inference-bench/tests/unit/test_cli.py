"""M08 CLI tests (CPU-only; no real GPU)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from inference_bench import __version__
from inference_bench.backends import create_workload_for_config
from inference_bench.cli import ExitCode, build_parser, main
from inference_bench.clock import PerfCounterClock
from inference_bench.domain import BackendKind, BenchmarkConfig, TimingMethod
from inference_bench.engine import BenchmarkEngine
from inference_bench.environment import collect_environment_metadata
from inference_bench.reporting import build_report, write_report_json
from inference_bench.workloads import SYNTHETIC_MATMUL_ID, build_synthetic_matmul_spec


def test_version_command(capsys):
    assert main(["version"]) == ExitCode.SUCCESS
    assert capsys.readouterr().out.strip() == f"inferforge-bench {__version__}"


def test_version_flag(capsys):
    assert main(["--version"]) == ExitCode.SUCCESS
    assert __version__ in capsys.readouterr().out


def test_no_args_is_usage(capsys):
    assert main([]) == ExitCode.USAGE_ERROR
    err = capsys.readouterr().err
    assert "usage:" in err.lower() or "inferforge-bench" in err


def test_help_exits_zero():
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0


def test_subcommand_help_exits_zero():
    for command in ("inspect", "benchmark", "report", "compare"):
        with pytest.raises(SystemExit) as exc:
            main([command, "--help"])
        assert exc.value.code == 0


def test_inspect_text(capsys):
    assert main(["inspect"]) == ExitCode.SUCCESS
    out = capsys.readouterr().out
    assert "synthetic-matmul" in out
    assert "cpu" in out
    assert "backends:" in out


def test_inspect_json(capsys):
    assert main(["inspect", "--json"]) == ExitCode.SUCCESS
    document = json.loads(capsys.readouterr().out)
    assert document["package_version"] == __version__
    assert any(w["workload_id"] == SYNTHETIC_MATMUL_ID for w in document["workloads"])
    kinds = {row["kind"] for row in document["backends"]}
    assert "cpu" in kinds
    assert "pytorch_cuda" in kinds


def test_benchmark_cpu_success(tmp_path: Path, capsys):
    json_path = tmp_path / "run.json"
    csv_path = tmp_path / "run.csv"
    code = main(
        [
            "benchmark",
            "--workload",
            SYNTHETIC_MATMUL_ID,
            "--backend",
            "cpu",
            "--device",
            "cpu",
            "--warmup-iterations",
            "0",
            "--measurement-iterations",
            "3",
            "--matrix-size",
            "4",
            "--output",
            str(json_path),
            "--csv",
            str(csv_path),
            "--csv-mode",
            "summary",
        ]
    )
    assert code == ExitCode.SUCCESS
    out = capsys.readouterr().out
    assert "status: completed" in out
    assert "json_report:" in out
    assert json_path.is_file()
    assert csv_path.is_file()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "1.0"
    assert payload["accounting"]["offered"] == 3


def test_benchmark_invalid_workload(capsys):
    code = main(
        [
            "benchmark",
            "--workload",
            "nope",
            "--backend",
            "cpu",
            "--device",
            "cpu",
        ]
    )
    assert code == ExitCode.USAGE_ERROR
    assert "unsupported workload" in capsys.readouterr().err


def test_benchmark_invalid_timeout(capsys):
    code = main(
        [
            "benchmark",
            "--backend",
            "cpu",
            "--device",
            "cpu",
            "--timeout-seconds",
            "0",
        ]
    )
    assert code == ExitCode.USAGE_ERROR
    assert "timeout_seconds" in capsys.readouterr().err


def test_benchmark_cuda_device_with_cpu_backend(capsys):
    code = main(
        [
            "benchmark",
            "--backend",
            "cpu",
            "--device",
            "cuda:0",
            "--warmup-iterations",
            "0",
            "--measurement-iterations",
            "1",
        ]
    )
    assert code in {ExitCode.USAGE_ERROR, ExitCode.CAPABILITY_UNAVAILABLE}
    err = capsys.readouterr().err
    assert "cpu" in err.lower() or "cuda" in err.lower()


def test_benchmark_pytorch_without_torch(capsys):
    # In this environment torch may or may not exist; if missing, expect capability error.
    code = main(
        [
            "benchmark",
            "--backend",
            "pytorch_cuda",
            "--device",
            "cuda:0",
            "--warmup-iterations",
            "0",
            "--measurement-iterations",
            "1",
            "--matrix-size",
            "4",
        ]
    )
    assert code in {
        ExitCode.CAPABILITY_UNAVAILABLE,
        ExitCode.USAGE_ERROR,
        ExitCode.SUCCESS,
        ExitCode.BENCHMARK_NOT_COMPLETED,
    }
    if code == ExitCode.CAPABILITY_UNAVAILABLE:
        assert (
            "pytorch" in capsys.readouterr().err.lower()
            or "cuda" in capsys.readouterr().err.lower()
        )


def test_benchmark_rejects_bad_metadata(capsys):
    code = main(
        [
            "benchmark",
            "--backend",
            "cpu",
            "--device",
            "cpu",
            "--metadata",
            "not-a-pair",
        ]
    )
    assert code == ExitCode.USAGE_ERROR
    assert "KEY=VALUE" in capsys.readouterr().err


def test_report_and_compare_flow(tmp_path: Path, capsys):
    config = BenchmarkConfig(
        workload_id=SYNTHETIC_MATMUL_ID,
        backend=BackendKind.CPU,
        device="cpu",
        batch_size=1,
        warmup_iterations=0,
        measurement_iterations=2,
        concurrency=1,
        timing_method=TimingMethod.HOST_WALL,
        seed=1,
    )
    spec = build_synthetic_matmul_spec(matrix_size=4, seed=1)
    result = BenchmarkEngine(clock=PerfCounterClock()).run(
        config, create_workload_for_config(config, spec)
    )
    report = build_report(result, environment=collect_environment_metadata(), report_id="a")
    path_a = tmp_path / "a.json"
    path_b = tmp_path / "b.json"
    write_report_json(path_a, report)
    write_report_json(path_b, report)

    assert main(["report", str(path_a)]) == ExitCode.SUCCESS
    assert "report_id:" in capsys.readouterr().out

    csv_path = tmp_path / "from_report.csv"
    assert main(["report", str(path_a), "--csv", str(csv_path), "--csv-mode", "samples"]) == 0
    assert csv_path.is_file()
    capsys.readouterr()

    assert main(["compare", str(path_a), str(path_b)]) == ExitCode.SUCCESS
    out = capsys.readouterr().out
    assert "compatible" in out

    # Incompatible: different concurrency report.
    config2 = BenchmarkConfig(
        workload_id=SYNTHETIC_MATMUL_ID,
        backend=BackendKind.CPU,
        device="cpu",
        batch_size=1,
        warmup_iterations=0,
        measurement_iterations=2,
        concurrency=2,
        timing_method=TimingMethod.HOST_WALL,
        seed=1,
    )
    result2 = BenchmarkEngine(clock=PerfCounterClock()).run(
        config2, create_workload_for_config(config2, spec)
    )
    report2 = build_report(result2, environment=collect_environment_metadata(), report_id="c")
    path_c = tmp_path / "c.json"
    write_report_json(path_c, report2)

    code = main(["compare", str(path_a), str(path_c)])
    assert code == ExitCode.INCOMPATIBLE_COMPARE
    err = capsys.readouterr().err
    assert "concurrency" in err

    code = main(["compare", str(path_a), str(path_c), "--force"])
    assert code == ExitCode.SUCCESS
    out = capsys.readouterr().out
    assert "forced" in out
    assert "concurrency" in out


def test_report_missing_file(capsys):
    code = main(["report", "/tmp/inferforge-missing-report-xyz.json"])
    assert code in {ExitCode.REPORT_ERROR, ExitCode.USAGE_ERROR}
    assert capsys.readouterr().err


def test_compare_malformed_report(tmp_path: Path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text("{not-json", encoding="utf-8")
    good_config = BenchmarkConfig(
        workload_id=SYNTHETIC_MATMUL_ID,
        backend=BackendKind.CPU,
        device="cpu",
        batch_size=1,
        warmup_iterations=0,
        measurement_iterations=1,
        seed=0,
    )
    spec = build_synthetic_matmul_spec(matrix_size=4, seed=0)
    result = BenchmarkEngine(clock=PerfCounterClock()).run(
        good_config, create_workload_for_config(good_config, spec)
    )
    good = tmp_path / "good.json"
    write_report_json(
        good,
        build_report(result, environment=collect_environment_metadata(), report_id="g"),
    )
    code = main(["compare", str(bad), str(good)])
    assert code == ExitCode.REPORT_ERROR


def test_parser_exposes_expected_commands():
    parser = build_parser()
    actions = {a.dest for a in parser._actions}
    assert "command" in actions


def test_entry_point_subprocess_help():
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
    proc = subprocess.run(
        [sys.executable, "-m", "inference_bench", "version"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        cwd=str(Path(__file__).resolve().parents[2]),
    )
    assert proc.returncode == 0
    assert __version__ in proc.stdout


def test_cli_module_does_not_import_optional_gpu_at_import():
    import importlib
    import sys as sys_mod

    # Ensure importing cli does not pull torch/pynvml.
    before = set(sys_mod.modules)
    importlib.reload(__import__("inference_bench.cli", fromlist=["*"]))
    after = set(sys_mod.modules)
    newly = after - before
    assert "torch" not in newly
    assert "pynvml" not in newly


def test_benchmark_with_telemetry_and_metadata(tmp_path: Path, capsys):
    out = tmp_path / "tel.json"
    code = main(
        [
            "benchmark",
            "--backend",
            "cpu",
            "--device",
            "cpu",
            "--warmup-iterations",
            "0",
            "--measurement-iterations",
            "2",
            "--matrix-size",
            "4",
            "--telemetry",
            "--telemetry-interval-ms",
            "50",
            "--metadata",
            "ticket=ops-9",
            "--concurrency",
            "2",
            "--output",
            str(out),
        ]
    )
    assert code == ExitCode.SUCCESS
    text = capsys.readouterr().out
    assert "telemetry:" in text or "warning[" in text
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["config"]["metadata"]["ticket"] == "ops-9"
    assert payload["config"]["concurrency"] == 2


def test_report_json_stdout(tmp_path: Path, capsys):
    config = BenchmarkConfig(
        workload_id=SYNTHETIC_MATMUL_ID,
        backend=BackendKind.CPU,
        device="cpu",
        batch_size=1,
        warmup_iterations=0,
        measurement_iterations=1,
        seed=0,
    )
    spec = build_synthetic_matmul_spec(matrix_size=4, seed=0)
    result = BenchmarkEngine(clock=PerfCounterClock()).run(
        config, create_workload_for_config(config, spec)
    )
    path = tmp_path / "r.json"
    write_report_json(
        path,
        build_report(result, environment=collect_environment_metadata(), report_id="r"),
    )
    assert main(["report", str(path), "--json"]) == ExitCode.SUCCESS
    document = json.loads(capsys.readouterr().out)
    assert document["report_id"] == "r"


def test_compare_json_output(tmp_path: Path, capsys):
    config = BenchmarkConfig(
        workload_id=SYNTHETIC_MATMUL_ID,
        backend=BackendKind.CPU,
        device="cpu",
        batch_size=1,
        warmup_iterations=0,
        measurement_iterations=1,
        seed=2,
    )
    spec = build_synthetic_matmul_spec(matrix_size=4, seed=2)
    result = BenchmarkEngine(clock=PerfCounterClock()).run(
        config, create_workload_for_config(config, spec)
    )
    report = build_report(result, environment=collect_environment_metadata(), report_id="x")
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    write_report_json(a, report)
    write_report_json(b, report)
    assert main(["compare", str(a), str(b), "--json"]) == ExitCode.SUCCESS
    document = json.loads(capsys.readouterr().out)
    assert document["compatible"] is True


def test_empty_metadata_key(capsys):
    code = main(
        [
            "benchmark",
            "--backend",
            "cpu",
            "--device",
            "cpu",
            "--metadata",
            "=value",
        ]
    )
    assert code == ExitCode.USAGE_ERROR
    assert "metadata key" in capsys.readouterr().err


def test_map_domain_error_helpers():
    from inference_bench.cli import _map_domain_error
    from inference_bench.errors import (
        BackendUnavailableError,
        IncompatibleReportsError,
        ReportValidationError,
        WorkloadError,
    )

    assert _map_domain_error(IncompatibleReportsError("x")) == ExitCode.INCOMPATIBLE_COMPARE
    assert _map_domain_error(ReportValidationError("x")) == ExitCode.REPORT_ERROR
    assert _map_domain_error(BackendUnavailableError("x")) == ExitCode.CAPABILITY_UNAVAILABLE
    assert _map_domain_error(WorkloadError("x")) == ExitCode.USAGE_ERROR


def test_keyboard_interrupt_mapped(monkeypatch, capsys):
    def boom(_args):
        raise KeyboardInterrupt

    monkeypatch.setattr("inference_bench.cli.cmd_inspect", boom)
    assert main(["inspect"]) == ExitCode.INTERRUPTED
    assert "interrupted" in capsys.readouterr().err


def test_oserror_mapped(monkeypatch, capsys):
    def boom(_args):
        raise OSError("disk full")

    monkeypatch.setattr("inference_bench.cli.cmd_report", boom)
    assert main(["report", "x.json"]) == ExitCode.REPORT_ERROR
    assert "I/O error" in capsys.readouterr().err


def test_internal_error_mapped(monkeypatch, capsys):
    def boom(_args):
        raise RuntimeError("boom")

    monkeypatch.setattr("inference_bench.cli.cmd_inspect", boom)
    assert main(["inspect"]) == ExitCode.INTERNAL_ERROR
    assert "internal error" in capsys.readouterr().err


def test_fmt_helpers():
    from inference_bench.cli import _fmt_float, _fmt_optional

    assert _fmt_optional(None) == "N/A"
    assert _fmt_optional(3) == "3"
    assert _fmt_float(None) == "N/A"
    assert _fmt_float(1.23456) == "1.2346"


def test_csv_only_output(tmp_path: Path, capsys):
    csv_path = tmp_path / "only.csv"
    code = main(
        [
            "benchmark",
            "--backend",
            "cpu",
            "--device",
            "cpu",
            "--warmup-iterations",
            "0",
            "--measurement-iterations",
            "2",
            "--matrix-size",
            "4",
            "--csv",
            str(csv_path),
        ]
    )
    assert code == ExitCode.SUCCESS
    assert csv_path.is_file()
    assert "csv_report:" in capsys.readouterr().out
