"""InferForge InferenceBench CLI (M08).

Commands: ``version``, ``inspect``, ``benchmark``, ``report``, ``compare``.
There is no separate ``validate`` subcommand (DEC-M01-24); validation is
embedded in ``benchmark``, ``report``, and ``compare``.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from enum import IntEnum
from pathlib import Path
from typing import Any, TextIO

from inference_bench import DISPLAY_NAME, DISTRIBUTION_NAME, __version__
from inference_bench.backends import create_workload_for_config, resolve_backend
from inference_bench.comparison import compare_reports, comparison_result_to_dict
from inference_bench.domain import (
    BackendKind,
    BenchmarkConfig,
    BenchmarkReport,
    BenchmarkResult,
    MetricAvailability,
    RunStatus,
    TimingMethod,
)
from inference_bench.engine import BenchmarkEngine
from inference_bench.environment import collect_environment_metadata
from inference_bench.errors import (
    BackendUnavailableError,
    CapabilityUnavailableError,
    ConfigurationError,
    DeviceUnavailableError,
    IncompatibleReportsError,
    InferenceBenchError,
    ReportValidationError,
    UnsupportedBackendError,
    UnsupportedDeviceError,
    WorkloadError,
)
from inference_bench.reporting import (
    build_report,
    load_report,
    write_report_csv,
    write_report_json,
)
from inference_bench.telemetry import resolve_telemetry_provider
from inference_bench.workloads import (
    DEFAULT_MATRIX_SIZE,
    SYNTHETIC_MATMUL_ID,
    build_synthetic_matmul_spec,
)

PROG = "inferforge-bench"


class ExitCode(IntEnum):
    """Process exit codes (FR-20 / DEC-M08)."""

    SUCCESS = 0
    BENCHMARK_NOT_COMPLETED = 1
    USAGE_ERROR = 2
    CAPABILITY_UNAVAILABLE = 3
    REPORT_ERROR = 4
    INCOMPATIBLE_COMPARE = 5
    INTERNAL_ERROR = 6
    INTERRUPTED = 130


_EXIT_HELP = """\
exit codes:
  0  success
  1  benchmark finished with status partial/failed
  2  usage or configuration error
  3  requested capability unavailable/unsupported
  4  report validation or I/O error
  5  default compare refused (incompatible fingerprints)
  6  unexpected internal error
  130 interrupted
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG,
        description=(f"{DISPLAY_NAME} ({DISTRIBUTION_NAME}): reproducible inference benchmarking."),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_EXIT_HELP,
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help=f"print {PROG} version and exit",
    )

    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    sub.add_parser("version", help=f"print {PROG} version")

    inspect_p = sub.add_parser(
        "inspect",
        help="list workloads, backends, devices, and telemetry capabilities",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_EXIT_HELP,
    )
    inspect_p.add_argument(
        "--json",
        action="store_true",
        help="emit a machine-readable JSON document on stdout",
    )

    bench = sub.add_parser(
        "benchmark",
        help="run a benchmark (config validated before measurement)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_EXIT_HELP,
    )
    bench.add_argument(
        "--workload",
        default=SYNTHETIC_MATMUL_ID,
        help=f"workload id (default: {SYNTHETIC_MATMUL_ID})",
    )
    bench.add_argument(
        "--backend",
        required=True,
        choices=[kind.value for kind in BackendKind],
        help="execution backend (cpu | pytorch_cuda)",
    )
    bench.add_argument(
        "--device",
        required=True,
        help="device string, e.g. cpu, cuda, cuda:0",
    )
    bench.add_argument("--batch-size", type=int, default=1, help="batch size (default: 1)")
    bench.add_argument(
        "--warmup-iterations",
        type=int,
        default=2,
        help="warmup iterations excluded from stats (default: 2)",
    )
    bench.add_argument(
        "--measurement-iterations",
        type=int,
        default=20,
        help="total offered measurement requests (default: 20; not × concurrency)",
    )
    bench.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="max in-flight requests (default: 1; sequential path)",
    )
    bench.add_argument(
        "--timeout-seconds",
        type=float,
        default=None,
        help="per-request timeout from submitted_at_ns; omit for no timeout",
    )
    bench.add_argument(
        "--straggler-grace-seconds",
        type=float,
        default=None,
        help="post-window grace before unbounded-straggler warning (optional)",
    )
    bench.add_argument("--seed", type=int, default=0, help="RNG seed (default: 0)")
    bench.add_argument(
        "--precision",
        default=None,
        help="optional precision label recorded in config/fingerprint",
    )
    bench.add_argument(
        "--matrix-size",
        type=int,
        default=DEFAULT_MATRIX_SIZE,
        help=f"synthetic-matmul matrix size (default: {DEFAULT_MATRIX_SIZE})",
    )
    bench.add_argument(
        "--timing-method",
        default=TimingMethod.HOST_WALL.value,
        choices=[TimingMethod.HOST_WALL.value],
        help="timing method (only host_wall is supported by the engine today)",
    )
    bench.add_argument(
        "--telemetry",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="enable optional device telemetry (default: disabled)",
    )
    bench.add_argument(
        "--telemetry-interval-ms",
        type=int,
        default=None,
        help="telemetry sampling interval in ms when telemetry is enabled",
    )
    bench.add_argument(
        "--metadata",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="operational metadata (repeatable); excluded from fingerprint",
    )
    bench.add_argument(
        "-o",
        "--output",
        default=None,
        metavar="PATH",
        help="write canonical JSON report to PATH",
    )
    bench.add_argument(
        "--csv",
        default=None,
        metavar="PATH",
        help="write CSV export to PATH (requires --output or implies JSON is still optional)",
    )
    bench.add_argument(
        "--csv-mode",
        choices=("summary", "samples"),
        default="summary",
        help="CSV layout when --csv is set (default: summary)",
    )

    report_p = sub.add_parser(
        "report",
        help="validate and display a JSON report; optionally export CSV",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_EXIT_HELP,
    )
    report_p.add_argument("path", help="path to a JSON report")
    report_p.add_argument(
        "--csv",
        default=None,
        metavar="PATH",
        help="write CSV export derived from the report",
    )
    report_p.add_argument(
        "--csv-mode",
        choices=("summary", "samples"),
        default="summary",
        help="CSV layout when --csv is set (default: summary)",
    )
    report_p.add_argument(
        "--json",
        action="store_true",
        help="re-emit the validated report JSON on stdout",
    )

    compare_p = sub.add_parser(
        "compare",
        help="compare two JSON reports (default refuse on fingerprint mismatch)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_EXIT_HELP,
    )
    compare_p.add_argument("baseline", help="baseline JSON report path")
    compare_p.add_argument("candidate", help="candidate JSON report path")
    compare_p.add_argument(
        "--force",
        action="store_true",
        help="proceed despite fingerprint mismatch; still lists every difference",
    )
    compare_p.add_argument(
        "--json",
        action="store_true",
        help="emit comparison result JSON on stdout",
    )

    return parser


def _parse_metadata(items: Sequence[str]) -> dict[str, str]:
    metadata: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ConfigurationError(f"metadata must be KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        if not key.strip():
            raise ConfigurationError(f"metadata key must be non-empty in {item!r}")
        metadata[key.strip()] = value
    return metadata


def _fmt_optional(value: Any) -> str:
    if value is None:
        return "N/A"
    return str(value)


def _fmt_float(value: float | None, *, digits: int = 4) -> str:
    if value is None:
        return "N/A"
    return f"{value:.{digits}f}"


def _print_inspect_text(document: Mapping[str, Any], *, out: TextIO) -> None:
    env = document["environment"]
    print(f"{PROG} {document['package_version']}", file=out)
    print(
        f"python={env['python_version']} platform={env['platform']} arch={env['architecture']}",
        file=out,
    )
    print("workloads:", file=out)
    for workload in document["workloads"]:
        print(
            f"  - {workload['workload_id']} v{workload['workload_version']} "
            f"({workload['display_name']})",
            file=out,
        )
    print("backends:", file=out)
    for backend in document["backends"]:
        status = "available" if backend["available"] else "unavailable"
        devices = ",".join(backend["devices"]) if backend["devices"] else "-"
        reason = backend.get("reason") or ""
        suffix = f" reason={reason}" if reason else ""
        print(
            f"  - {backend['kind']}: {status}; devices=[{devices}]; "
            f"device_event_timing={backend['supports_device_event_timing']}{suffix}",
            file=out,
        )
    print("telemetry:", file=out)
    for row in document["telemetry"]:
        avail, reason = row["available"], row.get("reason") or ""
        print(
            f"  - device_class={row['device_class']} provider={row['provider']} "
            f"available={avail}" + (f" reason={reason}" if reason else ""),
            file=out,
        )


def _inspect_document() -> dict[str, Any]:
    env = collect_environment_metadata()
    backends: list[dict[str, Any]] = []
    for kind in BackendKind:
        try:
            adapter = resolve_backend(kind)
            caps = adapter.capabilities()
            backends.append(
                {
                    "kind": kind.value,
                    "available": caps.available,
                    "devices": list(caps.devices),
                    "supports_device_event_timing": caps.supports_device_event_timing,
                    "reason": caps.reason,
                }
            )
        except InferenceBenchError as exc:
            backends.append(
                {
                    "kind": kind.value,
                    "available": False,
                    "devices": [],
                    "supports_device_event_timing": False,
                    "reason": str(exc),
                }
            )

    telemetry_rows: list[dict[str, Any]] = []
    for device, device_class in (("cpu", "cpu"), ("cuda:0", "cuda")):
        provider = resolve_telemetry_provider(device)
        available, reason = provider.is_available()
        telemetry_rows.append(
            {
                "device_class": device_class,
                "probe_device": device,
                "provider": provider.name,
                "available": available,
                "reason": reason,
            }
        )
        provider.close()

    return {
        "package_version": __version__,
        "environment": {
            "python_version": env.python_version,
            "platform": env.platform,
            "architecture": env.architecture,
            "package_version": env.package_version,
            "colab": env.colab,
        },
        "workloads": [
            {
                "workload_id": SYNTHETIC_MATMUL_ID,
                "workload_version": "1.0.0",
                "display_name": "Synthetic matrix multiply",
                "parameters": ["matrix_size"],
            }
        ],
        "backends": backends,
        "telemetry": telemetry_rows,
    }


def cmd_inspect(args: argparse.Namespace) -> int:
    document = _inspect_document()
    if args.json:
        print(json.dumps(document, sort_keys=True, indent=2, allow_nan=False))
    else:
        _print_inspect_text(document, out=sys.stdout)
    return ExitCode.SUCCESS


def _build_config(args: argparse.Namespace) -> tuple[BenchmarkConfig, Any]:
    if args.workload != SYNTHETIC_MATMUL_ID:
        raise ConfigurationError(
            f"unsupported workload {args.workload!r}; supported: {SYNTHETIC_MATMUL_ID!r}"
        )
    metadata = _parse_metadata(args.metadata)
    backend = BackendKind(args.backend)
    timing = TimingMethod(args.timing_method)
    config = BenchmarkConfig(
        workload_id=args.workload,
        backend=backend,
        device=args.device,
        batch_size=args.batch_size,
        warmup_iterations=args.warmup_iterations,
        measurement_iterations=args.measurement_iterations,
        concurrency=args.concurrency,
        precision=args.precision,
        seed=args.seed,
        telemetry_enabled=bool(args.telemetry),
        telemetry_interval_ms=args.telemetry_interval_ms,
        timeout_seconds=args.timeout_seconds,
        straggler_grace_seconds=args.straggler_grace_seconds,
        timing_method=timing,
        metadata=metadata,
    )
    spec = build_synthetic_matmul_spec(
        batch_size=args.batch_size,
        matrix_size=args.matrix_size,
        seed=args.seed,
        precision=args.precision,
    )
    return config, spec


def _print_result_summary(
    result: BenchmarkResult,
    *,
    report_paths: Mapping[str, str] | None = None,
    out: TextIO,
) -> None:
    latency = result.latency
    throughput = result.throughput
    print(f"status: {result.status.value}", file=out)
    print(
        f"workload: {result.workload.workload_id} v{result.workload.workload_version}",
        file=out,
    )
    print(
        f"backend: {result.config.backend.value}  device: {result.config.device}  "
        f"concurrency: {result.config.concurrency}",
        file=out,
    )
    print(
        f"accounting: offered={result.accounting.offered} "
        f"started={result.accounting.started} "
        f"completed={result.accounting.completed} "
        f"failed={result.accounting.failed} "
        f"timed_out={result.accounting.timed_out} "
        f"cancelled={result.accounting.cancelled}",
        file=out,
    )
    print(
        f"measurement_window_s: {_fmt_float(result.measurement_window_seconds)}",
        file=out,
    )
    if latency.availability is MetricAvailability.AVAILABLE:
        print(
            "latency_ms: "
            f"p50={_fmt_float(latency.p50_ms)} "
            f"p95={_fmt_float(latency.p95_ms)} "
            f"p99={_fmt_float(latency.p99_ms)} "
            f"mean={_fmt_float(latency.mean_ms)} "
            f"n={latency.sample_count}",
            file=out,
        )
    else:
        print(
            f"latency: unavailable ({latency.unavailable_reason or 'n/a'})",
            file=out,
        )
    if throughput.availability is MetricAvailability.AVAILABLE:
        print(
            "throughput: "
            f"req/s={_fmt_float(throughput.requests_per_second)} "
            f"items/s={_fmt_float(throughput.items_per_second)}",
            file=out,
        )
    else:
        print(
            f"throughput: unavailable ({throughput.unavailable_reason or 'n/a'})",
            file=out,
        )
    queue_waits = [
        outcome.queue_wait_ms for outcome in result.outcomes if outcome.queue_wait_ms is not None
    ]
    if queue_waits:
        print(
            f"queue_wait_ms: min={min(queue_waits):.4f} max={max(queue_waits):.4f}",
            file=out,
        )
    if result.telemetry_interval_ms is not None or result.telemetry_samples:
        print(
            f"telemetry: provider={_fmt_optional(result.telemetry_provider)} "
            f"interval_ms={_fmt_optional(result.telemetry_interval_ms)} "
            f"samples={len(result.telemetry_samples)}",
            file=out,
        )
    for warning in result.warnings:
        print(f"warning[{warning.code}]: {warning.message}", file=out)
    for error in result.errors:
        print(f"error: {error}", file=out)
    if report_paths:
        for label, path in report_paths.items():
            print(f"{label}: {path}", file=out)


def _print_report_summary(report: BenchmarkReport, *, out: TextIO) -> None:
    print(f"report_id: {report.report_id}", file=out)
    print(f"schema: {report.schema_name} {report.schema_version}", file=out)
    print(f"created_at_utc: {report.created_at_utc.isoformat()}", file=out)
    _print_result_summary(
        BenchmarkResult(
            status=report.status,
            config=report.config,
            workload=report.workload,
            timing_method=report.timing_method,
            latency=report.latency,
            throughput=report.throughput,
            accounting=report.accounting,
            outcomes=report.outcomes,
            samples=report.samples,
            warnings=report.warnings,
            errors=report.errors,
            measurement_window_seconds=report.measurement_window_seconds,
            telemetry_samples=report.telemetry_samples,
            telemetry_interval_ms=report.telemetry_interval_ms,
            telemetry_provider=report.telemetry_provider,
        ),
        out=out,
    )


def cmd_benchmark(args: argparse.Namespace) -> int:
    config, spec = _build_config(args)
    workload = create_workload_for_config(config, spec)
    result = BenchmarkEngine().run(config, workload)

    report_paths: dict[str, str] = {}
    if args.output or args.csv:
        environment = collect_environment_metadata()
        # Enrich fingerprint environment with optional backend identity when present.
        if result.telemetry_samples:
            sample = result.telemetry_samples[0]
            environment = collect_environment_metadata(
                gpu_name=sample.device_name,
                gpu_uuid=sample.device_uuid,
                memory_total_bytes=sample.memory_total_bytes,
            )
        report = build_report(
            result,
            environment=environment,
            created_at_utc=datetime.now(tz=UTC),
        )
        if args.output:
            write_report_json(args.output, report)
            report_paths["json_report"] = str(Path(args.output))
        if args.csv:
            write_report_csv(args.csv, report, mode=args.csv_mode)
            report_paths["csv_report"] = str(Path(args.csv))

    _print_result_summary(result, report_paths=report_paths or None, out=sys.stdout)
    if result.status is RunStatus.COMPLETED:
        return ExitCode.SUCCESS
    return ExitCode.BENCHMARK_NOT_COMPLETED


def cmd_report(args: argparse.Namespace) -> int:
    report = load_report(args.path)
    if args.csv:
        write_report_csv(args.csv, report, mode=args.csv_mode)
        print(f"csv_report: {Path(args.csv)}", file=sys.stdout)
    if args.json:
        from inference_bench.reporting import dumps_report

        sys.stdout.write(dumps_report(report))
    else:
        _print_report_summary(report, out=sys.stdout)
    return ExitCode.SUCCESS


def _print_compare_text(result: Any, *, out: TextIO) -> None:
    label = "compatible" if result.compatible else "incompatible"
    if result.forced:
        label = f"forced ({label})"
    print(f"comparison: {label}", file=out)
    if result.fingerprint_differences:
        print("fingerprint_differences:", file=out)
        for diff in result.fingerprint_differences:
            print(f"  - {diff.field}: left={diff.left!r} right={diff.right!r}", file=out)
    else:
        print("fingerprint_differences: (none)", file=out)
    for warning in result.warnings:
        print(f"warning: {warning}", file=out)
    if result.metric_deltas:
        print("metric_deltas:", file=out)
        for delta in result.metric_deltas:
            print(
                f"  - {delta.field}: left={_fmt_optional(delta.left)} "
                f"right={_fmt_optional(delta.right)} "
                f"delta={_fmt_optional(delta.absolute_delta)} "
                f"ratio={_fmt_optional(delta.ratio)}",
                file=out,
            )


def cmd_compare(args: argparse.Namespace) -> int:
    left = load_report(args.baseline)
    right = load_report(args.candidate)
    try:
        result = compare_reports(left, right, force=bool(args.force))
    except IncompatibleReportsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        for diff in exc.differences:
            field = getattr(diff, "field", "?")
            left_v = getattr(diff, "left", None)
            right_v = getattr(diff, "right", None)
            print(
                f"  - {field}: left={left_v!r} right={right_v!r}",
                file=sys.stderr,
            )
        return ExitCode.INCOMPATIBLE_COMPARE

    if args.json:
        print(json.dumps(comparison_result_to_dict(result), sort_keys=True, indent=2))
    else:
        _print_compare_text(result, out=sys.stdout)
    return ExitCode.SUCCESS


def _map_domain_error(exc: InferenceBenchError) -> int:
    if isinstance(exc, IncompatibleReportsError):
        return ExitCode.INCOMPATIBLE_COMPARE
    if isinstance(exc, ReportValidationError):
        return ExitCode.REPORT_ERROR
    if isinstance(
        exc,
        (
            CapabilityUnavailableError,
            BackendUnavailableError,
            DeviceUnavailableError,
            UnsupportedBackendError,
            UnsupportedDeviceError,
        ),
    ):
        return ExitCode.CAPABILITY_UNAVAILABLE
    if isinstance(exc, (ConfigurationError, WorkloadError)):
        return ExitCode.USAGE_ERROR
    return ExitCode.INTERNAL_ERROR


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.version and args.command is None:
        print(f"{PROG} {__version__}")
        return ExitCode.SUCCESS

    command = args.command
    if command is None:
        parser.print_help(sys.stderr)
        return ExitCode.USAGE_ERROR

    try:
        if command == "version":
            print(f"{PROG} {__version__}")
            return ExitCode.SUCCESS
        if command == "inspect":
            return cmd_inspect(args)
        if command == "benchmark":
            return cmd_benchmark(args)
        if command == "report":
            return cmd_report(args)
        if command == "compare":
            return cmd_compare(args)
        print(f"{PROG}: unknown command {command!r}", file=sys.stderr)
        return ExitCode.USAGE_ERROR
    except KeyboardInterrupt:
        print(f"{PROG}: interrupted", file=sys.stderr)
        return ExitCode.INTERRUPTED
    except InferenceBenchError as exc:
        print(f"{PROG}: {exc}", file=sys.stderr)
        return _map_domain_error(exc)
    except OSError as exc:
        print(f"{PROG}: I/O error: {exc}", file=sys.stderr)
        return ExitCode.REPORT_ERROR
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"{PROG}: internal error: {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return ExitCode.INTERNAL_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
