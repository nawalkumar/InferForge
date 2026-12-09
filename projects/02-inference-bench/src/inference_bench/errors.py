"""Domain error hierarchy for InferForge InferenceBench.

CLI numeric exit codes are defined in ``inference_bench.cli.ExitCode`` (FR-20 / DEC-M08).
These exception types carry semantics only.
"""

from __future__ import annotations


class InferenceBenchError(Exception):
    """Base class for all InferenceBench domain errors."""


class ConfigurationError(InferenceBenchError):
    """Invalid benchmark configuration (FR-16 / DEC-M01-21)."""


class CapabilityUnavailableError(InferenceBenchError):
    """A requested optional capability is missing in this environment."""


class BackendUnavailableError(CapabilityUnavailableError):
    """Requested backend cannot be used."""


class DeviceUnavailableError(CapabilityUnavailableError):
    """Requested device cannot be used."""


class UnsupportedBackendError(InferenceBenchError):
    """Backend kind is not supported by this build/version."""


class UnsupportedDeviceError(InferenceBenchError):
    """Device string/class is not supported for the requested backend."""


class WorkloadError(InferenceBenchError):
    """Workload prepare/invoke/cleanup failure."""


class BenchmarkExecutionError(InferenceBenchError):
    """Benchmark engine failure after a valid configuration was accepted."""


class TelemetryError(InferenceBenchError):
    """Telemetry provider failure (must not erase completed samples — M05)."""


class ReportValidationError(InferenceBenchError):
    """Report failed schema or internal consistency validation."""


class IncompatibleReportsError(InferenceBenchError):
    """Default comparison refused because fingerprints differ (DEC-M01-22).

    ``differences`` holds field-level explanations suitable for structured
    output and CLI display (M08). Metric deltas are intentionally absent.
    """

    def __init__(
        self,
        message: str,
        *,
        differences: tuple[object, ...] = (),
    ) -> None:
        super().__init__(message)
        self.differences = differences
