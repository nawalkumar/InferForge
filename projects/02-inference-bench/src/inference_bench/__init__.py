"""InferForge InferenceBench (Project 02)."""

from __future__ import annotations

__all__ = [
    "APPLICATION_NAME",
    "DISPLAY_NAME",
    "DISTRIBUTION_NAME",
    "PERCENTILE_METHOD_V1",
    "REPORT_SCHEMA_NAME",
    "REPORT_SCHEMA_VERSION",
    "STDDEV_DEFINITION_V1",
    "__version__",
]

__version__ = "0.1.0"

APPLICATION_NAME = "inference-bench"
DISPLAY_NAME = "InferForge InferenceBench"
DISTRIBUTION_NAME = "02-inference-bench"

REPORT_SCHEMA_NAME = "inferforge.inference_bench.report"
REPORT_SCHEMA_VERSION = "1.0"

PERCENTILE_METHOD_V1 = "stdlib_statistics_quantiles_inclusive_v1"
STDDEV_DEFINITION_V1 = "population_pstdev"
