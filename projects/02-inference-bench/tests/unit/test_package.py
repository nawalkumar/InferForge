"""Package metadata smoke tests."""

from __future__ import annotations

import inference_bench
from inference_bench import errors


def test_version_and_names():
    assert inference_bench.__version__ == "0.1.0"
    assert inference_bench.DISTRIBUTION_NAME == "02-inference-bench"
    assert inference_bench.REPORT_SCHEMA_VERSION == "1.0"


def test_error_hierarchy():
    assert issubclass(errors.ConfigurationError, errors.InferenceBenchError)
    assert issubclass(errors.BackendUnavailableError, errors.CapabilityUnavailableError)
    assert issubclass(errors.IncompatibleReportsError, errors.InferenceBenchError)
