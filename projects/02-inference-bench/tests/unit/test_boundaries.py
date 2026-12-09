"""Architecture boundary tests (NFR-05, DEC-M02-03/05)."""

from __future__ import annotations

import ast
from pathlib import Path

import inference_bench

PACKAGE_ROOT = Path(inference_bench.__file__).parent

FORBIDDEN_IMPORT_ROOTS = {
    "torch",
    "tensorrt",
    "pynvml",
    "gpu_system_inspector",
    "subprocess",
    "socket",
    "urllib",
    "http",
    "requests",
}

# Core modules must stay free of I/O and optional GPU stacks (NFR-05 / DEC-M04-03).
PURE_MODULES = {
    "domain.py",
    "protocols.py",
    "errors.py",
    "__init__.py",
    "statistics.py",
    "workloads.py",
    "backends.py",
    "telemetry.py",
}


def _top_level_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def test_package_modules_never_import_forbidden_roots():
    for path in sorted(PACKAGE_ROOT.glob("*.py")):
        roots = _top_level_imports(path)
        bad = roots & FORBIDDEN_IMPORT_ROOTS
        assert not bad, f"{path.name} imports forbidden modules: {sorted(bad)}"


def test_domain_layer_imports_only_stdlib_and_package():
    allowed = {
        "__future__",
        "collections",
        "dataclasses",
        "datetime",
        "enum",
        "importlib",
        "math",
        "random",
        "statistics",
        "typing",
        "inference_bench",
    }
    # telemetry.py also uses collections.abc via typing imports already covered

    for name in PURE_MODULES:
        path = PACKAGE_ROOT / name
        roots = _top_level_imports(path)
        unexpected = {root for root in roots if root not in allowed}
        assert not unexpected, f"{name} unexpected imports: {sorted(unexpected)}"


def test_no_project01_string_dependency_in_source():
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        assert "gpu_system_inspector" not in text
        assert "inferforge-gpu" not in text


def test_init_and_core_do_not_import_optional_backends():
    """Shared import path must not pull optional CUDA/NVML adapters."""
    for name in (
        "__init__.py",
        "domain.py",
        "workloads.py",
        "statistics.py",
        "clock.py",
        "telemetry.py",
        "environment.py",
        "reporting.py",
        "comparison.py",
    ):
        text = (PACKAGE_ROOT / name).read_text(encoding="utf-8")
        assert "from inference_bench.pytorch_backend" not in text
        assert "import inference_bench.pytorch_backend" not in text
        assert "from inference_bench.nvml_telemetry" not in text
        assert "import inference_bench.nvml_telemetry" not in text
    # engine may reference resolve helpers but must not statically import pynvml/torch
    engine_roots = _top_level_imports(PACKAGE_ROOT / "engine.py")
    assert "pynvml" not in engine_roots
    assert "torch" not in engine_roots
    concurrency_roots = _top_level_imports(PACKAGE_ROOT / "concurrency.py")
    assert "pynvml" not in concurrency_roots
    assert "torch" not in concurrency_roots
    assert "socket" not in concurrency_roots
    for name in ("reporting.py", "comparison.py", "environment.py"):
        roots = _top_level_imports(PACKAGE_ROOT / name)
        assert "torch" not in roots
        assert "pynvml" not in roots
        assert "jsonschema" not in roots
