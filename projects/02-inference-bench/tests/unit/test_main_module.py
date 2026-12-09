"""Cover ``python -m inference_bench`` entry."""

from __future__ import annotations

import runpy
import sys

import pytest


def test_module_main_version(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["inference_bench", "version"])
    with pytest.raises(SystemExit) as excinfo:
        runpy.run_module("inference_bench", run_name="__main__")
    assert excinfo.value.code == 0
    assert "inferforge-bench" in capsys.readouterr().out
