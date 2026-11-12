"""--pred-metrics handling of scripts/analyze_study1_native_effects.py: missing files fail loudly."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_study1_native_effects import pred_metrics_paths  # noqa: E402


def test_missing_file_raises(tmp_path):
    present = tmp_path / "a.csv"
    present.write_text("x\n")
    with pytest.raises(FileNotFoundError, match="b.csv"):
        pred_metrics_paths([present, tmp_path / "b.csv"])


def test_present_and_empty_lists_pass_through(tmp_path):
    present = tmp_path / "a.csv"
    present.write_text("x\n")
    assert pred_metrics_paths([present]) == [present]
    assert pred_metrics_paths([]) == []
