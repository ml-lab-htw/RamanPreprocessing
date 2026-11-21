"""airpls_check_summary: scope restriction and the statistics quoted in the theory appendix."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from airpls_check_summary import current_scope, summarise  # noqa: E402


def _rows(dataset: str, target: int, printed: float, corrected: float, task: str = "regression") -> list[dict]:
    return [dict(dataset=dataset, target_idx=target, task=task, model="PLS", arm=a, score=s)
            for a, s in [("airpls_snv_printed", printed), ("airpls_snv_corrected", corrected)]]


def test_scope_drops_fuel_mon_and_out_of_scope_classification() -> None:
    """104-target scope: the fuel MON target (__1) is small data, head_neck_cancer is provider-
    preprocessed; classification rows are restricted too."""
    old = pd.DataFrame(_rows("fuel_benchtop", 0, 1, 1) + _rows("fuel_benchtop", 1, 1, 1)
                       + _rows("head_neck_cancer", 0, 1, 1, "classification")
                       + _rows("alzheimer", 0, 1, 1, "classification"))
    new = pd.DataFrame(_rows("chlorinated_samples", 0, 1, 1, "classification"))
    got = set(zip(*[current_scope(old, [new])[c] for c in ("dataset", "target_idx")]))
    assert got == {("fuel_benchtop", 0), ("alzheimer", 0), ("chlorinated_samples", 0)}


def test_a_dataset_comes_from_the_first_file_that_scored_it() -> None:
    old = pd.DataFrame(_rows("fuel_benchtop", 0, 1.0, 1.0))
    first = pd.DataFrame(_rows("chlorinated_samples", 0, 1.0, 1.1, "classification"))
    second = pd.DataFrame(_rows("chlorinated_samples", 0, 1.0, 9.9, "classification")
                          + _rows("fuel_benchtop", 0, 1.0, 9.9))
    got = current_scope(old, [first, second])
    assert len(got) == 4 and got.score.max() == pytest.approx(1.1)


def test_summary_statistics() -> None:
    s = summarise(pd.DataFrame(_rows("a", 0, 1.0, 1.1) + _rows("b", 0, 1.0, 0.8)), n_boot=50)
    assert s["n_configs"] == 2 and s["share_reference_better"] == 0.5
    assert s["max_abs_pct"] == pytest.approx(20) and s["max_dataset"] == "b"
    assert s["median_log_ratio"] == pytest.approx((np.log(1.1) + np.log(0.8)) / 2)   # median of two values
