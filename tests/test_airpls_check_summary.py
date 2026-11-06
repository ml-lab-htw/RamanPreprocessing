"""airpls_check_summary: scope restriction and the statistics quoted in the theory appendix."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from airpls_check_summary import current_scope, summarise  # noqa: E402


def _rows(dataset: str, target: int, printed: float, corrected: float) -> list[dict]:
    return [dict(dataset=dataset, target_idx=target, task="regression", model="PLS", arm=a, score=s)
            for a, s in [("airpls_snv_printed", printed), ("airpls_snv_corrected", corrected)]]


def test_scope_drops_fuel_mon_and_keeps_new_targets_only() -> None:
    old = pd.DataFrame(_rows("fuel_benchtop", 0, 1, 1) + _rows("fuel_benchtop", 1, 1, 1))
    new = pd.DataFrame(_rows("ecoli_fermentation", 0, 1, 1) + _rows("ecoli_fermentation", 1, 1, 1))
    got = set(zip(*[current_scope(old, new)[c] for c in ("dataset", "target_idx")]))
    assert got == {("fuel_benchtop", 0), ("ecoli_fermentation", 0)}


def test_summary_statistics() -> None:
    s = summarise(pd.DataFrame(_rows("a", 0, 1.0, 1.1) + _rows("b", 0, 1.0, 0.8)), n_boot=50)
    assert s["n_configs"] == 2 and s["share_reference_better"] == 0.5
    assert s["max_abs_pct"] == pytest.approx(20) and s["max_dataset"] == "b"
    assert s["mean_log_ratio"] == pytest.approx((np.log(1.1) + np.log(0.8)) / 2)
