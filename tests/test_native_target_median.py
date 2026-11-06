"""_target_row: Fig. 5's target-level summary (median over models, then over targets)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_study1_native_effects import Boot, _target_row  # noqa: E402


def test_target_medians_weight_targets_not_pairs() -> None:
    # target a has five models, b and c one each: a pair-level median would follow a
    v = {"a": [-0.5] * 5, "b": [0.1], "c": [0.2]}
    df = pd.DataFrame([dict(dataset=k, key=k, model=f"m{i}", x=x) for k, xs in v.items() for i, x in enumerate(xs)])
    r = _target_row(Boot(200, 0), df, "x")
    assert r["n_targets"] == 3
    assert r["target_median_pct"] == pytest.approx(100 * (np.exp(0.1) - 1))
    assert r["target_share_worse_than_none"] == pytest.approx(2 / 3)


def test_figure_points_are_target_medians_over_models() -> None:
    from plot_study1_native import target_medians
    pairs = pd.DataFrame([dict(n_lo=50, dataset="d", key=k, model=m, r=v)
                          for k, vs in (("a", [0.1, 0.2, 0.9]), ("b", [-0.4, -0.2, 0.0])) for m, v in enumerate(vs)])
    assert target_medians(pairs, ["r"]).set_index("key")["r"].to_dict() == {"a": 0.2, "b": -0.2}
