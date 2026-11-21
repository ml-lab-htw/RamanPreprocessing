"""analyze_study1_native_effects.model_gap: distance to each target's best configuration (the
paper's cross-model measure) under none, the model's best recipe and the oracle."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import analyze_study1_native_effects as a  # noqa: E402


def test_regression_and_classification_gaps(monkeypatch):
    monkeypatch.setattr(a, "global_recipe", lambda cfg, task: "snv")
    rows = []
    for key in ["t1", "t2"]:
        # regression: M1 none 2.0, snv 1.5; M2 none 1.0 (best), snv 1.2
        rows += [dict(task_type="regression", key=key, model="M1", recipe="none", score=2.0),
                 dict(task_type="regression", key=key, model="M1", recipe="snv", score=1.5),
                 dict(task_type="regression", key=key, model="M2", recipe="none", score=1.0),
                 dict(task_type="regression", key=key, model="M2", recipe="snv", score=1.2)]
        rows += [dict(task_type="classification", key=key, model="M1", recipe="none", score=0.6),
                 dict(task_type="classification", key=key, model="M1", recipe="snv", score=0.7),
                 dict(task_type="classification", key=key, model="M2", recipe="none", score=0.9),
                 dict(task_type="classification", key=key, model="M2", recipe="snv", score=0.8)]
    cfg = pd.DataFrame(rows)
    monkeypatch.setattr(a, "FAMILY", {"M1": "F", "M2": "F"})
    fixed = {("regression", "M1"): "snv", ("regression", "M2"): "none",
             ("classification", "M1"): "snv", ("classification", "M2"): "none"}
    g = a.model_gap(cfg, fixed).set_index(["task_type", "model"])
    assert g.loc[("regression", "M1"), "gap_none_median_pct"] == pytest.approx(100.0)
    assert g.loc[("regression", "M1"), "gap_fixed_best_median_pct"] == pytest.approx(50.0)
    assert g.loc[("regression", "M1"), "gap_oracle_median_pct"] == pytest.approx(50.0)
    assert g.loc[("regression", "M2"), "gap_fixed_best_median_pct"] == pytest.approx(0.0)
    assert g.loc[("regression", "M1"), "gap_all_median_pct"] == pytest.approx(75.0)
    assert g.loc[("classification", "M1"), "gap_fixed_best_median_pct"] == pytest.approx(20.0)  # pp below best
    assert g.loc[("classification", "M2"), "gap_oracle_median_pct"] == pytest.approx(0.0)
