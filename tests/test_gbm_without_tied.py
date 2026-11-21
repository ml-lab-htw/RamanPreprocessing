"""gbm_without_tied: ``all`` adds the dropped all-tied GBM targets back as zero changes."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_study1_native_effects import Boot, gbm_without_tied  # noqa: E402

RULES = ["snv", "fixed_best", "nested", "per_task"]


def test_all_adds_tied_targets_as_zeros(tmp_path):
    pd.DataFrame([
        {"model": "GBM", "key": "t__0", "dataset": "t", "task_type": "regression", "n_recipes": 26, "score": 1.0},
        {"model": "GBM", "key": "t__1", "dataset": "t", "task_type": "regression", "n_recipes": 26, "score": 1.0},
        {"model": "SVM", "key": "y__0", "dataset": "y", "task_type": "regression", "n_recipes": 26, "score": 1.0},
    ]).to_csv(tmp_path / "degenerate_pools.csv", index=False)
    pd.DataFrame([{"task_type": "regression", "model": "GBM", "fixed_best_recipe": "prep_ensemble"}]).to_csv(
        tmp_path / "oracle_vs_used.csv", index=False)
    # two untied targets, every rule a log RMSE ratio of -0.2 (lower error)
    pd.DataFrame([{"model": "GBM", "dataset": d, "key": f"{d}__0", **{r: -0.2 for r in RULES}} for d in ("a", "b")]
                 + [{"model": "RF", "dataset": "a", "key": "a__0", **{r: 5.0 for r in RULES}}]).to_csv(
        tmp_path / "selection_pairs_regression.csv", index=False)
    r = gbm_without_tied(tmp_path, tmp_path, Boot(50, 0)).set_index("subset")
    assert r.loc["without_tied", "n_targets"] == 2 and r.loc["all", "n_targets"] == 4
    assert (r["n_tied"] == 2).all()
    pct = 100 * (np.exp(-0.2) - 1)
    assert np.isclose(r.loc["without_tied", "fixed_best_median_pct"], pct)
    # median of (-0.2, -0.2, 0, 0) is -0.1; target-weighted mean is -0.1 too
    assert np.isclose(r.loc["all", "fixed_best_median_pct"], 100 * (np.exp(-0.1) - 1))
    assert np.isclose(r.loc["all", "per_task_dsw_pct"], 100 * (np.exp(-0.1) - 1))
