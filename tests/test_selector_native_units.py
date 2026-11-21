"""Recipe selectors in native units: per-fold gains against none, a cap on the training copy
only, and the conversion to % RMSE / pp."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import select_recipe_from_descriptors as ml  # noqa: E402
import select_recipe_model_aware as ma  # noqa: E402


def _cells() -> pd.DataFrame:
    """Two targets (regression rmse, classification balanced accuracy), one model, three folds."""
    base = [("r__0", "r", "regression", "rmse", "none", 2.0), ("r__0", "r", "regression", "rmse", "snv", 1.0),
            ("r__0", "r", "regression", "rmse", "lvse", 2.0 * 1000),                # a 1000-fold blow-up
            ("c__0", "c", "classification", "balanced_accuracy", "none", 0.6),
            ("c__0", "c", "classification", "balanced_accuracy", "snv", 0.7),
            ("c__0", "c", "classification", "balanced_accuracy", "lvse", 0.5)]
    rows = [r + (f,) for f in range(3) for r in base]
    return pd.DataFrame([dict(key=k, dataset=d, task_type=t, metric=m, recipe=r, score=s, fold=f, model="PLS",
                              repeat=0, time_train_s=1.0) for k, d, t, m, r, s, f in rows])


def test_fold_gain_is_minus_log_ratio_or_pp_difference():
    c = _cells()
    g = ml.fold_gain(c).groupby([c.key, c.recipe]).mean()
    assert g[("r__0", "none")] == 0 and g[("c__0", "none")] == 0
    assert g[("r__0", "snv")] == pytest.approx(np.log(2))            # RMSE halved
    assert g[("c__0", "snv")] == pytest.approx(0.1)                  # +10 pp
    assert g[("r__0", "lvse")] == pytest.approx(-np.log(1000))


def test_cap_only_in_the_training_copy(tmp_path):
    c = _cells()
    c.to_csv(tmp_path / "cells.csv", index=False)
    D = ma.load_tensor(tmp_path / "cells.csv", ROOT / "configs/models/model_metadata.json")
    k, r = D["keys"].index("r__0"), D["recipes"].index("lvse")
    assert D["Y"][k, 0, r] == pytest.approx(-np.log(1000))           # scored uncapped
    assert D["Ytrain"][k, 0, r] == pytest.approx(-ml.CAP)            # trained on the cap
    kc = D["keys"].index("c__0")
    np.testing.assert_allclose(D["Ytrain"][kc], D["Y"][kc])          # classification never reaches the cap


def test_points_conversion_and_interval_order():
    assert ml.points(np.log(2), "regression") == pytest.approx(-50.0)   # gain log 2 = RMSE halved
    assert ml.points(0.1, "classification") == pytest.approx(10.0)
    lo, hi = ml.points_ci(-0.1, 0.2, "regression")
    assert lo < hi and lo == pytest.approx(100 * (np.exp(-0.2) - 1))
    r = ml.with_points(dict(mean=0.1, vs_x=0.05, vs_x_lo=0.0, vs_x_hi=0.1), "classification")
    assert (r["mean_pts"], r["vs_x_pts"], r["vs_x_lo_pts"], r["vs_x_hi_pts"]) == pytest.approx((10, 5, 0, 10))
