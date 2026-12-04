import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from absolute_performance import pooled_q2  # noqa: E402


def _folds(ys):
    return pd.DataFrame({"n_test": [len(y) for y in ys], "y_test_mean": [np.mean(y) for y in ys],
                         "y_test_sd": [np.std(y) for y in ys]}, index=pd.Index(range(len(ys)), name="fold"))


def test_q2_equals_pooled_r2_of_out_of_fold_predictions():
    rng = np.random.default_rng(0)
    ys = [rng.normal(size=6), rng.normal(3, 2, size=5), rng.normal(1, 4, size=3)]
    ps = [y + rng.normal(scale=0.7, size=len(y)) for y in ys]
    rmse = pd.Series([np.sqrt(np.mean((y - p) ** 2)) for y, p in zip(ys, ps)], index=_folds(ys).index)
    y, p = np.concatenate(ys), np.concatenate(ps)
    assert pooled_q2(rmse, _folds(ys)) == pytest.approx(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def test_predicting_the_overall_mean_scores_zero():
    ys = [np.array([1.0, 2.0, 3.0]), np.array([5.0, 9.0]), np.array([0.0, 4.0, 4.0, 8.0])]
    m = np.concatenate(ys).mean()
    rmse = pd.Series([np.sqrt(np.mean((y - m) ** 2)) for y in ys], index=_folds(ys).index)
    assert pooled_q2(rmse, _folds(ys)) == pytest.approx(0.0)


def test_missing_fold_fails():
    ys = [np.array([1.0, 2.0]), np.array([3.0, 5.0])]
    with pytest.raises(AssertionError):
        pooled_q2(pd.Series([0.1], index=pd.Index([0], name="fold")), _folds(ys))
