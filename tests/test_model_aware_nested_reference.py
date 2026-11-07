"""model_aware_nested_reference.nested_scores picks by the inner validation score per fold and scores
the pick with that fold's within-model test score."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from model_aware_nested_reference import nested_scores  # noqa: E402

RECIPES = ["msc", "none", "snv"]


def _D(T):
    return dict(keys=["d__0"], models=["PLS"], recipes=RECIPES, T=np.asarray(T, dtype=float))


def _rows(task, fold, val):
    return [{"model": "PLS", "key": "d__0", "fold": fold, "recipe": r, "val_score": v, "task_type": task}
            for r, v in zip(RECIPES, val)]


def test_regression_pick_follows_validation_not_test():
    # T[key, model, recipe, fold]: within-model test scores. On every fold msc is best on test,
    # but the validation RMSE (lower = better) picks snv, none, snv.
    T = [[[[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.4, 0.2, 0.6]]]]
    rows = _rows("regression", 0, [2.0, 1.5, 1.0]) + _rows("regression", 1, [2.0, 1.0, 1.5]) \
        + _rows("regression", 2, [2.0, 1.5, 1.0])
    out = nested_scores(_D(T), pd.DataFrame(rows))
    assert np.isclose(out["score"].iloc[0], np.mean([0.4, 0.0, 0.6]))


def test_classification_higher_validation_wins():
    T = [[[[0.2, 0.2, 0.2], [0.0, 0.0, 0.0], [0.9, 0.9, 0.9]]]]
    rows = sum((_rows("classification", f, [0.6, 0.5, 0.8]) for f in range(3)), [])
    out = nested_scores(_D(T), pd.DataFrame(rows))
    assert np.isclose(out["score"].iloc[0], 0.9)


def test_missing_fold_fails_loudly():
    T = [[[[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]]]
    rows = _rows("regression", 0, [1.0, 2.0, 3.0]) + _rows("regression", 1, [1.0, 2.0, 3.0])
    with pytest.raises(AssertionError):
        nested_scores(_D(T), pd.DataFrame(rows))
