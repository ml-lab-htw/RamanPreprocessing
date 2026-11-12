"""Sparse (relaxed elastic-net) recipe router in scripts/select_recipe_model_aware.py."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from select_recipe_model_aware import SPARSE_BUDGETS, _kept_columns, _sparse_ridge  # noqa: E402


def test_sparse_ridge_respects_budget_and_finds_the_signal():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 40))
    W = np.zeros((40, 23)); W[[3, 17], :] = rng.normal(size=(2, 23))
    Y = X @ W + 0.05 * rng.normal(size=(80, 23))
    for budget in SPARSE_BUDGETS:  # supports exist only for these budgets
        pred, S = _sparse_ridge(X[:60], Y[:60], X[60:], budget)
        assert pred.shape == (20, 23)
        assert 0 < len(S) <= budget
        assert {3, 17} <= set(S)


def test_kept_columns_matches_prep():
    from select_recipe_from_descriptors import _prep

    X = np.random.default_rng(1).normal(size=(30, 6))
    X[:, 1] = np.nan          # all missing
    X[:, 4] = 2.0             # constant
    X[0, 2] = np.inf          # non-finite cell, column kept
    Xtr, _ = _prep(X, X)
    assert list(_kept_columns(X)) == [0, 2, 3, 5]
    assert Xtr.shape[1] == 4
