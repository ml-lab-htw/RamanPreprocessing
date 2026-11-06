"""nested_pairs picks the recipe by the inner validation score, never by the test score."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_study1_native_effects import nested_pairs  # noqa: E402


def _fold(task, fold, val, test):
    return [{"task_type": task, "model": "PLS", "dataset": "d", "key": "d__0", "fold": fold,
             "recipe": r, "val_score": v, "score": t} for r, v, t in zip(["none", "snv", "msc"], val, test)]


def test_regression_pick_follows_validation_not_test():
    # Fold 0: snv best on validation but worse on test than msc; the pick must be snv.
    rows = _fold("regression", 0, [2.0, 1.0, 1.5], [2.0, 1.8, 1.0])
    # Fold 1: msc best on validation.
    rows += _fold("regression", 1, [2.0, 1.5, 1.0], [2.0, 1.0, 1.6])
    out = nested_pairs(pd.DataFrame(rows))
    expected = np.mean([np.log(1.8) - np.log(2.0), np.log(1.6) - np.log(2.0)])
    assert len(out) == 1
    assert np.isclose(out["nested"].iloc[0], expected)


def test_classification_higher_validation_wins():
    rows = _fold("classification", 0, [0.5, 0.9, 0.7], [0.5, 0.6, 0.8])
    out = nested_pairs(pd.DataFrame(rows))
    assert np.isclose(out["nested"].iloc[0], -(0.6 - 0.5))  # internal scale: negative = better
