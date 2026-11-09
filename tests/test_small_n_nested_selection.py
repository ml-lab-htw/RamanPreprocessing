"""analyze_small_n_study._per_dataset_selection with nested=True: each held-out fold's recipe is
picked by that fold's own validation score, not by the other two folds' test scores."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_small_n_study as s9  # noqa: E402


def _folds() -> pd.DataFrame:
    # RMSE (lower better). Test scores favour `a` on every fold; validation favours `b` on fold 0
    # and ties `none` with `a` on fold 1 (tie -> none).
    test = {"none": [3.0, 3.0, 3.0], "a": [1.0, 1.0, 1.0], "b": [2.0, 2.0, 2.0]}
    val = {"none": [3.0, 1.0, 3.0], "a": [2.0, 1.0, 1.0], "b": [1.0, 2.0, 2.0]}
    return pd.DataFrame([{"model": "M", "key": "d__0", "dataset": "d", "repeat": 0, "fold": f,
                          "recipe": r, "score": test[r][f], "val_score": val[r][f]}
                         for r in test for f in range(3)])


def test_nested_picks_by_fold_validation_score() -> None:
    folds = _folds()
    long = folds.groupby(["model", "key", "recipe"], as_index=False)["score"].mean()
    nested = s9._per_dataset_selection(folds, long, {"M": "a"}, False, 1e-6, nested=True).iloc[0]
    assert nested["selected_recipes"] == "b;none;a"
    assert nested["selected_score"] == (2.0 + 3.0 + 1.0) / 3
    two = s9._per_dataset_selection(folds, long, {"M": "a"}, False, 1e-6).iloc[0]
    assert two["selected_recipes"] == "a;a;a"
