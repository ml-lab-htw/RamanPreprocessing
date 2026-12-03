import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from merge_small_data_targets import merge, merged_regression_targets  # noqa: E402

FOLD = ["model", "recipe", "key", "repeat", "fold"]
COLS = FOLD + ["dataset", "target_idx", "task_name", "task_type", "metric", "score", "native_metric",
               "native_score", "mtime", "source_rel_path", "time_infer_s"]


def _rows(keys, task="regression"):
    rows = [dict(model="PLS", recipe=r, key=k, repeat=0, fold=f, dataset=k.rsplit("__", 1)[0],
                 target_idx=int(k.rsplit("__", 1)[1]), task_name=k, task_type=task, metric="rmse", score=1.0,
                 native_metric="rmse", native_score=1.0, mtime=0.0, source_rel_path=None, time_infer_s=None)
            for k in keys for r in ("none", "snv") for f in range(3)]
    return pd.DataFrame(rows)[COLS]


def test_targets_union_keeps_benchmark_and_adds_small_data():
    bench = {"regression": {"fuel_benchtop": [0, 2]}, "classification": {"x": [0]}}
    tiny = {"regression": {"fuel_benchtop": [1], "acetic_acid_species": [0, 1]}, "classification": {}}
    assert merged_regression_targets(bench, tiny) == {"acetic_acid_species": [0, 1], "fuel_benchtop": [0, 1, 2]}


def test_merge_appends_small_cells_and_checks_completeness():
    cells = _rows(["a__0"])
    small = _rows(["b__0"]).drop(columns=["target_idx", "task_name", "native_metric", "native_score", "mtime",
                                          "source_rel_path", "time_infer_s"])
    expected = _rows(["a__0", "b__0"])[FOLD]
    out = merge(cells, small, expected)
    assert len(out) == 12 and set(out["key"]) == {"a__0", "b__0"}
    assert (out.loc[out.key == "b__0", "native_score"] == 1.0).all()
    assert (out.loc[out.key == "b__0", "task_name"] == "b__0").all()


def test_merge_fails_on_missing_or_duplicate_cells():
    cells = _rows(["a__0"])
    small = _rows(["b__0"])
    with pytest.raises(AssertionError):
        merge(cells, small.iloc[:-1], _rows(["a__0", "b__0"])[FOLD])  # one expected cell missing
    with pytest.raises(AssertionError):
        merge(cells, _rows(["a__0"]), _rows(["a__0"])[FOLD])  # small-data target already present


def test_validation_rows_get_their_fold_size():
    from merge_small_data_targets import val_with_sizes
    val = pd.DataFrame({"key": ["b__0"] * 2, "fold": [0, 1], "repeat": [0, 0], "val_score": [1.0, 2.0]})
    spread = pd.DataFrame({"key": ["b__0"] * 2, "fold": [0, 1], "n_test": [5, 4]})
    assert val_with_sizes(val, spread)["n_test"].tolist() == [5, 4]
    with pytest.raises(AssertionError):
        val_with_sizes(val, spread.iloc[:1])
