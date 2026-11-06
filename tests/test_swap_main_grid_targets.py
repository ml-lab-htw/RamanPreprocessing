"""Main-grid scope after the 2026-11-06 target swap (fuel MON out, two E. coli targets in)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from analyze_prep_effects_kfold import FRAMEWORK_BY_MODEL, _expected_cells  # noqa: E402
from build_kfold_jobspecs_study1 import DEFAULT_DATASET_LISTS, dataset_targets  # noqa: E402
import swap_main_grid_targets as smg  # noqa: E402

META = json.loads((REPO_ROOT / "configs/dataset_metadata.json").read_text())
LISTS = [str(REPO_ROOT / p) for p in DEFAULT_DATASET_LISTS]


def test_scope_is_100_targets_after_swap() -> None:
    t = dataset_targets(LISTS, META, None)
    keys = {f"{d}__{i}" for d, i, _ in t}
    assert len(t) == len(keys) == 100
    assert sum(task == "Regression" for _, _, task in t) == 86
    assert len({d for d, _, _ in t}) == 44
    assert not set(smg.DROP) & keys
    assert set(smg.ADD) <= keys
    assert sum(k.startswith("fuel_") for k in keys) == 22


def test_sidecar_rejects_unknown_dataset(tmp_path: Path) -> None:
    (tmp_path / "l.json").write_text(json.dumps(["fuel_benchtop"]))
    (tmp_path / "l.targets.json").write_text(json.dumps({"targets": {"ecoli_fermentation": [0]}}))
    with pytest.raises(KeyError):
        dataset_targets([str(tmp_path / "l.json")], META, None)


def _toy(tmp_path: Path):
    """One model, two recipes, a list with one fuel and one E. coli dataset."""
    (tmp_path / "r.json").write_text(json.dumps(["ecoli_fermentation", "fuel_benchtop"]))
    (tmp_path / "r.targets.json").write_text(json.dumps(
        {"targets": {"ecoli_fermentation": [0], "fuel_benchtop": [0]}}))
    expected = _expected_cells(["PLS"], META, [str(tmp_path / "r.json")])
    return expected[expected["recipe"].isin(["none", "snv"])]


def _cells(keys: list[str], cols: list[str]) -> pd.DataFrame:
    rows = [{"model": "PLS", "recipe": r, "key": k, "repeat": 0, "fold": f}
            for k in keys for r in ["none", "snv"] for f in range(3)]
    return pd.DataFrame(rows).reindex(columns=cols)


def _folds(keys: list[str]) -> pd.DataFrame:
    rows = [{"framework": FRAMEWORK_BY_MODEL["PLS"], "recipe": r, "key": k, "repeat": 0, "fold": f,
             "rel_path": f"x/{k}/{r}/0_{f}/results.pkl", "mtime": 0.0, "problem_type": "regression",
             "metric": "rmse", "score": 1.0, "n_bag_folds": 3, "time_train_s": 1.0,
             "constant_prediction": False, "err": None, "config": "c1"}
            for k in keys for r in ["none", "snv"] for f in range(3)]
    return pd.DataFrame(rows)


def test_swap_drops_fuel_mon_and_adds_ecoli(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(smg, "DROP", ["fuel_benchtop__1"])
    monkeypatch.setattr(smg, "ADD", ["ecoli_fermentation__0"])
    expected = _toy(tmp_path)
    cols = ["model", "recipe", "dataset", "target_idx", "key", "repeat", "fold", "rel_path", "mtime",
            "task_type", "metric", "score", "n_bag_folds", "time_train_s", "time_infer_s",
            "constant_prediction", "task_name", "source_rel_path", "native_metric", "native_score"]
    cells = _cells(["fuel_benchtop__0", "fuel_benchtop__1"], cols)
    out = smg.swap(cells, _folds(["ecoli_fermentation__0"]), expected)
    assert sorted(out["key"].unique()) == ["ecoli_fermentation__0", "fuel_benchtop__0"]
    assert len(out) == 12
    new = out[out["key"] == "ecoli_fermentation__0"]
    assert (new["native_metric"] == "rmse").all()
    assert new["rel_path"].str.startswith(f"{FRAMEWORK_BY_MODEL['PLS']}_c1_BAG_L1__recipe_").all()


def test_swap_fails_on_missing_fold(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(smg, "DROP", ["fuel_benchtop__1"])
    monkeypatch.setattr(smg, "ADD", ["ecoli_fermentation__0"])
    expected = _toy(tmp_path)
    cells = _cells(["fuel_benchtop__0", "fuel_benchtop__1"], ["model", "recipe", "key", "repeat", "fold"])
    folds = _folds(["ecoli_fermentation__0"]).iloc[1:]
    with pytest.raises(AssertionError, match="missing"):
        smg.swap(cells, folds, expected)
