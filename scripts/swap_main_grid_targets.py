#!/usr/bin/env python3
"""Main-grid cell scores with the fuel MON targets swapped for two E. coli targets.

``fuel_benchtop__1`` and ``fuel_handheld__1`` (Motor Octane Number, 22
labelled spectra each, below the 50-spectrum floor) leave the main grid; ``ecoli_fermentation__0``
(Glucose) and ``ecoli_metabolites_dig4bio__1`` (Sodium Acetate) take their place. The scope itself
lives in
``configs/datasets/regression_study1_100target{,.targets}.json``.

Drops every row of the removed keys from ``--cells``, appends the new fits (repeat 0, the primary
recipes) in ``cell_scores.csv`` form, and checks that the result holds exactly the expected cells
of ``analyze_prep_effects_kfold._expected_cells`` (every model, primary recipe, target, fold).

    python scripts/swap_main_grid_targets.py \\
        --cells <cells before the swap>.csv --fold-scores <new fits>.csv --out <swapped cells>.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from analyze_prep_effects_kfold import _expected_cells  # noqa: E402
from build_kfold_jobspecs_study1 import DEFAULT_DATASET_LISTS  # noqa: E402
from build_revision_cell_scores import _cell_rows  # noqa: E402
from generate_prep_configs import PRIMARY_ANALYSIS_RECIPES  # noqa: E402

DROP = ["fuel_benchtop__1", "fuel_handheld__1"]
ADD = ["ecoli_fermentation__0", "ecoli_metabolites_dig4bio__1"]
FOLD = ["model", "recipe", "key", "repeat", "fold"]


def swap(cells: pd.DataFrame, folds: pd.DataFrame, expected: pd.DataFrame) -> pd.DataFrame:
    folds = folds[(folds["repeat"] == 0) & folds["recipe"].isin(PRIMARY_ANALYSIS_RECIPES)]
    assert set(folds["key"]) == set(ADD), sorted(set(folds["key"]))
    assert (folds["problem_type"] == "regression").all() and (folds["config"] == "c1").all()
    new = _cell_rows(folds)
    new["native_metric"], new["native_score"] = new["metric"], new["score"]
    assert set(DROP) <= set(cells["key"]), "a removed key is not in the input"
    assert not set(ADD) & set(cells["key"]), "an added key is already in the input"
    out = pd.concat([cells[~cells["key"].isin(DROP)], new[cells.columns]], ignore_index=True)
    assert not out.duplicated(FOLD).any()
    have = out[FOLD].merge(expected[FOLD], on=FOLD, how="outer", indicator=True)
    extra, missing = (have["_merge"] == "left_only").sum(), (have["_merge"] == "right_only").sum()
    assert extra == 0 and missing == 0, f"{extra} cells outside the scope, {missing} expected cells missing"
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", type=Path, required=True)
    ap.add_argument("--fold-scores", type=Path, required=True, help="extract_kfold_fold_scores.py output")
    ap.add_argument("--models", type=Path, default=REPO_ROOT / "configs/models/study1_active.json")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    cells = pd.read_csv(args.cells, low_memory=False)
    folds = pd.read_csv(args.fold_scores, low_memory=False)
    models = json.loads(args.models.read_text())
    meta = json.loads((REPO_ROOT / "configs/dataset_metadata.json").read_text())
    expected = _expected_cells(models, meta, [str(REPO_ROOT / p) for p in DEFAULT_DATASET_LISTS])
    out = swap(cells, folds, expected)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"{len(cells)} rows in, {int(cells['key'].isin(DROP).sum())} dropped ({', '.join(DROP)}), "
          f"{len(out) - len(cells) + int(cells['key'].isin(DROP).sum())} added ({', '.join(ADD)}); "
          f"{len(out)} rows, {out['key'].nunique()} targets -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
