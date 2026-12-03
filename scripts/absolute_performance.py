#!/usr/bin/env python3
"""Absolute performance per benchmark target: how well each target is
predicted at all, next to the relative effects the paper reports.

Regression: RMSE / SD of the test targets per outer fold, averaged over the three folds (1 = the
error of predicting the test mean), and R^2 = 1 - (RMSE / SD)^2 of that average, for the best model
without preprocessing and for the best configuration (model and recipe) of the target. Classification:
balanced accuracy of the same two configurations and the chance level 1 / K (K classes in the test
folds). Also the median model without preprocessing: the median over models of each model's
fold-averaged R^2 or balanced accuracy (``r2_median_none``, ``ba_median_none``). "Best" is chosen on the mean score over the three folds, as everywhere in the paper.

Inputs: ``results/main_grid/fold_scores.csv.gz`` (repeat 0), its ``analysis/degenerate_pools.csv`` and
``results/main_grid/target_spread.csv`` (mean, SD and classes of the test targets per outer fold, read from
the fits). Output: ``results/main_grid/native_effects/absolute_performance.csv``.

    python scripts/absolute_performance.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_prep_effects_kfold import drop_degenerate  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--main-grid", type=Path, default=ROOT / "results/main_grid")
    ap.add_argument("--spread", type=Path, default=ROOT / "results/main_grid/target_spread.csv")
    a = ap.parse_args()
    cells = pd.read_csv(a.main_grid / "fold_scores.csv.gz", low_memory=False)
    cells = drop_degenerate(cells[cells["repeat"] == 0], a.main_grid / "analysis" / "degenerate_pools.csv")
    spread = pd.read_csv(a.spread)
    rows = []
    for (task, ds, key), g in cells.groupby(["task_type", "dataset", "key"]):
        reg = task == "regression"
        mean = g.groupby(["model", "recipe"])["score"].mean()
        best_all = mean.idxmin() if reg else mean.idxmax()
        raw = mean.xs("none", level="recipe")
        best_none = (raw.idxmin() if reg else raw.idxmax(), "none")
        s = spread[spread["key"] == key].set_index("fold")
        assert len(s) == 3, key
        row = {"task_type": task, "dataset": ds, "key": key, "n_test_total": int(s["n_test"].sum()),
               "best_none_model": best_none[0], "best_model": best_all[0], "best_recipe": best_all[1]}
        for name, (m, r) in (("none", best_none), ("best", best_all)):
            f = g[(g["model"] == m) & (g["recipe"] == r)].set_index("fold")["score"]
            if reg:
                rel = float((f / s.loc[f.index, "y_test_sd"]).mean())
                row.update({f"rel_rmse_{name}": rel, f"r2_{name}": 1.0 - rel ** 2})
            else:
                row[f"ba_{name}"] = float(f.mean())
        raw_folds = g[g["recipe"] == "none"].set_index("fold")
        if reg:
            rel_m = (raw_folds["score"] / s.loc[raw_folds.index, "y_test_sd"]).groupby(raw_folds["model"]).mean()
            row["r2_median_none"] = float((1.0 - rel_m ** 2).median())
        else:
            row["ba_median_none"] = float(raw.median())
        if not reg:
            row["chance_ba"] = 1.0 / int(s["n_classes_test"].max())
        rows.append(row)
    out = pd.DataFrame(rows).sort_values(["task_type", "key"], ascending=[False, True])
    path = a.main_grid / "native_effects/absolute_performance.csv"
    out.to_csv(path, index=False)
    r, c = out[out.task_type == "regression"], out[out.task_type == "classification"]
    print(f"regression: {len(r)} targets, median R^2 best {r.r2_best.median():.2f} (none {r.r2_none.median():.2f}), "
          f"R^2 < 0.5 at best: {(r.r2_best < 0.5).sum()}", flush=True)
    print(f"classification: {len(c)} targets, median BA best {c.ba_best.median():.3f} (none {c.ba_none.median():.3f}), "
          f"within 10 pp of chance at best: {(c.ba_best - c.chance_ba < 0.10).sum()} -> {path}", flush=True)


if __name__ == "__main__":
    main()
