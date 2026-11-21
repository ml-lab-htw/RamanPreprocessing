#!/usr/bin/env python3
"""Tuned-model check in the native change: per model, the best recipe (lowest median change against
``none`` over targets: log RMSE ratio, minus the balanced-accuracy difference) and its median distance
to each target's best configuration (% RMSE above it, pp of balanced accuracy below it), as
``native_effects/model_gap.csv`` defines it, for the main grid's default fits and the tuned fits on the
same targets. The all-tied pools of each analysis's ``degenerate_pools.csv`` are dropped.

    python scripts/design_arm_native.py   # -> results/design_checks/tuned_models/comparison/native_best_recipes.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(__file__).resolve().parents[1] / "results/design_checks/tuned_models"
ARMS = {"main_grid": ("main_grid_fold_scores.csv.gz", "main_grid_analysis"), "A": ("fold_scores.csv.gz", "analysis")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=D / "comparison/native_best_recipes.csv")
    args = ap.parse_args()
    out = {}
    for n, (scores, analysis) in ARMS.items():
        c = pd.read_csv(D / scores, low_memory=False)
        c = c[c["repeat"].eq(0)]
        deg = pd.read_csv(D / analysis / "degenerate_pools.csv")
        c = c.merge(deg[["model", "key"]].assign(_d=1), on=["model", "key"], how="left")
        c = c[c["_d"].isna()]
        cfg = c.groupby(["task_type", "model", "recipe", "key"], as_index=False)["score"].mean()
        rows = []
        for task, d in cfg.groupby("task_type"):
            reg = task == "regression"
            nn = d[d.recipe == "none"].set_index(["model", "key"])["score"]
            ch = d.join(nn.rename("none"), on=["model", "key"])
            ch["chg"] = np.log(ch.score / ch.none) if reg else -(ch.score - ch.none)  # lower = better
            med = ch.groupby(["model", "recipe"]).chg.median()
            best = med.groupby(level=0).idxmin().map(lambda t: t[1])
            b = d.groupby("key").score.min() if reg else d.groupby("key").score.max()
            d = d.assign(gap=(d.score / d.key.map(b) - 1) if reg else (d.key.map(b) - d.score))
            for m, r in best.items():
                g = d[(d.model == m) & (d.recipe == r)]
                rows.append({"task_type": task, "model": m, "best": r, "gap_best_pct": 100 * g.gap.median(),
                             "gap_none_pct": 100 * d[(d.model == m) & (d.recipe == "none")].gap.median(), "n": g.key.nunique()})
        out[n] = pd.DataFrame(rows).set_index(["task_type", "model"])
    t = out["main_grid"].join(out["A"], rsuffix="_A", how="inner")
    t.reset_index().to_csv(args.out, index=False)
    pd.set_option("display.width", 250)
    print(t.round(1).to_string())
    for task, g in t.groupby(level=0):
        ch = g[g["best"] != g["best_A"]]
        print(task, "best recipe changed for", len(ch), "of", len(g), "models:", ch[["best", "best_A"]].values.tolist())


if __name__ == "__main__":
    main()
