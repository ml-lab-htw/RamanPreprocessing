#!/usr/bin/env python
"""Do the tree ensembles' regression results depend on the airPLS form?

RF, XGB and GBM were refitted with the reference-code airPLS weight update under ``airpls_snv`` and
``prep_ensemble`` on 84 of the 86 regression targets (``fold_scores.csv.gz`` of
``results/design_checks/airpls_reference_trees``). This compares those fits with the main grid's
printed-form fits on the same (model, target, fold): the fold sizes must match, the all-tied pools are
dropped as in every primary analysis, and effects use the main grid's definition (log of the
fold-mean RMSE). Reported in the ESI airPLS appendix.

Outputs (``--out-dir``):
  pairs.csv    one row per (model, target, recipe): log ratio reference / printed
  summary.csv  per recipe: median over the (model, target) pairs with a dataset-clustered
               bootstrap interval, median absolute change, share of pairs better, share moving > 5 %
  ranks.csv    per model: median change against none and rank of each recipe among the 23, with
               the printed and with the reference form

    python scripts/airpls_reference_trees.py --out-dir <new dir>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from analyze_prep_effects_kfold import drop_degenerate  # noqa: E402

FRAMEWORK = {"RandomForest": "RF", "XGBoost": "XGB", "LightGBM": "GBM"}
RECIPES = ["airpls_snv", "prep_ensemble"]
N_BOOT, SEED = 2000, 0


def pct(v):
    return 100.0 * (np.exp(v) - 1.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--c-scores", default=str(REPO_ROOT / "results/design_checks/airpls_reference_trees/fold_scores.csv.gz"),
                    help="Per-fold scores of the reference-form refits")
    ap.add_argument("--pred-metrics", nargs="+", default=[str(REPO_ROOT / "results/main_grid/prediction_metrics.csv.gz")],
                    help="Main-grid prediction metrics, for the fold check")
    ap.add_argument("--cell-scores", default=str(REPO_ROOT / "results/main_grid/fold_scores.csv.gz"))
    ap.add_argument("--degenerate-pools", default=str(REPO_ROOT / "results/main_grid/analysis/degenerate_pools.csv"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "results/design_checks/airpls_reference_trees/analysis"))
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    c = pd.read_csv(args.c_scores)
    assert c["err"].isna().all() and set(c["recipe"]) == set(RECIPES) and (c["repeat"] == 0).all()
    c["model"] = c["framework"].map(FRAMEWORK)
    m = pd.read_csv(args.cell_scores, low_memory=False)
    m = m[(m["repeat"] == 0) & (m["task_type"] == "regression") & m["model"].isin(FRAMEWORK.values())]
    m = drop_degenerate(m, Path(args.degenerate_pools))
    m = m[m["key"].isin(set(c["key"]))]
    kept = c.set_index(["model", "key"]).index.isin(m.set_index(["model", "key"]).index.unique())
    print(f"{c['key'].nunique()} targets; {len(c)} fits, {int((~kept).sum())} in all-tied pools dropped", flush=True)
    c = c[kept]

    p = pd.concat([pd.read_csv(f, low_memory=False, usecols=lambda x: x in
                               {"framework", "recipe", "key", "repeat", "fold", "n_test", "n_val"})
                   for f in args.pred_metrics])
    p = (p[(p["repeat"] == 0) & p["framework"].isin(FRAMEWORK) & p["recipe"].isin(RECIPES)]
         .drop_duplicates(["framework", "recipe", "key", "fold"], keep="last"))
    j = c.merge(p, on=["framework", "recipe", "key", "fold"], suffixes=("", "_main"), validate="one_to_one")
    assert len(j) == len(c), f"{len(c) - len(j)} reference fits without a main-grid counterpart"
    assert (j["n_test"] == j["n_test_main"]).all() and (j["n_val"] == j["n_val_main"]).all(), \
        "fold sizes differ from the main grid"
    print(f"fold check: {len(j)} fits, test and training sizes equal to the main grid", flush=True)

    main_cfg = m.groupby(["model", "dataset", "key", "recipe"])["score"].mean()
    ref_cfg = (c.merge(m[["key", "dataset"]].drop_duplicates(), on="key")
               .groupby(["model", "dataset", "key", "recipe"])["metric_error"].mean())
    pairs = (np.log(ref_cfg) - np.log(main_cfg.reindex(ref_cfg.index))).rename("log_ratio").reset_index()
    pairs.to_csv(out / "pairs.csv", index=False)

    # Medians over the (model, target) pairs (the mean over
    # targets before): signed median with a dataset-clustered bootstrap, and the median absolute change.
    from sweep_best_median import weighted_median
    rng = np.random.default_rng(SEED)
    rows = []
    for rec, g in pairs.groupby("recipe"):
        x = g["log_ratio"].to_numpy()
        idx, names = pd.factorize(g["dataset"])
        w = np.stack([np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names)) for _ in range(N_BOOT)])[:, idx]
        boot = weighted_median(x, w)
        rows.append(dict(recipe=rec, n_targets=g["key"].nunique(), n_datasets=len(names), n_pairs=len(g),
                         median_pct=pct(np.median(x)), lo_pct=pct(np.percentile(boot, 2.5)),
                         hi_pct=pct(np.percentile(boot, 97.5)), median_abs_pct=pct(np.median(np.abs(x))),
                         share_ref_better=float((x < 0).mean()),
                         share_moved_5pct=float((np.abs(x) > np.log(1.05)).mean()),
                         max_pct=pct(x.max()), min_pct=pct(x.min())))
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)

    L = np.log(m.groupby(["model", "key", "recipe"])["score"].mean().unstack())
    E = L.sub(L["none"], axis=0).drop(columns="none")
    R = np.log(ref_cfg.droplevel("dataset").unstack()).sub(L["none"], axis=0).reindex(E.index)
    ranks = []
    for model in FRAMEWORK.values():
        printed = E.loc[model].median()
        reference = printed.copy()
        reference[RECIPES] = R.loc[model, RECIPES].median()
        for form, med in [("printed", printed), ("reference", reference)]:
            order = med.sort_values()
            for rank, (rec, v) in enumerate(order.items(), 1):
                ranks.append(dict(model=model, form=form, recipe=rec, rank=rank, median_pct=pct(v)))
    ranks = pd.DataFrame(ranks)
    ranks.to_csv(out / "ranks.csv", index=False)

    print(summary.round(3).to_string(index=False))
    top = ranks[ranks["rank"] <= 2].pivot_table(index=["model", "rank"], columns="form", values="recipe", aggfunc="first")
    print(top.to_string())
    print(f"-> {out}", flush=True)


if __name__ == "__main__":
    main()
