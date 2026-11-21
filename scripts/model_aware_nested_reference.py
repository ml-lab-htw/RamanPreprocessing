#!/usr/bin/env python
r"""Model-aware check: the nested per-task reference in the selectors' units.

``select_recipe_model_aware.py`` compares its routers with ``self_select``, the recipe that scores best
on the other two outer folds of the same target. That choice is not fully independent of the
scored fold (the models scored on the other two folds were trained partly on its spectra), so the
paper's headline per-task rule is the nested one: per (target, model, outer fold) the recipe with
the best bagged out-of-fold validation score inside the training fold
(``analyze_study1_native_effects.nested_pairs``). This script scores that nested pick on the same
scale as the routers (the model's gain against ``none`` on the outer test fold, averaged over the
three folds) and compares it with ``transferred`` from ``per_pair.csv``: difference of the medians over
the (model, target) pairs, family-clustered bootstrap.

    python scripts/model_aware_nested_reference.py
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
from analyze_study1_native_effects import load_pred_metrics, tr  # noqa: E402
from recipe_rule import nested_pick  # noqa: E402
from select_recipe_from_descriptors import median_boot_ci, with_points  # noqa: E402
from select_recipe_model_aware import load_tensor  # noqa: E402


def nested_scores(D: dict, pm: pd.DataFrame) -> pd.DataFrame:
    """Test gain of the nested pick per (key, model), mean over the three folds."""
    ki = {k: i for i, k in enumerate(D["keys"])}
    mi = {m: i for i, m in enumerate(D["models"])}
    ri = {r: i for i, r in enumerate(D["recipes"])}
    rows = []
    for (m, k, f), x in pm.groupby(["model", "key", "fold"]):
        if k not in ki or m not in mi or x["val_score"].isna().all():
            continue
        x = x.dropna(subset=["val_score"]).set_index("recipe")
        pick = nested_pick(tr(x["val_score"], x["task_type"].iloc[0]))   # internal scale: lower is better
        rows.append(dict(key=k, model=m, fold=int(f), pick=pick,
                         score=D["T"][ki[k], mi[m], ri[pick], int(f)]))
    p = pd.DataFrame(rows)
    n = p.groupby(["key", "model"])["fold"].nunique()
    assert (n == 3).all(), n[n != 3].head()
    assert p["score"].notna().all()
    return p.groupby(["key", "model"], as_index=False)["score"].mean()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell-scores", default=str(REPO_ROOT / "results/main_grid/fold_scores.csv.gz"))
    ap.add_argument("--pred-metrics", nargs="+",
                    default=[str(REPO_ROOT / "results/main_grid/prediction_metrics.csv.gz")])
    ap.add_argument("--degenerate-pools", default=str(REPO_ROOT / "results/main_grid/analysis/degenerate_pools.csv"),
                    help="All-tied (model, target) pools, left out as in the main analyses")
    ap.add_argument("--model-metadata", default=str(REPO_ROOT / "configs/models/model_metadata.json"))
    ap.add_argument("--model-aware-dir", default=str(REPO_ROOT / "results/descriptor_selector/model_aware_bacc"))
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args()

    out_dir = Path(args.model_aware_dir)
    pools = Path(args.degenerate_pools)
    D = load_tensor(Path(args.cell_scores), Path(args.model_metadata), pools)
    cells = drop_degenerate(pd.read_csv(args.cell_scores, usecols=["model", "key", "dataset", "task_type", "recipe"],
                                        low_memory=False), pools)
    pm = load_pred_metrics([Path(p) for p in args.pred_metrics], cells)
    print(f"prediction metrics: {len(pm):,} fold rows", flush=True)
    nested = nested_scores(D, pm)

    per = pd.read_csv(out_dir / "per_pair.csv")
    ref = per[per["method"].isin(["transferred", "self_select"])]
    tf = ref[ref["method"] == "transferred"][["group", "key", "unit", "model", "none_score"]]
    q = tf.merge(nested, on=["key", "model"], how="left")
    assert q["score"].notna().all(), q[q["score"].isna()][["key", "model"]].head()
    allp = pd.concat([ref[["group", "key", "unit", "model", "method", "score", "none_score"]],
                      q.assign(method="nested")])

    rows = []
    for g, pg in allp.groupby("group"):
        # difference of the medians over the (model, target) pairs
        base = pg[pg["method"] == "transferred"].set_index(["key", "model"])["score"]
        for m, sub in pg.groupby("method"):
            s = sub.set_index(["key", "model"])
            assert not s.index.duplicated().any() and s.index.isin(base.index).all(), m
            gain, lo, hi = median_boot_ci(s["score"], s["unit"], args.bootstrap, ref=base.loc[s.index])
            rows.append(with_points(dict(group=g, method=m, n_targets=sub["key"].nunique(), n_pairs=len(s),
                                         median=float(s["score"].median()),
                                         worse_than_none=(sub["score"] < sub["none_score"] - 1e-12).mean(),
                                         vs_transferred=gain, vs_transferred_lo=lo, vs_transferred_hi=hi), g))
    summ = pd.DataFrame(rows).sort_values(["group", "median"], ascending=[True, False])
    summ.to_csv(out_dir / "nested_reference.csv", index=False)
    print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
