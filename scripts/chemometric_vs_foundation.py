#!/usr/bin/env python3
"""Can preprocessing close the gap of the chemometric models to the tabular foundation models?

Per target, a chemometric model under a recipe rule (no preprocessing, the global recipe,
per-task CV, oracle) against each foundation model without preprocessing: the ratio of their RMSE
(regression; < 1 = chemometric model better) or the difference in balanced accuracy in pp
(classification; > 0 = chemometric model better). Reported per pair of models as the median over
targets and the number of targets the chemometric model wins, plus the share of the log-RMSE gap
to each foundation model that the rule closes (median log ratio under the rule / under none).

Reads ``<native-dir>/selection_pairs_<task>.csv`` (effects of each rule against
``none``) and the fold-mean scores of ``--cells``; writes
``<native-dir>/chemometric_vs_foundation.csv`` and two summaries:
``best_chemometric_vs_foundation.csv`` (the best chemometric model per target under each rule
against the best foundation model per target, without preprocessing and under per-task CV:
targets won) and ``family_wins.csv`` (per target the best model of each family, every family under
the same rule: targets each family wins and the median gap of its best model to the best family,
% RMSE or pp). Picking the best model per family per target uses hindsight, equally for every
family.

    python scripts/chemometric_vs_foundation.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_study1_native_effects as ne  # noqa: E402

CHEMOMETRIC = ["PLS", "PCR", "RIDGE", "KNN", "PCALDA"]
FOUNDATION = ["TABPFN-V3.5", "KUMO-TABULAR", "TABICLV2", "RAMANPFN"]
RULES = ["none", "global", "nested", "oracle"]


def scores_under(rule: str, model: str, P: pd.DataFrame, none: pd.Series, task: str) -> pd.Series:
    """Per-target score of ``model`` under ``rule``: the ``none`` score shifted by the rule's effect."""
    base = none.loc[model]
    if rule == "none":
        return base
    eff = P.loc[model, rule].reindex(base.index)
    return base * np.exp(eff) if task == "regression" else base - eff


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis-dir", type=Path, default=ne.REPO_ROOT / "results/main_grid/analysis")
    ap.add_argument("--cells", type=Path, default=ne.REPO_ROOT / "results/main_grid/fold_scores.csv.gz")
    ap.add_argument("--native-dir", type=Path, default=ne.REPO_ROOT / "results/main_grid/native_effects")
    args = ap.parse_args()
    nat = args.native_dir
    _, cfg, _ = ne.load(args.analysis_dir, args.cells)
    rows = []
    for task in ne.STRATA:
        P = pd.read_csv(nat / f"selection_pairs_{task}.csv").set_index(["model", "key"])
        none = cfg[(cfg.task_type == task) & (cfg.recipe == "none")].set_index(["model", "key"])["score"]
        chem = [m for m in CHEMOMETRIC if m in P.index.get_level_values("model")]
        for c in chem:
            for f in FOUNDATION:
                y = scores_under("none", f, P, none, task)
                gap0 = None
                for rule in RULES:
                    x = scores_under(rule, c, P, none, task)
                    k = x.index.intersection(y.index)
                    if task == "regression":
                        lr = np.log(x[k] / y[k])
                        med = float(np.exp(np.median(lr)))
                        wins = int((lr < 0).sum())
                        gap = float(np.median(lr))
                    else:
                        d = 100 * (x[k] - y[k])
                        med = float(np.median(d))
                        wins = int((d > 0).sum())
                        gap = -med
                    gap0 = gap if rule == "none" else gap0
                    rows.append({"task_type": task, "chemometric": c, "foundation": f, "rule": rule,
                                 "median": med, "wins": wins, "n_targets": len(k),
                                 "gap_closed": 1 - gap / gap0 if gap0 else np.nan})
    out = pd.DataFrame(rows)
    out.to_csv(nat / "chemometric_vs_foundation.csv", index=False)

    best_rows, fam_rows = [], []
    for task in ne.STRATA:
        P = pd.read_csv(nat / f"selection_pairs_{task}.csv").set_index(["model", "key"])
        none = cfg[(cfg.task_type == task) & (cfg.recipe == "none")].set_index(["model", "key"])["score"]
        models = sorted(P.index.get_level_values("model").unique())
        reg = task == "regression"
        best = (lambda d: d.min(axis=1)) if reg else (lambda d: d.max(axis=1))
        S = {r: pd.concat({m: scores_under(r, m, P, none, task) for m in models}, axis=1) for r in RULES}
        chem = [m for m in CHEMOMETRIC if m in models]
        for cr in RULES:
            for fr in ("none", "nested"):
                c, f = best(S[cr][chem]), best(S[fr][FOUNDATION])
                k = c.dropna().index.intersection(f.dropna().index)
                won = (c[k] < f[k]) if reg else (c[k] > f[k])
                best_rows.append({"task_type": task, "chemometric_rule": cr, "foundation_rule": fr,
                                  "wins": int(won.sum()), "n_targets": len(k),
                                  "won_datasets": ";".join(sorted({x.rsplit("__", 1)[0] for x in k[won.to_numpy()]}))})
        for rule in RULES:
            fam = S[rule].T.groupby(S[rule].columns.map(ne.FAMILY))
            fam = (fam.min() if reg else fam.max()).T
            top = best(fam)
            win = fam.idxmin(axis=1) if reg else fam.idxmax(axis=1)
            gap = 100 * (fam.div(top, axis=0) - 1) if reg else 100 * (fam.rsub(top, axis=0))
            for f in fam.columns:
                fam_rows.append({"task_type": task, "rule": rule, "family": f, "wins": int((win == f).sum()),
                                 "n_targets": len(fam), "median_gap": float(gap[f].median())})
    pd.DataFrame(best_rows).to_csv(nat / "best_chemometric_vs_foundation.csv", index=False)
    fw = pd.DataFrame(fam_rows)
    fw.to_csv(nat / "family_wins.csv", index=False)
    with pd.option_context("display.width", 200):
        print(pd.DataFrame(best_rows).drop(columns="won_datasets").to_string(index=False))
        print(fw.pivot_table(index=["task_type", "family"], columns="rule", values=["wins", "median_gap"]).round(1).to_string())
    show = out[out.chemometric == "PLS"].pivot_table(index=["task_type", "foundation"], columns="rule",
                                                     values=["median", "wins", "gap_closed"])
    with pd.option_context("display.width", 200):
        print(show.round(2).to_string())
    print(f"wrote {nat / 'chemometric_vs_foundation.csv'}")


if __name__ == "__main__":
    main()
