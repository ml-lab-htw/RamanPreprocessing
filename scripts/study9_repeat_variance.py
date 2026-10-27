"""How much does analysing only the first CV run cost? (meta-review item, 2026-10-26)

Study 9 was fitted with ten repeats of three folds; the paper analyses repeat 0 only
(docs/studies.md (Analysis conventions)). This script recomputes Study 9's recipe ordering
(mean within-model normalised score per recipe, as in analyze_prep_effects_kfold.py) separately
for every repeat and reports how far repeats 1-9 differ from repeat 0: Spearman correlation of
the recipe orderings, the spread of each recipe's mean score across repeats, the leading recipe
per repeat and the place of ``none``.

Within-model scores use analyze_prep_effects._rank_and_norm (best = 1, median = 0, clipped).
Pools in which every recipe has the identical score are dropped, as in Study 9's recipe analysis.

    python scripts/study9_repeat_variance.py \
        --fold-scores results/kfold/study9/analysis/study9_fold_scores_htw_20261021.csv \
                      results/kfold/study9/analysis/study9_fold_scores_rep1to9_20261026.csv \
        --out-dir results/kfold/study9/analysis_repeat_variance
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_kfold_param_ablation import FRAMEWORK_TO_MODEL_KEY  # noqa: E402
from analyze_prep_effects import _rank_and_norm  # noqa: E402

HIGHER_BETTER = {"roc_auc": True, "rmse": False, "log_loss": False}


def _within_norm(cells: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, key), sub in cells.groupby(["model", "key"]):
        pool = sub.set_index("recipe")["score"]
        if pool.nunique() <= 1:
            continue  # all recipes tied: no information about preprocessing
        hb = HIGHER_BETTER[sub["metric"].iloc[0]]
        for recipe, val in pool.items():
            rows.append((model, key, recipe, sub["task"].iloc[0], _rank_and_norm(pool, val, hb)[1]))
    return pd.DataFrame(rows, columns=["model", "key", "recipe", "task", "within_norm"])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fold-scores", nargs="+", required=True)
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()
    folds = pd.concat([pd.read_csv(f, usecols=["framework", "recipe", "key", "repeat", "fold",
                                                "metric", "score", "problem_type"])
                       for f in a.fold_scores], ignore_index=True)
    folds["model"] = folds["framework"].map(FRAMEWORK_TO_MODEL_KEY)
    folds = folds.dropna(subset=["model"])
    folds["task"] = np.where(folds["metric"] == "rmse", "regression",
                             np.where(folds["metric"] == "roc_auc", "binary", "multiclass"))
    cells = (folds.groupby(["repeat", "model", "recipe", "key", "task", "metric"])["score"]
             .mean().reset_index())
    per_repeat = []
    for rep, sub in cells.groupby("repeat"):
        w = _within_norm(sub)
        per_repeat.append(w.groupby(["task", "recipe"])["within_norm"].mean()
                          .rename("mean_within_norm").reset_index().assign(repeat=rep))
    means = pd.concat(per_repeat, ignore_index=True)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    means.to_csv(out / "recipe_means_by_repeat.csv", index=False)
    summary = []
    for task, sub in means.groupby("task"):
        wide = sub.pivot(index="recipe", columns="repeat", values="mean_within_norm")
        ref = wide[0]
        for rep in wide.columns:
            col = wide[rep]
            summary.append({"task": task, "repeat": rep,
                            "spearman_vs_repeat0": spearmanr(ref, col).correlation,
                            "leading_recipe": col.idxmax(),
                            "none_place": int((col > col["none"]).sum()) + 1,
                            "none_mean": col["none"]})
        spread = wide.std(axis=1, ddof=1).rename("sd_across_repeats").reset_index()
        spread.assign(task=task, mean_over_repeats=wide.mean(axis=1).values,
                      repeat0=ref.values).to_csv(out / f"recipe_spread_{task}.csv", index=False)
    summary = pd.DataFrame(summary)
    summary.to_csv(out / "repeat_summary.csv", index=False)
    print(summary.to_string())


if __name__ == "__main__":
    main()
