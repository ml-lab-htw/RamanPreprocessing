"""Study 1 recipe ordering with and without the SERS datasets (meta-review item, 2026-10-26).

Within-model normalised scores are computed per (model, target) pool, so dropping whole datasets
leaves every remaining cell's score unchanged; the check only re-averages them. Writes the mean
within-model score per recipe and stratum for all datasets, non-SERS datasets and SERS datasets,
plus the Spearman correlation of the orderings and the place of ``none``.

    python scripts/sers_sensitivity_study1.py \
        --cells results/kfold/v1/analysis/study1/within_cell_ranks.csv \
        --sers configs/datasets/sers_study1.json \
        --out-dir results/kfold/v1/analysis/study1_sers_sensitivity
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cells", required=True)
    p.add_argument("--sers", required=True)
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()
    cells = pd.read_csv(a.cells)
    sers = set(json.load(open(a.sers))["datasets"])
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    means, summary = [], []
    for task, sub in cells.groupby("task_type"):
        subsets = {"all": sub, "non_sers": sub[~sub["dataset"].isin(sers)],
                   "sers": sub[sub["dataset"].isin(sers)]}
        m = {k: v.groupby("recipe")["within_norm_score"].mean() for k, v in subsets.items() if len(v)}
        for k, v in m.items():
            means.append(v.rename("mean_within_norm").reset_index().assign(task_type=task, subset=k))
        rec = {"task_type": task, **{f"n_datasets_{k}": v["dataset"].nunique() for k, v in subsets.items()}}
        rec["spearman_all_vs_non_sers"] = spearmanr(m["all"], m["non_sers"].reindex(m["all"].index)).correlation
        for k, v in m.items():
            rec[f"none_place_{k}"] = int((v > v["none"]).sum()) + 1
            rec[f"top_recipe_{k}"] = v.idxmax()
        summary.append(rec)
    pd.concat(means).to_csv(out / "sers_recipe_means.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "sers_sensitivity_summary.csv", index=False)
    print(pd.DataFrame(summary).to_string())


if __name__ == "__main__":
    main()
