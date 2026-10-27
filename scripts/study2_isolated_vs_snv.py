"""Study 2 isolated groups: a method alone vs. the same method followed by SNV (2026-10-26).

The four ``*_isolated`` groups fit airPLS, arPLS, the first derivative and wavelet denoising at
their default parameters without the SNV (and, for the wavelet, baseline) steps of the matching
Study 1 recipes (``airpls_snv``, ``arpls_snv``, ``sg_d1_snv``, ``wavelet_bc_snv``). On the targets
shared with Study 1, every cell is already placed on Study 1's within-model scale (``s1_within`` in
``kfold_param_ablation_study1_scale_cells.csv``); this script compares, per (model, target), the
isolated default with the paired group's default and with Study 1's ``none``, and reports the
mean over cells with a dataset-clustered bootstrap interval, per task stratum.

    python scripts/study2_isolated_vs_snv.py \
        --cells results/analysis/kfold_param_ablation_isolated31/kfold_param_ablation_study1_scale_cells.csv \
        --study1-cells results/kfold/v1/analysis/study1/within_cell_ranks.csv \
        --out results/analysis/kfold_param_ablation_isolated31/isolated_vs_snv.csv
"""
import argparse

import numpy as np
import pandas as pd

PAIRS = {"airpls_isolated": "airpls", "arpls_isolated": "arpls",
         "derivative_isolated": "derivative", "wavelet_isolated": "wavelet"}


def _boot(frame: pd.DataFrame, col: str, n_boot: int, rng) -> tuple[float, float, float]:
    by_ds = {d: g[col].to_numpy() for d, g in frame.groupby("dataset")}
    names = list(by_ds)
    stats = [np.mean(np.concatenate([by_ds[d] for d in rng.choice(names, len(names))]))
             for _ in range(n_boot)]
    return frame[col].mean(), *np.percentile(stats, [2.5, 97.5])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cells", required=True)
    p.add_argument("--study1-cells", required=True)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    cells = pd.read_csv(a.cells)
    cells = cells[cells["is_default"] & cells["s1_within"].notna()]
    s1 = pd.read_csv(a.study1_cells)
    none = (s1[s1["recipe"] == "none"][["model", "key", "within_norm_score"]]
            .rename(columns={"within_norm_score": "none_s1_within"}))
    rng = np.random.default_rng(0)
    rows = []
    for iso, paired in PAIRS.items():
        m = (cells[cells["knob_group"] == iso][["model", "key", "dataset", "classification_subtype", "s1_within"]]
             .merge(cells[cells["knob_group"] == paired][["model", "key", "s1_within"]],
                    on=["model", "key"], suffixes=("_alone", "_with_snv"))
             .merge(none, on=["model", "key"]))
        m["alone_vs_none"] = m["s1_within_alone"] - m["none_s1_within"]
        m["with_snv_vs_alone"] = m["s1_within_with_snv"] - m["s1_within_alone"]
        for stratum, g in m.groupby("classification_subtype"):
            row = {"group": iso, "stratum": stratum, "n_cells": len(g), "n_datasets": g["dataset"].nunique(),
                   "n_models": g["model"].nunique(), "mean_alone": g["s1_within_alone"].mean(),
                   "mean_with_snv": g["s1_within_with_snv"].mean(), "mean_none": g["none_s1_within"].mean()}
            for col in ["alone_vs_none", "with_snv_vs_alone"]:
                row[col], row[col + "_lo"], row[col + "_hi"] = _boot(g, col, a.bootstrap, rng)
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
