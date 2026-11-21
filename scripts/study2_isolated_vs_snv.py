"""Study 2 isolated groups: a method alone vs. the same method followed by SNV.

The four ``*_isolated`` groups fit airPLS, arPLS, the first derivative and wavelet denoising at
their default parameters without the SNV (and, for the wavelet, baseline) steps of the matching
Study 1 recipes (``airpls_snv``, ``arpls_snv``, ``sg_d1_snv``, ``wavelet_bc_snv``). On the targets
shared with Study 1 (cells of ``kfold_param_ablation_study1_scale_cells.csv`` placed on Study 1's
pools), this script compares, per (model, target), the isolated default with the paired group's
default and with Study 1's ``none`` in the native metric (gain = minus the log
RMSE ratio, or the balanced-accuracy difference as a fraction; positive = better), and reports the
mean over cells with a dataset-clustered bootstrap interval, per task stratum.

    python scripts/study2_isolated_vs_snv.py \
        --cells results/parameter_sweep/analysis/kfold_param_ablation_study1_scale_cells.csv \
        --study1-cells results/main_grid/analysis/within_cell_ranks.csv \
        --out results/parameter_sweep/analysis/isolated_vs_snv.csv
"""
import argparse

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_kfold_param_ablation import native_gain  # noqa: E402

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
    none = s1[s1["recipe"] == "none"][["model", "key", "score"]].rename(columns={"score": "none_score"})
    rng = np.random.default_rng(0)
    rows = []
    for iso, paired in PAIRS.items():
        m = (cells[cells["knob_group"] == iso][["model", "key", "dataset", "classification_subtype", "direction", "score_r0"]]
             .merge(cells[cells["knob_group"] == paired][["model", "key", "score_r0"]],
                    on=["model", "key"], suffixes=("_alone", "_with_snv"))
             .merge(none, on=["model", "key"]))
        m["alone_vs_none"] = native_gain(m["score_r0_alone"], m["none_score"], m["direction"])
        m["with_snv_vs_alone"] = native_gain(m["score_r0_with_snv"], m["score_r0_alone"], m["direction"])
        for stratum, g in m.groupby("classification_subtype"):
            row = {"group": iso, "stratum": stratum, "n_cells": len(g), "n_datasets": g["dataset"].nunique(),
                   "n_models": g["model"].nunique()}
            for col in ["alone_vs_none", "with_snv_vs_alone"]:
                row[col], row[col + "_lo"], row[col + "_hi"] = _boot(g, col, a.bootstrap, rng)
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
