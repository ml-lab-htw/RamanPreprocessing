#!/usr/bin/env python3
"""Does a model gain more from preprocessing the farther it lies from the best configuration without it?

Per task type, Spearman correlation over the models between the median distance of the model without
preprocessing to each target's best configuration (``gap_none_median_pct`` in ``native/model_gap.csv``: % RMSE
above it, pp of balanced accuracy below it) and the model's median gain under per-task CV against ``none``
(``nested_median_pct`` in ``native/model_gains.csv``, sign flipped for RMSE so that larger is a larger gain).
Output: ``results/main_grid/native_effects/gap_vs_gain.csv`` (one row per task type). Cited in the SI.

    python scripts/gap_vs_gain.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]


def gap_vs_gain(gap: pd.DataFrame, gains: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for task in ("regression", "classification"):
        d = gap[gap.task_type == task].merge(gains[gains.task_type == task][["model", "nested_median_pct"]],
                                             on="model", validate="one_to_one")
        gain = -d.nested_median_pct if task == "regression" else d.nested_median_pct
        res = spearmanr(d.gap_none_median_pct, gain)
        rows.append({"task_type": task, "n_models": len(d), "spearman_rho": float(res.statistic),
                     "p_value": float(res.pvalue)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--native-dir", type=Path, default=ROOT / "results/main_grid/native_effects")
    a = ap.parse_args()
    nat = a.native_dir
    out = gap_vs_gain(pd.read_csv(nat / "model_gap.csv"), pd.read_csv(nat / "model_gains.csv"))
    out.to_csv(nat / "gap_vs_gain.csv", index=False)
    print(out.round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
