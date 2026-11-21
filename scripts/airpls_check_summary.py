#!/usr/bin/env python
"""Summary of the airPLS printed-vs-reference check on the benchmark's regression targets.

``airpls_correction_check.py`` scores every dataset independently, so runs on different dataset
sets combine: ``--old`` is the first run, ``--new`` the runs on datasets added later (a dataset is
taken from the first file that scored it). Rows are restricted to the benchmark scope
(``build_kfold_jobspecs_study1.dataset_targets``) in both task types. ``--old-scope`` skips the
merge and the restriction.

    python scripts/airpls_check_summary.py --old results/parameter_sweep/airpls_check/scores.csv \\
        --new results/parameter_sweep/airpls_check/swapped_targets/scores.csv \\
              results/parameter_sweep/airpls_check/benchmark_targets/scores.csv \\
        --out results/parameter_sweep/airpls_check/benchmark_targets/summary.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from build_kfold_jobspecs_study1 import DEFAULT_DATASET_LISTS, dataset_targets  # noqa: E402

CONFIG = ["dataset", "target_idx", "model"]


def summarise(scores: pd.DataFrame, n_boot: int = 10000, seed: int = 0) -> dict:
    """Regression configurations: printed vs reference (corrected) form, each followed by SNV."""
    w = scores[scores.task == "regression"].pivot_table(index=CONFIG, columns="arm", values="score").reset_index()
    w["log_ratio"] = np.log(w.airpls_snv_corrected / w.airpls_snv_printed)
    rel = (w.airpls_snv_corrected / w.airpls_snv_printed - 1).abs()
    # median log ratio with a dataset-clustered bootstrap (medians
    # only; the mean before)
    from sweep_best_median import weighted_median
    idx, names = pd.factorize(w["dataset"])
    rng = np.random.default_rng(seed)
    counts = np.stack([np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names)) for _ in range(n_boot)])
    boot = weighted_median(w.log_ratio.to_numpy(), counts[:, idx])
    top = w.loc[rel.idxmax()]
    return {"n_datasets_all": scores.dataset.nunique(), "n_datasets_regression": w.dataset.nunique(), "n_configs": len(w),
            "median_abs_pct": 100 * rel.median(), "p90_abs_pct": 100 * rel.quantile(0.9), "max_abs_pct": 100 * rel.max(),
            "max_dataset": top.dataset, "max_target": int(top.target_idx), "max_model": top.model,
            "share_reference_better": (w.log_ratio < 0).mean(), "median_log_ratio": w.log_ratio.median(),
            "median_log_ratio_lo": np.percentile(boot, 2.5), "median_log_ratio_hi": np.percentile(boot, 97.5),
            "top5": "; ".join(f"{r.dataset}__{r.target_idx} {r.model} {100 * x:.1f}%" for x, r in
                              sorted(zip(rel, w.itertuples()), key=lambda t: -t[0])[:5])}


def current_scope(old: pd.DataFrame, news: list[pd.DataFrame]) -> pd.DataFrame:
    """Rows of the benchmark scope; a dataset is taken from the first file that scored it."""
    meta = json.loads((REPO_ROOT / "configs/dataset_metadata.json").read_text())
    keep = {(d, i) for d, i, _ in dataset_targets([str(REPO_ROOT / p) for p in DEFAULT_DATASET_LISTS], meta, None)}
    both = old
    for new in news:
        both = pd.concat([both, new[~new.dataset.isin(both.dataset)]], ignore_index=True)
    return both[[(d, int(i)) in keep for d, i in zip(both.dataset, both.target_idx)]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", type=Path, required=True)
    ap.add_argument("--new", type=Path, nargs="+", default=[])
    ap.add_argument("--old-scope", action="store_true")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    old = pd.read_csv(a.old)
    s = summarise(old if a.old_scope else current_scope(old, [pd.read_csv(p) for p in a.new]))
    for k, v in s.items():
        print(f"{k}: {v}", flush=True)
    if a.out:
        pd.DataFrame([s]).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
