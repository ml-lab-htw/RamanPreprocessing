#!/usr/bin/env python3
"""Per-task CV on targets with and without replicate groups.

Per-task CV selects on AutoGluon's inner bagging folds, which are not grouped, while the outer folds
are (``scripts/target_groups.py``). On a target whose spectra form groups (replicates of one sample,
subjects), replicates can sit on both sides of an inner split, so the validation score that picks the
recipe is optimistic. If that misled the selection, per-task CV would gain less, relative to the global
recipe, on grouped targets than on ungrouped ones. Per task type and group status: the median change of
per-task CV and of the global recipe against ``none`` over (model, target) pairs, the paired median of
per-task CV against the global recipe, and the share of pairs on which per-task CV is worse than
``none``, each with a dataset-clustered 95% bootstrap interval for the paired median.

Inputs: ``results/main_grid/native_effects/selection_pairs_<task>.csv`` (stored lower = better: log RMSE
ratio, minus the change in balanced accuracy) and ``results/main_grid/target_groups.csv``. Output:
``results/main_grid/native_effects/grouped_inner_check.csv``.

    python scripts/grouped_inner_split_check.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def to_native(v: pd.Series, task: str) -> pd.Series:
    """Stored lower-better values -> % RMSE change or pp of balanced accuracy."""
    return 100 * np.expm1(v) if task == "regression" else -100 * v


def cluster_ci(d: pd.DataFrame, col: str, n_boot: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    groups = {k: g[col].to_numpy() for k, g in d.groupby("dataset")}
    keys = np.array(list(groups))
    meds = [np.median(np.concatenate([groups[k] for k in rng.choice(keys, len(keys))])) for _ in range(n_boot)]
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--native-dir", type=Path, default=ROOT / "results/main_grid/native_effects")
    ap.add_argument("--groups", type=Path, default=ROOT / "results/main_grid/target_groups.csv")
    ap.add_argument("--n-bootstrap", type=int, default=2000)
    a = ap.parse_args()
    groups = pd.read_csv(a.groups).set_index("key")["grouped"]
    rows = []
    for task in ("regression", "classification"):
        P = pd.read_csv(a.native_dir / f"selection_pairs_{task}.csv")
        missing = set(P["key"]) - set(groups.index)
        assert not missing, f"no group count for {sorted(missing)[:5]}"
        P["grouped"] = P["key"].map(groups)
        for status, d in P.groupby("grouped"):
            d = d.dropna(subset=["nested", "global"]).copy()
            d["paired"] = d["nested"] - d["global"]
            lo, hi = cluster_ci(d, "paired", a.n_bootstrap, seed=0)
            rows.append({"task_type": task, "grouped": bool(status), "n_targets": d["key"].nunique(),
                         "n_datasets": d["dataset"].nunique(), "n_pairs": len(d),
                         "nested_median": float(to_native(d["nested"], task).median()),
                         "global_median": float(to_native(d["global"], task).median()),
                         "nested_vs_global_median": float(to_native(pd.Series([d["paired"].median()]), task).iloc[0]),
                         "nested_vs_global_lo": float(to_native(pd.Series([lo if task == "regression" else hi]), task).iloc[0]),
                         "nested_vs_global_hi": float(to_native(pd.Series([hi if task == "regression" else lo]), task).iloc[0]),
                         "nested_share_worse_than_none": float((d["nested"] > 0).mean())})
            r = rows[-1]
            print(f"[{task}] grouped={r['grouped']}: {r['n_targets']} targets / {r['n_datasets']} datasets, "
                  f"per-task CV {r['nested_median']:+.1f}, global {r['global_median']:+.1f}, "
                  f"paired {r['nested_vs_global_median']:+.1f} [{r['nested_vs_global_lo']:+.1f}, {r['nested_vs_global_hi']:+.1f}]",
                  flush=True)
    out = a.native_dir / "grouped_inner_check.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"-> {out}", flush=True)


if __name__ == "__main__":
    main()
