#!/usr/bin/env python
r"""Model-aware router: gains over the per-model transferred recipe on a subset of models.

Re-summarises ``select_recipe_model_aware.py``'s ``per_pair.csv`` without some models, e.g. without the
models that the label-using probe descriptors resemble (PLS, kNN; ridge too for the 12-model pool
of the model-agnostic check), to test whether the probe gain only reflects the probes reproducing
the evaluated model.

    python scripts/model_aware_subset.py --exclude PLS RIDGE KNN
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from select_recipe_model_aware import summarise  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-pair", type=Path,
                    default=REPO_ROOT / "results/descriptor_selector/model_aware_bacc/per_pair.csv")
    ap.add_argument("--exclude", nargs="+", default=["PLS", "RIDGE", "KNN"])
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=None,
                    help="default: <per-pair dir>/summary_without_<models>.csv")
    args = ap.parse_args()
    per = pd.read_csv(args.per_pair)
    missing = set(args.exclude) - set(per["model"])
    if missing:
        raise SystemExit(f"models not in per_pair.csv: {sorted(missing)}")
    summ = summarise(per[~per["model"].isin(args.exclude)], args.bootstrap)
    out = args.out or args.per_pair.parent / f"summary_without_{'_'.join(sorted(args.exclude)).lower()}.csv"
    summ.to_csv(out, index=False)
    cols = ["group", "method", "features", "n_targets", "mean", "vs_transferred", "vs_transferred_lo",
            "vs_transferred_hi"]
    keep = summ["method"].isin(["auto_model_aware", "per_model_ridge", "transferred"])
    print(summ.loc[keep, cols].round(3).to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
