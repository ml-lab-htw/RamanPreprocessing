#!/usr/bin/env python
r"""Model-aware routers: gains over a reference rule other than ``transferred``.

``select_recipe_model_aware.py::summarise`` reports gains over ``transferred`` (the per-model recipe) and
``pooled_fixed_best``. The ESI paragraph on model-aware selectors compares against the family
recipe of the main article (``family_fixed_best``); this script re-summarises ``per_pair.csv``
against any reference method, as the difference of the medians over (model, target) pairs with a
family-clustered bootstrap (``select_recipe_from_descriptors.median_boot_ci``).

Scores are gains against ``none`` (``select_recipe_from_descriptors.fold_gain``); ``*_pts`` columns give the
gain over the reference in % RMSE (negative = the selector's error is lower) or pp of balanced
accuracy. Task types are never pooled (the ``--pool`` summary went with the normalised
score, since % RMSE and pp have no common unit).

    python scripts/model_aware_vs_family.py --per-pair results/descriptor_selector/model_aware_bacc/per_pair.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from select_recipe_from_descriptors import median_boot_ci, with_points  # noqa: E402


def vs_reference(per: pd.DataFrame, ref: str, n_boot: int) -> pd.DataFrame:
    """Per method: its median gain against ``none`` over the (model, target) pairs minus that of ``ref`` on the same pairs (as Table S5),
    with a family-clustered bootstrap interval (medians; the
    mean over targets of the per-target mean over models before); ``median``: the method's own
    median gain against ``none``."""
    rows = []
    for g, pg in per.groupby("group"):
        base = pg[pg.method == ref].set_index(["key", "model"])["score"]
        assert len(base), f"no {ref} rows in {g}"
        for (m, fs), sub in pg.groupby(["method", "features"], sort=False):
            s = sub.set_index(["key", "model"])
            assert not s.index.duplicated().any() and s.index.isin(base.index).all(), f"{m}/{fs}: pairs without a {ref} score"
            gain, lo, hi = median_boot_ci(s["score"], s["unit"], n_boot, ref=base.loc[s.index])
            rows.append(with_points(dict(group=g, method=m, features=fs, n_targets=sub["key"].nunique(), n_pairs=len(s),
                                         median=float(s["score"].median()), ref=ref,
                                         ref_median=float(base.loc[s.index].median()), gain=gain,
                                         gain_lo=lo, gain_hi=hi), g))
    return pd.DataFrame(rows).sort_values(["group", "gain"], ascending=[True, False])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-pair", type=Path, required=True,
                    help="select_recipe_model_aware.py per_pair.csv, or select_recipe_from_descriptors.py per_target.csv (model-blind)")
    ap.add_argument("--ref", default="family_fixed_best")
    ap.add_argument("--exclude-models", nargs="*", default=[])
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=None, help="default: summary_vs_<ref>.csv next to --per-pair")
    args = ap.parse_args()

    per = pd.read_csv(args.per_pair, low_memory=False)
    if "model" not in per.columns:
        # model-blind run (per_target.csv of select_recipe_from_descriptors): one score per target, the
        # mean change over its models; the median is then taken over targets
        per = per.assign(model="-")
    per = per[~per.model.isin(args.exclude_models)]
    out = vs_reference(per, args.ref, args.bootstrap)
    suffix = f"_without_{'_'.join(sorted(args.exclude_models)).lower()}" if args.exclude_models else ""
    path = args.out or args.per_pair.with_name(f"summary_vs_{args.ref}{suffix}.csv")
    out.to_csv(path, index=False)
    print(out.round(3).to_string(index=False))
    print(f"-> {path}", flush=True)


if __name__ == "__main__":
    main()
