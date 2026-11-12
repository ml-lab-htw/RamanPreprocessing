#!/usr/bin/env python
r"""Model-aware routers: gains over a reference rule other than ``transferred``.

``select_recipe_model_aware.py::summarise`` reports gains over ``transferred`` (the per-model recipe) and
``pooled_fixed_best``. The ESI paragraph on model-aware selectors compares against the family
recipe of the main article (``family_fixed_best``); this script re-summarises ``per_pair.csv`` the
same way (targets weighted equally: mean over a target's models first; family-clustered bootstrap
of the paired difference, ``select_recipe_from_descriptors.boot_ci``) against any reference method.

``--pool`` summarises regression and classification together (targets weighted equally across
both), as the abstract and conclusion do: every score is the within-model normalised score
(best=1, median=0), the same scale in both task types, and the selectors are still trained per
task type. Bootstrap clusters stay the dataset families of each task type.

    python scripts/model_aware_vs_family.py --per-pair results/descriptor_selector/model_aware_bacc/per_pair.csv
    python scripts/model_aware_vs_family.py --per-pair ... --pool
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from select_recipe_from_descriptors import boot_ci  # noqa: E402


def vs_reference(per: pd.DataFrame, ref: str, n_boot: int) -> pd.DataFrame:
    rows = []
    for g, pg in per.groupby("group"):
        tgt = pg.groupby(["method", "features", "key", "unit"])["score"].mean().reset_index()
        base = tgt[tgt.method == ref].set_index("key")["score"]
        assert len(base), f"no {ref} rows in {g}"
        for (m, fs), sub in tgt.groupby(["method", "features"], sort=False):
            s, un = sub.set_index("key")["score"], sub.set_index("key")["unit"]
            assert s.index.isin(base.index).all(), f"{m}/{fs}: targets without a {ref} score"
            d = s - base.loc[s.index]
            lo, hi = boot_ci(d, un, n_boot)
            rows.append(dict(group=g, method=m, features=fs, n_targets=len(s), mean=s.mean(),
                             ref=ref, ref_mean=base.loc[s.index].mean(), gain=d.mean(), gain_lo=lo, gain_hi=hi))
    return pd.DataFrame(rows).sort_values(["group", "gain"], ascending=[True, False])


def pool_task_types(per: pd.DataFrame) -> pd.DataFrame:
    """One ``pooled`` group; cluster units prefixed by task type so families stay separate."""
    shared = set(per.loc[per.group == "regression", "key"]) & set(per.loc[per.group != "regression", "key"])
    assert not shared, f"targets in both task types: {sorted(shared)[:5]}"
    return per.assign(unit=per["group"].astype(str) + ":" + per["unit"].astype(str), group="pooled")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-pair", type=Path, required=True, help="select_recipe_model_aware.py per_pair.csv")
    ap.add_argument("--ref", default="family_fixed_best")
    ap.add_argument("--exclude-models", nargs="*", default=[])
    ap.add_argument("--pool", action="store_true", help="one summary over both task types")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=None, help="default: summary_vs_<ref>.csv next to --per-pair")
    args = ap.parse_args()

    per = pd.read_csv(args.per_pair, low_memory=False)
    per = per[~per.model.isin(args.exclude_models)]
    if args.pool:
        per = pool_task_types(per)
    out = vs_reference(per, args.ref, args.bootstrap)
    suffix = f"_without_{'_'.join(sorted(args.exclude_models)).lower()}" if args.exclude_models else ""
    suffix += "_pooled" if args.pool else ""
    path = args.out or args.per_pair.with_name(f"summary_vs_{args.ref}{suffix}.csv")
    out.to_csv(path, index=False)
    print(out.round(3).to_string(index=False))
    print(f"-> {path}", flush=True)


if __name__ == "__main__":
    main()
