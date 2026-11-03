#!/usr/bin/env python
r"""Score every classification fit by balanced accuracy in a fold-score or cell-score file.

Since 2026-11-02 (user decision) binary and multiclass targets form one classification stratum,
scored by balanced accuracy (higher is better); ROC AUC and log loss are no longer used in the
analyses. The fits stored ROC AUC (binary) or log loss (multiclass), so this script swaps in the
balanced accuracy recomputed from the stored predictions by
``extract_kfold_fold_scores.py --prediction-metrics --classification-only`` (one CSV per result
tree).

Matching. The trees reuse the same relative paths, so a row is matched on its path
(``source_rel_path`` when set, else ``rel_path``) *and* on its stored native score, which must
equal the extraction's ``score`` to 1e-9 (relative). That picks the right tree and checks the
match at the same time; any classification row without exactly one match is an error.

Output: the same file with, for classification rows, ``score`` = test balanced accuracy,
``val_score`` (if the column exists) = out-of-fold balanced accuracy, ``metric`` =
``balanced_accuracy``, and the task column (``task_type`` or ``problem_type``) =
``classification``. The native score is kept as ``native_score``/``native_metric``.

    python scripts/swap_classification_metric.py --in fold_scores.csv \
        --bacc bacc_extractions/*.csv --out fold_scores_bacc.csv

The published score files under ``results/`` are already swapped; this script documents how, and
is needed only for new fits (the extraction needs the fits' ``results.pkl`` files).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CLASSIFICATION = {"binary", "multiclass", "classification"}


def load_bacc(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for p in paths:
        d = pd.read_csv(p, usecols=["rel_path", "score", "balanced_accuracy", "val_balanced_accuracy"])
        frames.append(d.assign(tree=p.stem))
    return pd.concat(frames, ignore_index=True).rename(columns={"score": "_native"})


def swap(df: pd.DataFrame, bacc: pd.DataFrame, prefer: list[str] | None = None,
         prefer_base: list[str] | None = None, drop_frameworks: list[str] | None = None) -> pd.DataFrame:
    task_col = "task_type" if "task_type" in df.columns else "problem_type"
    is_cls = df[task_col].isin(CLASSIFICATION)
    cls = df[is_cls].copy()
    cls["_row"] = cls.index
    path = cls["source_rel_path"] if "source_rel_path" in cls.columns else cls["rel_path"]
    cls["_path"] = path.where(path.notna(), cls["rel_path"])
    cls["_has_source"] = (cls["source_rel_path"].notna() if "source_rel_path" in cls.columns
                          else pd.Series(False, index=cls.index))
    m = cls[["_row", "_path", "score", "_has_source"]].merge(bacc, left_on="_path", right_on="rel_path", how="left")
    ok = np.isclose(m["score"], m["_native"], rtol=1e-9, atol=1e-12)
    m = m[ok]
    n = m.groupby("_row").size()
    missing = cls.index.difference(n.index)
    if len(missing) and drop_frameworks and "framework" in cls.columns:
        drop = missing[cls.loc[missing, "framework"].isin(drop_frameworks)]
        print(f"dropping {len(drop)} unmatched rows of frameworks outside the analysis: "
              f"{cls.loc[drop, '_path'].tolist()}")
        df, cls = df.drop(index=drop), cls.drop(index=drop)
        missing = missing.difference(drop)
    if len(missing):
        raise SystemExit(f"{len(missing)} classification rows unmatched "
                         f"(e.g. {cls.loc[missing[:5], '_path'].tolist()})")
    # A path and score found in several trees: the same fit copied (balanced accuracy agrees) is
    # fine; otherwise a saturated native score (ROC AUC 1.0) matched fits of different trees, and
    # the tree is chosen by --prefer, the trees this score file was built from, in order.
    nb = m.groupby("_row")["balanced_accuracy"].nunique()
    conflict = nb[nb > 1].index
    if len(conflict):
        if not prefer:
            raise SystemExit(f"{len(conflict)} rows match different trees with different balanced "
                             "accuracy; pass --prefer")
        # Rows swapped in from a refit (source_rel_path set) follow --prefer, base rows
        # --prefer-base (default: --prefer).
        base = prefer_base or prefer
        n = max(len(prefer), len(base))
        r_src = {t: i for i, t in enumerate(prefer)}
        r_base = {t: i for i, t in enumerate(base)}
        m["_rank"] = [(r_src if hs else r_base).get(t, n) for hs, t in zip(m["_has_source"], m["tree"])]
        c = m[m["_row"].isin(conflict)]
        if (c.groupby("_row")["_rank"].min() >= n).any():
            raise SystemExit("conflicting rows whose trees are not in --prefer")
        print(f"{len(conflict)} rows matched several trees; resolved by --prefer")
        m = m.sort_values(["_row", "_rank"])
    m = m.drop_duplicates("_row").set_index("_row")
    out = df.copy()
    out["native_metric"] = out["metric"]
    out["native_score"] = out["score"]
    idx = cls.index
    out.loc[idx, "score"] = m.loc[idx, "balanced_accuracy"].to_numpy()
    if "val_score" in out.columns:
        out.loc[idx, "val_score"] = m.loc[idx, "val_balanced_accuracy"].to_numpy()
    out.loc[idx, "metric"] = "balanced_accuracy"
    out.loc[idx, task_col] = "classification"
    print(f"swapped {len(idx)} classification rows; trees used: "
          f"{m.loc[idx, 'tree'].value_counts().to_dict()}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", type=Path, required=True)
    ap.add_argument("--bacc", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prefer", nargs="*", default=None,
                    help="Tree names (bacc file stems), highest priority first, for rows whose "
                         "path and native score match fits in several trees")
    ap.add_argument("--prefer-base", nargs="*", default=None,
                    help="Priority for rows without source_rel_path (default: --prefer)")
    ap.add_argument("--repeats", nargs="*", type=int, default=None,
                    help="Keep only these outer CV repeats (single-run policy: 0); rows of other "
                         "repeats are dropped, since only the analysed repeats were extracted")
    ap.add_argument("--drop-unmatched-frameworks", nargs="*", default=None,
                    help="Unmatched rows of these frameworks are dropped instead of failing (models "
                         "the analysis of this file does not use)")
    args = ap.parse_args()
    df = pd.read_csv(args.inp, low_memory=False)
    if args.repeats is not None and "repeat" in df.columns:
        n0 = len(df)
        df = df[df["repeat"].isin(args.repeats)].reset_index(drop=True)
        print(f"kept repeats {args.repeats}: {len(df)} of {n0} rows")
    out = swap(df, load_bacc(args.bacc), args.prefer, args.prefer_base, args.drop_unmatched_frameworks)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
