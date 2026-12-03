#!/usr/bin/env python3
"""The pooling recipes on the main grid: five questions, each a
paired contrast per (model, target) in the units of ``analyze_study1_native_effects.py`` (% change
in RMSE for regression, negative = better; percentage points of balanced accuracy for
classification, positive = better), target-weighted with a dataset-cluster bootstrap interval.

  1 pooling after bc_snv        bc_snv_avgpool vs bc_snv
  2 pooling alone               avgpool vs none
  3 dimension vs smoothing      decimate vs avgpool (both keep every 5th point's worth of
                                features; avgpool also averages the 5 points it replaces)
  4 compute saved               median training-time ratio of the same pairs, per model family.
                                Only decimate vs avgpool compares fits of one run on the same
                                hardware: the pooling fits ran later on another cluster, their none and
                                bc_snv partners in the main grid on other nodes and clusters, and
                                most fits take seconds, so start-up and hardware dominate those
                                ratios (e.g. PLS avgpool 2x slower than none). The other ratios
                                are written for the record, not as a result.
  5 resolution dependence       contrasts 1 and 2 against the point spacing h (cm^-1): the 5-point
                                window covers 5h cm^-1, so the same recipe smooths more on coarse
                                axes. Spearman of the per-target mean over models against h (and
                                of the per-dataset mean, since targets of one dataset share h), and
                                the contrasts in three a-priori spacing bins (h < 1, 1 <= h < 2,
                                h >= 2 cm^-1). Datasets without a physical axis are left out.

Outputs (``<analysis-dir>/pooling``): ``contrasts.csv`` (questions 1-3, all models and per family),
``time.csv`` (question 4), ``resolution.csv`` and ``resolution_bins.csv`` (question 5),
``pairs.csv`` (per (model, target) values of every contrast).

    python scripts/analyze_pooling.py --analysis-dir results/main_grid/analysis
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import analyze_study1_native_effects as ne
from generate_revision_configs import NO_PHYSICAL_AXIS, SPACING_OVERRIDES

REPO_ROOT = Path(__file__).resolve().parents[1]
CONTRASTS = {"pool_after_bc_snv": ("bc_snv_avgpool", "bc_snv"), "pool_alone": ("avgpool", "none"),
             "decimate_vs_pool": ("decimate", "avgpool"), "decimate_alone": ("decimate", "none")}
QUALITY = ["pool_after_bc_snv", "pool_alone", "decimate_vs_pool"]
SPACING_BINS = [0.0, 1.0, 2.0, np.inf]
SPACING_LABELS = ["h < 1", "1 <= h < 2", "h >= 2"]


def spacing(datasets) -> pd.Series:
    meta = json.loads((REPO_ROOT / "configs/dataset_metadata.json").read_text())
    return pd.Series({d: (np.nan if d in NO_PHYSICAL_AXIS else SPACING_OVERRIDES.get(d, meta[d]["resolution"]))
                      for d in datasets}, name="spacing")


def pairs(cfg: pd.DataFrame) -> pd.DataFrame:
    """Per (task, model, dataset, key): every contrast on the internal scale (negative = better)
    and every training-time ratio."""
    out = []
    for task in ne.STRATA:
        E = ne.effect_matrix(cfg, task).assign(none=0.0)
        T = cfg[cfg.task_type == task].pivot_table(index=["model", "dataset", "key"], columns="recipe",
                                                     values="t_train")
        d = pd.DataFrame({c: E[a] - E[b] for c, (a, b) in CONTRASTS.items()})
        for c, (a, b) in CONTRASTS.items():
            d[f"t_{c}"] = T[a] / T[b]
        out.append(d.reset_index().assign(task_type=task))
    p = pd.concat(out, ignore_index=True)
    p["family"] = p["model"].map(ne.FAMILY)
    return p.merge(spacing(p["dataset"].unique()), left_on="dataset", right_index=True)


def _summary(boot, x: pd.DataFrame, col: str, task: str) -> dict:
    return {**ne._row(boot, x, col, task=task),
            "share_meaningfully_better": float((x[col] < -ne.MEANINGFUL[task]).mean()),
            "share_meaningfully_worse": float((x[col] > ne.MEANINGFUL[task]).mean()),
            "n_targets": int(x["key"].nunique())}


def contrasts(p: pd.DataFrame, boot) -> pd.DataFrame:
    rows = []
    for task in ne.STRATA:
        for c in QUALITY:
            for group, x in [("all", p[p.task_type == task])] + list(p[p.task_type == task].groupby("family")):
                rows.append({"task_type": task, "contrast": c, "a": CONTRASTS[c][0], "b": CONTRASTS[c][1],
                             "models": group, **_summary(boot, x.dropna(subset=[c]), c, task)})
    return pd.DataFrame(rows)


def times(p: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for task in ne.STRATA:
        for group, x in [("all", p[p.task_type == task])] + list(p[p.task_type == task].groupby("family")):
            rows.append({"task_type": task, "models": group,
                         **{f"time_ratio_{c}": float(x[f"t_{c}"].median()) for c in CONTRASTS}})
    return pd.DataFrame(rows)


def resolution(p: pd.DataFrame, boot) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, bins = [], []
    q = p.dropna(subset=["spacing"]).assign(
        spacing_bin=lambda d: pd.cut(d["spacing"], SPACING_BINS, right=False, labels=SPACING_LABELS))
    for task in ne.STRATA:
        x = q[q.task_type == task]
        t = x.groupby(["dataset", "key", "spacing"])[["pool_after_bc_snv", "pool_alone"]].mean().reset_index()
        for c in ("pool_after_bc_snv", "pool_alone"):
            rho, pv = stats.spearmanr(t["spacing"], t[c])
            ds = t.groupby(["dataset", "spacing"])[c].mean().reset_index()
            rho_d, pv_d = stats.spearmanr(ds["spacing"], ds[c])
            rows.append({"task_type": task, "contrast": c, "spearman_rho": rho, "p_value": pv,
                         "spearman_rho_datasets": rho_d, "p_value_datasets": pv_d,
                         "n_targets": len(t), "n_datasets": len(ds)})
            for b, xb in x.groupby("spacing_bin", observed=True):
                bins.append({"task_type": task, "contrast": c, "spacing_bin": b,
                             "window_cm1": f"{5 * xb['spacing'].min():.1f}-{5 * xb['spacing'].max():.1f}",
                             **_summary(boot, xb, c, task)})
    return pd.DataFrame(rows), pd.DataFrame(bins)


# Savitzky-Golay steps by point spacing: their windows are set in channels
# (RamanBench defaults: smoothing 9, first derivative 11, second derivative 15), so on coarse axes they
# span more cm^-1. contrast -> (recipe, reference, window in channels)
SG_CONTRASTS = {"sg_alone": ("sg", "none", 9), "sg_after_bc": ("bc_sg", "bc", 9),
                "first_derivative": ("sg_d1_snv", "snv", 11), "second_derivative": ("sg_d2_snv", "snv", 15)}


def sg_resolution(cfg: pd.DataFrame, boot) -> pd.DataFrame:
    """The SG contrasts in the a-priori spacing bins, with the window each bin spans in cm^-1."""
    rows = []
    sp = spacing(cfg["dataset"].unique())
    for task in ne.STRATA:
        E = ne.effect_matrix(cfg, task).assign(none=0.0)
        d = pd.DataFrame({c: E[a] - E[b] for c, (a, b, _) in SG_CONTRASTS.items()}).reset_index()
        d = d.merge(sp, left_on="dataset", right_index=True).dropna(subset=["spacing"])
        d["spacing_bin"] = pd.cut(d["spacing"], SPACING_BINS, right=False, labels=SPACING_LABELS)
        for c, (_, _, w) in SG_CONTRASTS.items():
            for bname, xb in d.groupby("spacing_bin", observed=True):
                rows.append({"task_type": task, "contrast": c, "spacing_bin": bname,
                             "window_cm1": f"{w * xb['spacing'].min():.1f}-{w * xb['spacing'].max():.1f}",
                             **_summary(boot, xb, c, task)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--n-bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = a.out_dir or a.analysis_dir / "pooling"
    out.mkdir(parents=True, exist_ok=True)
    boot = ne.Boot(a.n_bootstrap, a.seed)
    _, cfg, _ = ne.load(a.analysis_dir)
    p = pairs(cfg)
    p.to_csv(out / "pairs.csv", index=False)
    con, tim = contrasts(p, boot), times(p)
    res, bins = resolution(p, boot)
    sgb = sg_resolution(cfg, boot)
    for name, df in (("contrasts", con), ("time", tim), ("resolution", res), ("resolution_bins", bins),
                     ("sg_resolution_bins", sgb)):
        df.to_csv(out / f"{name}.csv", index=False)
    show = ["task_type", "contrast", "dsw_pct", "dsw_lo_pct", "dsw_hi_pct", "median_pct",
            "share_meaningfully_better", "share_meaningfully_worse", "n_targets"]
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.precision", 2):
        print("contrasts, all models (regression % RMSE, classification pp balanced accuracy):", flush=True)
        print(con.loc[con.models == "all", show].to_string(index=False), flush=True)
        print("\nmedian training-time ratio (only decimate_vs_pool is a same-run comparison):", flush=True)
        print(tim.to_string(index=False), flush=True)
        print("\nresolution dependence:", flush=True)
        print(res.to_string(index=False), flush=True)
        print(bins[["task_type", "contrast", "spacing_bin", "window_cm1", "dsw_pct", "dsw_lo_pct", "dsw_hi_pct",
                    "n_targets"]].to_string(index=False), flush=True)
        print("\nSavitzky-Golay steps by point spacing:", flush=True)
        print(sgb[["task_type", "contrast", "spacing_bin", "window_cm1", "median_pct", "median_lo_pct",
                   "median_hi_pct", "n_targets"]].to_string(index=False), flush=True)
    print(f"-> {out}", flush=True)


if __name__ == "__main__":
    main()
