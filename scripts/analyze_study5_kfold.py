#!/usr/bin/env python
"""Study 5 (dataset-family natural experiments) and Studies 3b / 4b / 4c on Pipeline B.

Implements docs/studies.md (Study 5) (decisions D1-D4). All
four sub-studies were fitted on one grid (``cluster/jobspecs/study5_v2/study5_v2_rep0_full_scope.txt``,
53,952 repeat-0 fits). This script reads the validated per-fold score CSV extracted where the fits are, never
the pickles.

Scores are the RamanBench normalised score (best = 1, median = 0, clipped to [0, 1], degenerate
pool = 0), within model and target. Regression RMSE and classification balanced accuracy (fold
scores rewritten by swap_classification_metric.py) are separate strata and never
pooled; Study 5 has no binary-classification targets. Pools:

  Study 5 / 3b   the 23 primary recipes of that (model, target), i.e. Study 1's within-model pool.
  4b             all 46 Sugar region variants (23 recipes x global / 400-1800) of that
                 (model, target), as Study 4a pools both regions.
  4c (D1)        the 5 Lange variants are placed on Study 1's 23-recipe pool for the same
                 (model, target), the way Study 2 is (analyze_kfold_param_ablation._s1_norm).

Outputs in ``--out-dir`` (main run, collapsed cells kept and flagged), plus the same tables in
``--out-dir/exclude_collapsed`` (collapsed cells dropped) and ``--out-dir/uniform_bagging`` (only
pools fitted with one bag-fold count; older Study 5 cells used 8 instead of 3, see
_uniform_bagging):

  cell_scores.csv              per (model, variant, target): native score, normalised score, flags
  collapse_flags.csv           cells with a constant-prediction fold
  coverage.csv                 cells per (variant group, family, stratum, model)
  family_consistency.csv       Study 5 verdicts: benefit vs none per (family, recipe, stratum) with a
                               dataset-clustered bootstrap CI; verdicts only for families with >= 3
                               datasets (D2), two-dataset families descriptive, single-dataset
                               families not applicable
  family_by_model_family.csv   the same point estimates split by model family (descriptive)
  family_ranking_agreement.csv Kendall's W of the recipe ordering across a family's datasets versus
                               random dataset sets of the same size from the stratum (D3)
  sugar_snr_contrast.csv       3b: benefit vs none, low SNR minus high SNR, per recipe (D4:
                               heterogeneity evidence only, 4x replicate-count confound)
  sugar_region_effect.csv      4b: 400-1800 minus global per (SNR arm, base recipe) and per model
  sugar_region_cells.csv       4b cell-level region benefit and interaction (for the scatter)
  lange_msc_region.csv         4c: restricted minus full MSC fitting region, per contrast
  lange_msc_cells.csv          4c per (model, target) placed scores
  checks.json                  acceptance checks (spec section 6); exit status 1 if any fails
Top level only: fragile_verdicts.csv, family verdicts that differ from the main run in either
sensitivity run.

Usage
-----
    python scripts/analyze_study5_kfold.py --config configs/dataset_specific_ablation/manifest.json
"""

from __future__ import annotations

import argparse
import binascii
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, rankdata

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from analyze_prep_effects import _rank_and_norm  # noqa: E402
from analyze_kfold_param_ablation import _s1_norm, _snap_to_pool  # noqa: E402
from analyze_prep_effects_kfold import _snap_near_ties  # noqa: E402
from generate_prep_configs import PRIMARY_ANALYSIS_RECIPES  # noqa: E402

DEFAULT_FOLD_SCORES = REPO_ROOT / "results" / "region_and_family_checks" / "fold_scores.csv.gz"
DEFAULT_JOBSPEC = REPO_ROOT / "cluster" / "jobspecs" / "study5_v2" / "study5_v2_rep0_full_scope_pool.txt"
DEFAULT_STUDY1_CELLS = REPO_ROOT / "results" / "main_grid" / "fold_scores.csv.gz"

# Jobspec model key -> AutoGluon framework prefix (same contract as check_jobspec_outputs.py).
MODEL_TO_FRAMEWORK = {
    "PLS": "PLS", "PCR": "PCR", "RIDGE": "Ridge", "KNN": "KNeighbors", "SVM": "SVM",
    "PCALDA": "PCA-LDA", "RF": "RandomForest", "XGB": "XGBoost", "GBM": "LightGBM",
}
HIGHER_BETTER = {"roc_auc": True, "log_loss": False, "rmse": False, "balanced_accuracy": True}
N_FOLDS = 3
TIE_RTOL = 1e-6
MIN_DATASETS_FOR_VERDICT = 3  # D2
N_PERMUTATIONS = 2000
LANGE_DATASET = "bioprocess_substrates"
LANGE_CONTRASTS = {
    # contrast name -> (restricted-fit variant, full-fit variant)
    "msc_1500_2000_vs_full": ("lange_msc_1500_2000", "lange_msc_full"),
    "bc_sg_msc_1500_2000_vs_full": ("lange_bc_sg_msc_1500_2000", "lange_bc_sg_msc_full"),
    "msc_full_vs_none": ("lange_msc_full", "lange_none"),
    "msc_1500_2000_vs_none": ("lange_msc_1500_2000", "lange_none"),
    "bc_sg_msc_full_vs_none": ("lange_bc_sg_msc_full", "lange_none"),
    "bc_sg_msc_1500_2000_vs_none": ("lange_bc_sg_msc_1500_2000", "lange_none"),
}


# ---------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------

def _read_jobspec(path: Path) -> pd.DataFrame:
    js = pd.read_csv(path, sep=r"\s+", header=None,
                     names=["recipe_config", "dataset", "target_idx", "model", "repeat", "fold"])
    js["variant"] = js["recipe_config"].str.replace(r".*/", "", regex=True).str.replace(
        r"\.json$", "", regex=True)
    js["framework"] = js["model"].map(MODEL_TO_FRAMEWORK)
    if js["framework"].isna().any():
        raise ValueError(f"unknown models in jobspec: {sorted(js.loc[js.framework.isna(), 'model'].unique())}")
    js["key"] = js["dataset"] + "__" + js["target_idx"].astype(str)
    return js


def load_folds(fold_scores: Path, jobspec: Path,
               refit_scores: list[Path] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scoped fold rows (one per jobspec row) and the full CSV (for Study 1's Lange pool).

    ``refit_scores``: fold-score CSVs extracted from a separate refit tree (the
    3-bag-fold refit of the older 8-bag-fold cells, not published).
    A refit row replaces the row with the same (framework, recipe, key, repeat, fold); the old
    results stay on disk in the shared tree, untouched."""
    scores = pd.read_csv(fold_scores)
    scores["source"] = "main"
    for path in refit_scores or []:
        refit = pd.read_csv(path)
        refit = refit[refit["err"].isna()].assign(source=f"refit:{Path(path).name}")
        scores = pd.concat([scores, refit], ignore_index=True)
    scores = scores[scores["repeat"].eq(0)]
    # Refit rows were appended last, so keep="last" prefers them.
    scores = scores.drop_duplicates(["framework", "recipe", "key", "repeat", "fold"], keep="last")
    js = _read_jobspec(jobspec)
    folds = js.merge(scores.rename(columns={"recipe": "variant"}),
                     on=["framework", "variant", "key", "repeat", "fold"], how="left",
                     validate="one_to_one")
    bad = folds["score"].isna() | folds["err"].notna()
    if bad.any():
        raise RuntimeError(f"{int(bad.sum())} scoped rows have no valid score, e.g. "
                           f"{folds.loc[bad, ['model', 'variant', 'key', 'fold']].head().to_dict('records')}")
    return folds, scores


def drop_excluded_families(folds: pd.DataFrame, manifest: dict) -> pd.DataFrame:
    """Drop the fold rows of the families listed under the manifest's ``excluded_families``.

    These are the families whose datasets exist only as provider-preprocessed spectra, which the
    benchmark excludes. Their fits are not analysed and, in ``results/compute``, not counted."""
    excluded = manifest.get("excluded_families", {}).get("families", [])
    unknown = sorted(set(excluded) - set(manifest["families"]))
    if unknown:
        raise ValueError(f"excluded_families not in the manifest's families: {unknown}")
    datasets = {d for f in excluded for d in manifest["families"][f]["datasets"]}
    return folds[~folds["dataset"].isin(datasets)].reset_index(drop=True)


def _variant_info(manifest: dict) -> pd.DataFrame:
    rows = []
    for v in manifest["variants"]:
        group = {"fixed_recipe": "fixed", "sugar_global_vs_400_1800": "sugar_region",
                 "lange_msc_fit_region": "lange"}[v["group"]]
        rows.append({"variant": v["name"], "vgroup": group, "region_arm": v.get("region_arm"),
                     "base_recipe": v.get("base_recipe", v["name"] if group == "fixed" else None)})
    return pd.DataFrame(rows)


def build_cells(folds: pd.DataFrame, manifest: dict, model_families: dict) -> pd.DataFrame:
    """Per (model, variant, key): mean native score over the 3 repeat-0 folds plus flags."""
    cells = (folds.groupby(["model", "variant", "key", "dataset", "target_idx", "metric"], as_index=False)
             .agg(score=("score", "mean"), n_folds=("fold", "nunique"),
                  collapsed=("constant_prediction", "any"),
                  n_bag_folds=("n_bag_folds", "max"), time_limit=("time_limit", "max")))
    short = cells[cells["n_folds"].ne(N_FOLDS)]
    if not short.empty:
        raise RuntimeError(f"{len(short)} cells without {N_FOLDS} folds, e.g. {short.head().to_dict('records')}")
    family_by_dataset = {d: f for f, s in manifest["families"].items() for d in s["datasets"]}
    cells = cells.merge(_variant_info(manifest), on="variant", how="left", validate="many_to_one")
    cells["family"] = cells["dataset"].map(family_by_dataset).fillna("lange_msc_region")
    cells["model_family"] = cells["model"].map(model_families)
    cells["raw_score"] = cells["score"]
    return cells


# ---------------------------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------------------------

def _normalise_within(frame: pd.DataFrame) -> pd.Series:
    """Within-model normalised score per (model, key) over the rows in ``frame``."""
    out = pd.Series(np.nan, index=frame.index)
    for _, sub in frame.groupby(["model", "key"]):
        higher = HIGHER_BETTER[sub["metric"].iloc[0]]
        pool = sub["score"]
        out.loc[sub.index] = [_rank_and_norm(pool, v, higher)[1] for v in pool]
    return out


def _study1_pool(scores: pd.DataFrame, exclude_collapsed: bool) -> pd.DataFrame:
    """Study 1's 23-recipe cells on the Lange dataset, from the same extract (D1)."""
    fw_to_model = {v: k for k, v in MODEL_TO_FRAMEWORK.items()}
    s1 = scores[scores["key"].str.startswith(f"{LANGE_DATASET}__")
                & scores["recipe"].isin(PRIMARY_ANALYSIS_RECIPES)
                & scores["framework"].isin(fw_to_model)].copy()
    s1["model"] = s1["framework"].map(fw_to_model)
    pool = (s1.groupby(["model", "recipe", "key", "metric"], as_index=False)
            .agg(score=("score", "mean"), n_folds=("fold", "nunique"),
                 collapsed=("constant_prediction", "any")))
    pool = pool[pool["n_folds"].eq(N_FOLDS)]
    if exclude_collapsed:
        pool = pool[~pool["collapsed"]]
    return pool


def _uniform_bagging(cells: pd.DataFrame) -> pd.DataFrame:
    """Keep only (variant group, model, target) pools whose cells all used one bag-fold count,
    as Study 1's --uniform-bagging-only. Measured on Sugar: cells refitted with 3
    instead of 8 bag folds differ by up to 17% RMSE for the linear models, so a mixed pool can
    rank a recipe on its protocol rather than its preprocessing."""
    n = cells.groupby(["vgroup", "model", "key"])["n_bag_folds"].transform("nunique")
    return cells[n.eq(1)].copy()


def normalise(cells: pd.DataFrame, scores: pd.DataFrame, exclude_collapsed: bool,
              uniform_bagging: bool = False) -> pd.DataFrame:
    cells = cells.copy()
    if exclude_collapsed:
        cells = cells[~cells["collapsed"]].copy()
    if uniform_bagging:
        cells = _uniform_bagging(cells)
    # Study 1 snaps near-identical scores of one target to one value (PLS none vs stdscale differ
    # at ~1e-9). Snap within each pool so ties stay ties.
    parts = []
    for _, sub in cells.groupby("vgroup"):
        parts.append(_snap_near_ties(sub, TIE_RTOL))
    cells = pd.concat(parts).sort_index()
    # Native scale (the paper's primary measure): differences of ``nat`` between two
    # cells of one (model, target) are the native gain, minus the log RMSE ratio or the
    # balanced-accuracy difference; every benefit, region effect, contrast and ranking below uses it.
    higher = cells["metric"].map(HIGHER_BETTER).astype(bool)
    cells["nat"] = np.where(higher, cells["score"], -np.log(cells["score"]))
    cells["norm_score"] = np.nan
    cells["norm_score_raw"] = np.nan
    for group in ("fixed", "sugar_region"):
        mask = cells["vgroup"].eq(group)
        cells.loc[mask, "norm_score"] = _normalise_within(cells[mask])
    # 4c: place each Lange variant on Study 1's pool for that (model, key).
    pool = _study1_pool(scores, exclude_collapsed)
    pools = {}
    for (model, key), sub in pool.groupby(["model", "key"]):
        sign = 1.0 if HIGHER_BETTER[sub["metric"].iloc[0]] else -1.0
        oriented = sign * sub["score"].to_numpy()
        pools[(model, key)] = (np.median(oriented), oriented.max(), oriented, sign)
    lange = cells.index[cells["vgroup"].eq("lange")]
    for i in lange:
        model, key, value = cells.at[i, "model"], cells.at[i, "key"], cells.at[i, "score"]
        if (model, key) not in pools:
            continue
        med, best, arr, sign = pools[(model, key)]
        clipped, raw = _s1_norm(_snap_to_pool(sign * value, arr), med, best)
        cells.at[i, "norm_score"], cells.at[i, "norm_score_raw"] = clipped, raw
    return cells


# ---------------------------------------------------------------------------------------------
# Study 5: family consistency
# ---------------------------------------------------------------------------------------------

def _benefit_vs_none(fixed: pd.DataFrame) -> pd.DataFrame:
    none = fixed[fixed["variant"].eq("none")][["model", "key", "nat"]].rename(columns={"nat": "nat_none"})
    out = fixed[fixed["variant"].ne("none")].merge(none, on=["model", "key"], how="inner",
                                                   validate="many_to_one")
    out["benefit_vs_none"] = out["nat"] - out["nat_none"]
    return out


def _verdict(lo: float, hi: float) -> str:
    return "consistent-helps" if lo > 0 else ("consistent-hurts" if hi < 0 else "inconsistent")


def family_consistency(benefit: pd.DataFrame, n_boot: int,
                       min_datasets: int = MIN_DATASETS_FOR_VERDICT) -> pd.DataFrame:
    """Per (family, recipe, metric): equal weight per dataset (mean over its models and targets,
    then mean over datasets), dataset-clustered bootstrap CI. Resampling datasets of the
    dataset-mean vector is exactly the cluster bootstrap of this point estimate."""
    rows = []
    for (family, recipe, metric), frame in benefit.groupby(["family", "variant", "metric"]):
        frame = frame.dropna(subset=["benefit_vs_none"])
        per_ds = frame.groupby("dataset")["benefit_vs_none"].mean()
        n_ds = len(per_ds)
        row = {"family": family, "recipe": recipe, "metric": metric,
               "mean_benefit_vs_none": float(per_ds.mean()) if n_ds else np.nan,
               "ci_lo": np.nan, "ci_hi": np.nan,
               "win_rate_vs_none": float((frame["benefit_vs_none"] > 0).mean()) if len(frame) else np.nan,
               "n_datasets": n_ds, "n_targets": frame["key"].nunique(), "n_cells": len(frame),
               "collapsed_share": float(frame["collapsed"].mean()) if len(frame) else np.nan}
        if n_ds < 2:
            row["verdict"] = "not-applicable (single dataset)"
        elif n_ds < min_datasets:
            row["verdict"] = f"descriptive ({n_ds} datasets)"
        else:
            rng = np.random.default_rng(binascii.crc32(f"{family}|{recipe}|{metric}".encode()))
            values = per_ds.to_numpy()
            draws = values[rng.integers(0, n_ds, size=(n_boot, n_ds))].mean(axis=1) if n_boot else []
            if n_boot:
                row["ci_lo"], row["ci_hi"] = np.percentile(draws, [2.5, 97.5])
                row["verdict"] = _verdict(row["ci_lo"], row["ci_hi"])
            else:
                row["verdict"] = "no bootstrap"
        rows.append(row)
    return pd.DataFrame(rows)


def family_by_model_family(benefit: pd.DataFrame) -> pd.DataFrame:
    per_ds = (benefit.groupby(["family", "variant", "metric", "model_family", "dataset"])
              ["benefit_vs_none"].mean().reset_index())
    return (per_ds.groupby(["family", "variant", "metric", "model_family"], as_index=False)
            .agg(mean_benefit_vs_none=("benefit_vs_none", "mean"), n_datasets=("dataset", "nunique"))
            .rename(columns={"variant": "recipe"}))


def kendalls_w(matrix: np.ndarray) -> float:
    """Kendall's coefficient of concordance with tie correction. ``matrix`` is raters (datasets)
    x items (recipes), higher = better; each row is ranked separately."""
    m, n = matrix.shape
    ranks = np.vstack([rankdata(row) for row in matrix])
    totals = ranks.sum(axis=0)
    s = float(((totals - totals.mean()) ** 2).sum())
    ties = 0.0
    for row in ranks:
        _, counts = np.unique(row, return_counts=True)
        ties += float((counts ** 3 - counts).sum())
    denom = m ** 2 * (n ** 3 - n) - m * ties
    return 12.0 * s / denom if denom > 0 else np.nan


def ranking_agreement(fixed: pd.DataFrame, n_perm: int = N_PERMUTATIONS) -> pd.DataFrame:
    """Kendall's W of the 23-recipe ordering across a family's datasets, against same-sized
    random dataset sets from the stratum (null: family membership does not matter)."""
    rows = []
    for metric, strat in fixed.groupby("metric"):
        table = strat.groupby(["dataset", "variant"])["nat"].mean().unstack("variant").dropna(axis=1)
        family_of = strat.groupby("dataset")["family"].first()
        datasets = list(table.index)
        for family, members in family_of.groupby(family_of):
            members = [d for d in members.index if d in table.index]
            k = len(members)
            if k < 2:
                continue
            observed = kendalls_w(table.loc[members].to_numpy())
            n_sets = math.comb(len(datasets), k)
            if n_sets <= n_perm:
                null = [kendalls_w(table.loc[list(c)].to_numpy())
                        for c in itertools.combinations(datasets, k)]
                exact = True
                p = float(np.mean(np.array(null) >= observed - 1e-12))
            else:
                rng = np.random.default_rng(binascii.crc32(f"W|{metric}|{family}".encode()))
                null = [kendalls_w(table.loc[list(rng.choice(datasets, size=k, replace=False))].to_numpy())
                        for _ in range(n_perm)]
                exact = False
                p = float((np.sum(np.array(null) >= observed - 1e-12) + 1) / (n_perm + 1))
            rows.append({"family": family, "metric": metric, "n_datasets": k,
                         "n_recipes": table.shape[1], "kendalls_w": observed,
                         "null_mean_w": float(np.mean(null)), "null_p95_w": float(np.percentile(null, 95)),
                         "p_value": p, "n_null_sets": len(null), "exact_enumeration": exact,
                         "support": "verdict" if k >= MIN_DATASETS_FOR_VERDICT else "descriptive"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# 3b, 4b, 4c
# ---------------------------------------------------------------------------------------------

def _sign_test(values: pd.Series) -> float:
    values = values.dropna()
    nonzero = values[values.ne(0)]
    if nonzero.empty:
        return np.nan
    return float(binomtest(int((nonzero > 0).sum()), len(nonzero), 0.5).pvalue)


def sugar_snr_contrast(benefit: pd.DataFrame, metadata: dict) -> pd.DataFrame:
    sugar = benefit[benefit["dataset"].isin(["sugar_mixtures_high_snr", "sugar_mixtures_low_snr"])]
    wide = sugar.pivot_table(index=["model", "model_family", "variant", "target_idx"],
                             columns="dataset", values="benefit_vs_none").dropna().reset_index()
    wide["delta_low_minus_high"] = wide["sugar_mixtures_low_snr"] - wide["sugar_mixtures_high_snr"]
    names = metadata["sugar_mixtures_high_snr"].get("target_names", [])
    rows = []
    for recipe, sub in wide.groupby("variant"):
        per_target = sub.groupby("target_idx")["delta_low_minus_high"].mean()
        # medians over the (model, target) cells and over a target's models (the paper's summary
        # decision: medians only; the mean columns stay for audit)
        per_target_med = sub.groupby("target_idx")["delta_low_minus_high"].median()
        rows.append({
            "recipe": recipe, "metric": "rmse",
            "median_delta_low_minus_high": sub["delta_low_minus_high"].median(),
            "median_benefit_high": sub["sugar_mixtures_high_snr"].median(),
            "median_benefit_low": sub["sugar_mixtures_low_snr"].median(),
            "targets_delta_pos_median": int((per_target_med > 0).sum()),
            "targets_delta_neg_median": int((per_target_med < 0).sum()),
            "sign_test_p_targets_median": _sign_test(per_target_med),
            "mean_benefit_high": sub["sugar_mixtures_high_snr"].mean(),
            "mean_benefit_low": sub["sugar_mixtures_low_snr"].mean(),
            "mean_delta_low_minus_high": sub["delta_low_minus_high"].mean(),
            "share_cells_delta_pos": float((sub["delta_low_minus_high"] > 0).mean()),
            "n_cells": len(sub),
            "targets_delta_pos": int((per_target > 0).sum()), "n_targets": len(per_target),
            "sign_test_p_targets": _sign_test(per_target),
            **{f"delta_{names[int(t)] if int(t) < len(names) else t}": v for t, v in per_target.items()},
            **{f"delta_{mf.lower().replace(' ', '_')}": g["delta_low_minus_high"].mean()
               for mf, g in sub.groupby("model_family")},
        })
    rows.append({"recipe": "ALL", "metric": "rmse",
                 "median_delta_low_minus_high": wide["delta_low_minus_high"].median(),
                 "mean_delta_low_minus_high": wide["delta_low_minus_high"].mean(),
                 "share_cells_delta_pos": float((wide["delta_low_minus_high"] > 0).mean()), "n_cells": len(wide)})
    out = pd.DataFrame(rows)
    for arm in ("high", "low"):
        meta = metadata[f"sugar_mixtures_{arm}_snr"]
        out[f"quality_proxy_db_{arm}"] = meta.get("spectral_quality_proxy_db")
        out[f"n_samples_{arm}"] = meta.get("n_samples")
    out["caveat"] = "low-SNR has 4x the spectra of high-SNR; heterogeneity evidence, not a clean SNR effect"
    return out.sort_values("mean_delta_low_minus_high", ascending=False)


def sugar_region(cells: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    region = cells[cells["vgroup"].eq("sugar_region")]
    wide = region.pivot_table(index=["model", "model_family", "key", "dataset", "base_recipe"],
                              columns="region_arm", values=["nat", "raw_score", "n_bag_folds"]).dropna()
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    wide = wide.reset_index()
    wide["snr_arm"] = wide["dataset"].str.replace("sugar_mixtures_", "", regex=False)
    # Both arms fitted with the same bag-fold count (see _uniform_bagging for why it matters).
    wide["protocol_matched"] = wide["n_bag_folds_400_1800"].eq(wide["n_bag_folds_global"])
    wide["region_benefit"] = wide["nat_400_1800"] - wide["nat_global"]
    none = wide[wide["base_recipe"].eq("none")][["model", "key", "region_benefit"]].rename(
        columns={"region_benefit": "region_benefit_none"})
    wide = wide.merge(none, on=["model", "key"], how="left", validate="many_to_one")
    wide["interaction_vs_none"] = wide["region_benefit"] - wide["region_benefit_none"]
    wide["region_benefit_matched"] = wide["region_benefit"].where(wide["protocol_matched"])
    aggs = dict(mean_region_benefit=("region_benefit", "mean"),
                median_region_benefit=("region_benefit", "median"),
                share_cells_crop_better=("region_benefit", lambda x: float((x > 0).mean())),
                mean_interaction_vs_none=("interaction_vs_none", "mean"),
                n_cells=("region_benefit", "size"),
                mean_region_benefit_protocol_matched=("region_benefit_matched", "mean"),
                n_cells_protocol_matched=("protocol_matched", "sum"))
    by_recipe = (wide.groupby(["snr_arm", "base_recipe"], as_index=False).agg(**aggs)
                 .rename(columns={"base_recipe": "level"}).assign(by="recipe"))
    by_model = (wide.groupby(["snr_arm", "model"], as_index=False).agg(**aggs)
                .rename(columns={"model": "level"}).assign(by="model"))
    overall = wide.groupby("snr_arm", as_index=False).agg(**aggs).assign(level="ALL", by="all")
    effect = pd.concat([by_recipe, by_model, overall], ignore_index=True)
    effect["metric"] = "rmse"
    return effect, wide


def lange_region(cells: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    lange = cells[cells["vgroup"].eq("lange")]
    wide = lange.pivot_table(index=["model", "model_family", "key", "target_idx"], columns="variant",
                             values=["nat", "raw_score"]).reset_index()
    wide.columns = ["_".join(c).rstrip("_") if isinstance(c, tuple) else c for c in wide.columns]
    rows = []
    for name, (a, b) in LANGE_CONTRASTS.items():
        d = wide[f"nat_{a}"] - wide[f"nat_{b}"]
        wide[f"delta_{name}"] = d
        per_target = d.groupby(wide["target_idx"]).mean()
        per_target_med = d.groupby(wide["target_idx"]).median()
        rows.append({"contrast": name, "metric": "rmse", "mean_delta": d.mean(), "median_delta": d.median(),
                     "targets_pos_median": int((per_target_med > 0).sum()),
                     "sign_test_p_targets_median": _sign_test(per_target_med),
                     "share_cells_pos": float((d > 0).mean()), "n_cells": int(d.notna().sum()),
                     "targets_pos": int((per_target > 0).sum()), "n_targets": int(per_target.notna().sum()),
                     "sign_test_p_targets": _sign_test(per_target),
                     "mean_rmse_ratio": float((wide[f"raw_score_{a}"] / wide[f"raw_score_{b}"]).mean())})
    return pd.DataFrame(rows), wide


# ---------------------------------------------------------------------------------------------
# Checks and driver
# ---------------------------------------------------------------------------------------------

# Main-grid targets fitted separately from Study 5's own fits: the target swap fitted
# ecoli_metabolites_dig4bio__1 on a second cluster for the main grid, while Study 5 keeps its fits of that
# target (same folds; scores differ by fit noise across machines, up to 5% for XGB). The 17 targets
# added with the 104-target benchmark were fitted on that cluster as well; 12 of them also have
# dataset-family fits.
_NEW = json.loads((REPO_ROOT / "configs/datasets/bench_v1_new_targets.json").read_text())
# The small-data targets are in the main grid with the small-data ablation's fits, separate from this study's.
_SMALL = json.loads((REPO_ROOT / "results/benchmark_funnel/tiny.json").read_text())
SEPARATELY_FITTED_KEYS = ("ecoli_metabolites_dig4bio__1",) + tuple(
    sorted(f"{d}__{i}" for part in (_NEW, _SMALL) for task in ("classification", "regression")
           for d, idx in part[task].items() for i in idx))


def check_study1_agreement(cells: pd.DataFrame, study1_cells: Path) -> dict:
    if not study1_cells.is_file():
        return {"status": "skipped", "reason": f"{study1_cells} not found"}
    s1 = pd.read_csv(study1_cells, usecols=["model", "recipe", "key", "repeat", "fold", "score"])
    s1 = s1[s1["repeat"].eq(0)]
    s1 = s1.groupby(["model", "recipe", "key"], as_index=False).agg(s1_score=("score", "mean"),
                                                                     n=("fold", "nunique"))
    s1 = s1[s1["n"].eq(N_FOLDS)]
    fixed = cells[cells["vgroup"].eq("fixed")]
    both = fixed.merge(s1, left_on=["model", "variant", "key"], right_on=["model", "recipe", "key"])
    rel = (both["raw_score"] - both["s1_score"]).abs() / both["s1_score"].abs().clip(lower=1e-12)
    # Keys the main grid refitted separately: compared and reported, not tested (other fits).
    refit = both["key"].isin(SEPARATELY_FITTED_KEYS)
    refit_report = {k: {"n_compared": int((both["key"] == k).sum()),
                        "n_differ": int(((both["key"] == k) & (rel > TIE_RTOL)).sum()),
                        "max_rel_diff": float(rel[both["key"] == k].max())}
                    for k in SEPARATELY_FITTED_KEYS if (both["key"] == k).any()}
    both, rel = both[~refit], rel[~refit]
    bad = both[rel > TIE_RTOL]
    return {"status": "pass" if bad.empty and len(both) else "fail", "n_compared": len(both),
            "separately_fitted_keys": refit_report,
            "n_targets": int(both["key"].nunique()), "n_mismatch": len(bad),
            "max_rel_diff": float(rel.max()) if len(rel) else None,
            "mismatch_examples": bad[["model", "variant", "key", "raw_score", "s1_score"]].head(5).to_dict("records")}


def check_sugar_global(cells: pd.DataFrame) -> dict:
    """4b's global arm is the same preprocessing as the fixed-recipe Sugar cells, fitted
    separately. Where both used the same bag-fold count it must reproduce them up to fit noise
    (median relative difference within the tie tolerance, 95th percentile <= 0.1%); pairs with
    different bag-fold counts are reported, not tested."""
    glob = cells[cells["vgroup"].eq("sugar_region") & cells["region_arm"].eq("global")]
    fixed = cells[cells["vgroup"].eq("fixed") & cells["family"].eq("sugar_snr")]
    both = glob.merge(fixed, left_on=["model", "base_recipe", "key"], right_on=["model", "variant", "key"],
                      suffixes=("_g", "_f"))
    rel = (both["raw_score_g"] - both["raw_score_f"]).abs() / both["raw_score_f"].abs().clip(lower=1e-12)
    matched = both["n_bag_folds_g"].eq(both["n_bag_folds_f"])
    out = {"n_cells": len(both)}
    for name, mask in (("same_bag_folds", matched), ("different_bag_folds", ~matched)):
        r = rel[mask]
        out[name] = {"n_cells": int(mask.sum()),
                     "share_identical": float((r <= TIE_RTOL).mean()) if len(r) else None,
                     "median_rel_diff": float(r.median()) if len(r) else None,
                     "p95_rel_diff": float(r.quantile(0.95)) if len(r) else None,
                     "max_rel_diff": float(r.max()) if len(r) else None}
    same = out["same_bag_folds"]
    ok = same["n_cells"] > 0 and same["median_rel_diff"] <= TIE_RTOL and same["p95_rel_diff"] <= 1e-3
    out["status"] = "pass" if ok else "fail"
    return out


def run(cells: pd.DataFrame, scores: pd.DataFrame, metadata: dict, out_dir: Path,
        n_boot: int, exclude_collapsed: bool, uniform_bagging: bool = False) -> dict[str, pd.DataFrame]:
    out_dir.mkdir(parents=True, exist_ok=True)
    norm = normalise(cells, scores, exclude_collapsed, uniform_bagging)
    fixed = norm[norm["vgroup"].eq("fixed")]
    benefit = _benefit_vs_none(fixed)
    tables = {
        "cell_scores": norm,
        "family_consistency": family_consistency(benefit, n_boot),
        "family_by_model_family": family_by_model_family(benefit),
        "family_ranking_agreement": ranking_agreement(fixed),
        "sugar_snr_contrast": sugar_snr_contrast(benefit, metadata),
    }
    tables["sugar_region_effect"], tables["sugar_region_cells"] = sugar_region(norm)
    tables["lange_msc_region"], tables["lange_msc_cells"] = lange_region(norm)
    for name, table in tables.items():
        table.to_csv(out_dir / f"{name}.csv", index=False)
    return tables


def check_strata(cells: pd.DataFrame) -> dict:
    """Every family aggregate is keyed by metric; a family spanning two metrics would put two
    strata under one family name, so require one metric per family."""
    per_family = cells[cells["vgroup"].eq("fixed")].groupby("family")["metric"].nunique()
    mixed = sorted(per_family[per_family > 1].index)
    return {"status": "fail" if mixed else "pass", "metrics": sorted(cells["metric"].unique()),
            "families_with_two_metrics": mixed}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "dataset_specific_ablation" / "manifest.json"),
                    help="Study 5 manifest (families, variants)")
    ap.add_argument("--fold-scores", default=str(DEFAULT_FOLD_SCORES))
    ap.add_argument("--jobspec", default=str(DEFAULT_JOBSPEC))
    ap.add_argument("--refit-fold-scores", nargs="*", default=[],
                    help="fold-score CSVs from a refit tree; their rows replace matching rows of "
                         "--fold-scores (see load_folds)")
    ap.add_argument("--study1-cells", default=str(DEFAULT_STUDY1_CELLS),
                    help="Study 1 cell_scores.csv for the shared-target agreement check")
    ap.add_argument("--dataset-metadata", default=str(REPO_ROOT / "configs" / "dataset_metadata.json"))
    ap.add_argument("--model-metadata", default=str(REPO_ROOT / "configs" / "models" / "model_metadata.json"))
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "results" / "region_and_family_checks" / "analysis"))
    args = ap.parse_args()

    manifest = json.loads(Path(args.config).read_text())
    metadata = json.loads(Path(args.dataset_metadata).read_text())
    model_meta = json.loads(Path(args.model_metadata).read_text())
    folds, scores = load_folds(Path(args.fold_scores), Path(args.jobspec),
                               [Path(p) for p in args.refit_fold_scores])
    n_all = len(folds)
    folds = drop_excluded_families(folds, manifest)
    print(f"excluded families {manifest.get('excluded_families', {}).get('families', [])}: "
          f"{n_all - len(folds):,} of {n_all:,} fold rows dropped")
    print("fold rows by source:", folds["source"].value_counts().to_dict())
    cells = build_cells(folds, manifest, {m: model_meta[m]["family"] for m in MODEL_TO_FRAMEWORK})
    out_dir = Path(args.out_dir)

    flags = cells[cells["collapsed"]]
    coverage = (cells.groupby(["vgroup", "family", "metric", "model"], as_index=False)
                .agg(n_cells=("key", "size"), n_targets=("key", "nunique"),
                     n_collapsed=("collapsed", "sum")))
    main_tables = run(cells, scores, metadata, out_dir, args.bootstrap, exclude_collapsed=False)
    excl_tables = run(cells, scores, metadata, out_dir / "exclude_collapsed", args.bootstrap,
                      exclude_collapsed=True)
    unif_tables = run(cells, scores, metadata, out_dir / "uniform_bagging", args.bootstrap,
                      exclude_collapsed=False, uniform_bagging=True)
    flags.to_csv(out_dir / "collapse_flags.csv", index=False)
    coverage.to_csv(out_dir / "coverage.csv", index=False)

    keys = ["family", "recipe", "metric"]
    cols = keys + ["verdict", "mean_benefit_vs_none", "n_datasets"]
    cmp = (main_tables["family_consistency"][cols]
           .merge(excl_tables["family_consistency"][cols].rename(
               columns={c: f"{c}_excl" for c in cols[3:]}), on=keys, how="outer")
           .merge(unif_tables["family_consistency"][cols].rename(
               columns={c: f"{c}_unif" for c in cols[3:]}), on=keys, how="outer"))
    fragile = cmp[cmp["verdict"].ne(cmp["verdict_excl"]) | cmp["verdict"].ne(cmp["verdict_unif"])]
    fragile.to_csv(out_dir / "fragile_verdicts.csv", index=False)

    checks = {
        "1_coverage": {"status": "pass", "scoped_rows": len(folds), "cells": len(cells)},
        "2_strata_separate": check_strata(cells),
        "3_study1_agreement": check_study1_agreement(cells, Path(args.study1_cells)),
        "4_sugar_global_reproduces_fixed": check_sugar_global(cells),
        "6_sensitivity": {"status": "pass", "n_collapsed_cells": len(flags),
                          "n_fragile_verdicts": len(fragile),
                          "n_fragile_collapse": int(cmp["verdict"].ne(cmp["verdict_excl"]).sum()),
                          "n_fragile_bagging": int(cmp["verdict"].ne(cmp["verdict_unif"]).sum())},
    }
    (out_dir / "checks.json").write_text(json.dumps(checks, indent=1, default=str))
    failed = [k for k, v in checks.items() if v.get("status") == "fail"]
    print(f"wrote Study 5 analysis to {out_dir} ({len(cells)} cells, {len(flags)} collapsed, "
          f"{len(fragile)} fragile verdicts); checks: "
          + ", ".join(f"{k}={v['status']}" for k, v in checks.items()))
    if failed:
        sys.exit(f"acceptance checks failed: {failed} (see {out_dir / 'checks.json'})")


if __name__ == "__main__":
    main()
