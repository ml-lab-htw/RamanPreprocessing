#!/usr/bin/env python
r"""Small-data ablation (targets with fewer than 50 labelled spectra): is per-target recipe
selection less reliable at small n?

Thin front end to ``scripts/analyze_prep_effects_kfold.py`` (main grid). The normalised score, tie
snapping, tiers (used / fixed-best / oracle), dataset-clustered bootstrap, Friedman/Nemenyi, Elo and
the held-out fixed-best check are imported from that script and from ``analyze_prep_effects.py``
unchanged; only the scope (read from the manifest), the loading of the fold scores, and three
analyses of their own are new. Code and file names keep the study's working name, Study 9.

Scope (all from ``--config``, default ``configs/small_n_study/manifest_bench_v1.json``): the
manifest's ``selection_table`` (10 datasets, 15 regression targets: the ``tiny`` step of
``scripts/build_benchmark_funnel.py``; a ``targets`` list restricts a dataset's targets),
``models_file`` (the main grid's models; PCA-LDA on classification only), the 23
``PRIMARY_ANALYSIS_RECIPES``, ``n_splits`` folds, and the outer CV repeats in ``analysis_repeats``
(``[0]``: one 3-fold CV run, as every study; ``--repeats`` overrides).

Input: per-fold rows from ``scripts/extract_kfold_fold_scores.py`` (``--fold-scores``; default: the
three fold-score files in ``results/small_data/``). If ``--results-root`` exists locally, cells not
in the CSVs are parsed from the pickles there instead.

Metric policy: RMSE (regression). The manifest's classification policy (balanced accuracy, no
bootstrap) applies only to manifests that list classification targets; this one lists none.

Degenerate pools: a (model, target) whose 23 recipe scores are all identical (after the 1e-6
relative tie snapping) carries no information about recipes -- every recipe gets normalised score 0
and within-model rank 1, and as a Friedman block it adds n without adding signal, shrinking the
Nemenyi CD. LightGBM's default ``min_data_in_leaf`` (20) exceeds every Study 9 training fold, so GBM
predicts the training mean on every target under every recipe. Such pools are listed in
``degenerate_pools.csv`` and dropped from the recipe analysis (``--keep-degenerate-pools`` keeps them).
Constant-prediction folds are flagged per cell exactly as in Study 1 (``collapse_flags.csv``, kept).

Outputs (``--out-dir``, default ``results/small_data/analysis``):
  Same names and columns as Study 1 (so ``plot_prep_effects_kfold.py``'s renderers apply):
    coverage.csv, cell_scores.csv, collapse_flags.csv, within_cell_ranks.csv, recipe_summary.csv,
    within_model_summary.csv, global_summary.csv, oracle_vs_used.csv, cd_friedman_nemenyi.csv,
    cd_average_ranks.csv, cd_recipe_pairs.csv, recipe_elo.csv, heldout_fixed_best.csv,
    heldout_fixed_best_splits.csv
  Study 9 only:
    collapse_summary.csv       per (stratum, model): constant-prediction fold rate, flagged cells,
                               degenerate pools.
    degenerate_pools.csv       the (model, target) pools dropped as above.
    per_dataset_selection.csv  per (model, target): recipe picked on two folds of repeat 0, scored
                               on the third (each fold held out in turn), vs the model's Study 1
                               fixed-best recipe and vs `none` on the same held-out folds.
    per_dataset_selection_study1_reference.csv  the same selection on Study 1's own folds (same
                               models and stratum; Study 1 cell_scores.csv): the n >= 50 reference.
    per_dataset_selection_summary.csv  per (stratum, model) and pooled: mean normalised-score gain,
                               % of (model, target) worse / tied / better, dataset-bootstrap CIs.
    per_dataset_selection_nested{,_summary,_study1_reference}.csv  the same three with per-task CV:
                               each fold's recipe is the one with the best bagged validation score
                               inside that fold's training data (``--val-scores``; Study 1:
                               ``--study1-val``), ties to `none`, then alphabetical
                               (``recipe_rule.nested_pick``). Regression only: the Study 9 extract
                               has no validation balanced accuracy.
    study1_vs_study9.csv       per (stratum, model) and pooled: Spearman / Kendall agreement of the
                               23-recipe ordering (mean within-model normalised score) between
                               Study 1 and Study 9; Study 1's fixed-best recipe's position and gain
                               over `none` in Study 9 (dataset-bootstrap CIs over Study 9 datasets).
    study1_vs_study9_recipes.csv  the per-(model, recipe) Study 1 / Study 9 score vectors behind it.
    summary.txt                headline numbers.

Usage
-----
    python scripts/analyze_small_n_study.py --out-dir <new dir>
    python scripts/analyze_small_n_study.py --out-dir <new dir> --bootstrap 0 --heldout-splits 0   # fast pass
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import analyze_prep_effects as ape  # noqa: E402
from sample_series import to_unit, unit_meta  # noqa: E402
import analyze_prep_effects_kfold as apk  # noqa: E402
from build_kfold_jobspecs_study1 import CLASSIFICATION_ONLY_MODELS  # noqa: E402
from generate_prep_configs import PRIMARY_ANALYSIS_RECIPES  # noqa: E402

STRATA = [("classification", "balanced_accuracy", True), ("regression", "rmse", False)]
NO_BOOTSTRAP_STRATA = {"classification"}  # 4 targets / 4 datasets: point estimates only
USED = ape.USED_RECIPE
# The published comparison with the main grid was computed against the per-spectrum split.
DEFAULT_STUDY1_DIR = REPO_ROOT / "results" / "main_grid" / "analysis"
SMALL = REPO_ROOT / "results" / "small_data"
DEFAULT_OUT = SMALL / "analysis"
DEFAULT_FOLD_SCORES = [SMALL / "fold_scores.csv.gz", SMALL / "fold_scores_added_target.csv.gz",
                       SMALL / "fold_scores_octane_number.csv.gz", SMALL / "fold_scores_pooling.csv.gz"]
POOLED = "__mean_over_models__"


# ---------------------------------------------------------------------------------------------
# Scope and loading
# ---------------------------------------------------------------------------------------------

def _expected_cells(manifest: dict, models: list[str], dataset_metadata: dict,
                    repeats: list[int]) -> pd.DataFrame:
    """Every (model, recipe, target, repeat, fold) the manifest defines, with its result path.
    ``n_targets`` is the dataset's target count (checked against dataset_metadata.json); an entry's
    ``targets`` list, if given, selects a subset of them."""
    rows = []
    n_splits = int(manifest["n_splits"])
    for entry in manifest["selection_table"]:
        dataset = entry["dataset_id"]
        meta = dataset_metadata[dataset]
        if int(meta["n_targets"]) != int(entry["n_targets"]):
            raise ValueError(f"{dataset}: manifest n_targets={entry['n_targets']} but "
                             f"dataset_metadata.json says {meta['n_targets']}")
        is_clf = meta["task_type"] == "Classification"
        for model in models:
            if model in CLASSIFICATION_ONLY_MODELS and not is_clf:
                continue
            framework = apk.FRAMEWORK_BY_MODEL[model]
            for recipe in PRIMARY_ANALYSIS_RECIPES:
                # An entry's optional "targets" restricts it to those target indices (the
                # small-data ablation is defined per target, results/benchmark_funnel/tiny.json).
                for target_idx in entry.get("targets", range(int(entry["n_targets"]))):
                    key = f"{dataset}__{target_idx}"
                    for repeat in sorted(set(repeats)):
                        for fold in range(n_splits):
                            rows.append({
                                "model": model, "recipe": recipe, "dataset": dataset,
                                "target_idx": target_idx, "key": key, "repeat": repeat,
                                "fold": fold,
                                "rel_path": (f"{framework}_c1_BAG_L1__recipe_{recipe}/{key}/"
                                             f"{repeat}_{fold}/results.pkl"),
                            })
    return pd.DataFrame(rows)


def _load_extracted(expected: pd.DataFrame, fold_scores: list[Path]) -> pd.DataFrame:
    """Expected cells found in ``extract_kfold_fold_scores.py`` CSVs, in apk's cell schema."""
    extra = pd.concat([pd.read_csv(p) for p in fold_scores], ignore_index=True)
    extra = extra.drop_duplicates("rel_path", keep="last")
    bad = extra[extra["err"].notna()] if "err" in extra else extra.iloc[:0]
    bad = bad[bad["rel_path"].isin(expected["rel_path"])]
    if not bad.empty:
        raise ValueError(f"{len(bad)} extracted row(s) with an error, e.g. "
                         f"{bad.iloc[0]['rel_path']}: {bad.iloc[0]['err']}")
    extra = extra.rename(columns={"problem_type": "task_type"})
    expected_policy = extra["task_type"].map(apk._METRIC_BY_PROBLEM)
    wrong = extra[expected_policy != extra["metric"]]
    if not wrong.empty:
        raise ValueError(f"{len(wrong)} row(s) violate the metric policy, e.g. "
                         f"{wrong.iloc[0]['rel_path']}")
    cols = ["rel_path", "task_type", "metric", "score", "n_bag_folds", "time_train_s",
            "constant_prediction", "num_samples"]
    cells = expected.merge(extra[cols], on="rel_path", how="inner")
    cells["constant_prediction"] = cells["constant_prediction"].astype(bool)
    return cells


def _coverage(expected: pd.DataFrame, cells: pd.DataFrame, dataset_metadata: dict) -> pd.DataFrame:
    def stratum(d):
        meta = dataset_metadata[d]
        if meta["task_type"] != "Classification":
            return "regression"
        return "classification"
    have = cells.groupby(["model", "dataset", "recipe"]).size().rename("n_folds_present")
    want = expected.groupby(["model", "dataset", "recipe"]).size().rename("n_folds_expected")
    cov = pd.concat([want, have], axis=1).fillna(0).astype(int).reset_index()
    cov["n_missing"] = cov["n_folds_expected"] - cov["n_folds_present"]
    cov["task_type"] = cov["dataset"].map(stratum)
    return cov


def _degenerate_pools(per_cell: pd.DataFrame) -> pd.DataFrame:
    """(model, key) pools whose recipe scores are all identical after tie snapping."""
    g = per_cell.groupby(["model", "key", "dataset", "task_type"])
    out = g.agg(n_recipes=("recipe", "size"), n_distinct_scores=("score", "nunique"),
                score=("score", "first"),
                n_cells_constant=("constant_prediction", "sum")).reset_index()
    return out[out["n_distinct_scores"] == 1]


# ---------------------------------------------------------------------------------------------
# Per-dataset recipe selection (Study 8 design, over recipes instead of parameter variants)
# ---------------------------------------------------------------------------------------------

def _pick(val_mean: pd.Series, preferred: list[str], rtol: float) -> str:
    """Best recipe by validation mean (oriented, higher = better). Recipes within ``rtol`` of the
    best are tied; ties go to the first of ``preferred`` in the tie set (the model's fixed default,
    then `none` -- a practitioner keeps the default unless something is strictly better), else to
    the alphabetically first recipe."""
    best = val_mean.max()
    tied = val_mean.index[val_mean >= best - rtol * max(abs(best), 1e-12)]
    for r in preferred:
        if r in tied:
            return r
    return sorted(tied)[0]


def _per_dataset_selection(folds: pd.DataFrame, long: pd.DataFrame, fixed_default: dict,
                           higher_better: bool, rtol: float, nested: bool = False) -> pd.DataFrame:
    """For each (model, target): hold out each fold of repeat 0 in turn, pick the recipe with the
    best mean score on the other two folds, score it on the held-out fold. The arm's score is the
    mean over the three held-out folds -- the same three folds every recipe's own cell score is
    the mean of -- so the Study 1 fixed-best and `none` arms' held-out means are exactly their
    cell scores. All arms are normalised against the model's within-model pool (its 23 recipe
    cell scores on that target), as in Study 8: best = 1, median = 0, clipped, degenerate = 0.
    Selection only sees the two validation folds; the pool is a scale reference only.

    ``nested``: pick per held-out fold by that fold's own ``val_score`` column (per-task CV: the
    bagged out-of-fold validation score inside the fold's training data), exact ties to `none`,
    then alphabetical, as ``recipe_rule.nested_pick``."""
    sign = 1.0 if higher_better else -1.0
    pools = {k: g.set_index("recipe")["score"] for k, g in long.groupby(["model", "key"])}
    rows = []
    for (model, key), sub in folds.groupby(["model", "key"]):
        if (model, key) not in pools:
            continue  # dropped (degenerate) pool
        default = fixed_default.get(model)
        if default is None:
            continue
        piv = sub.pivot_table(index=["repeat", "fold"], columns="recipe", values="score")
        piv = piv.dropna(axis=1)
        if default not in piv or USED not in piv or len(piv) < 2:
            continue
        oriented = sign * piv
        if nested:
            val = sign * sub.pivot_table(index=["repeat", "fold"], columns="recipe",
                                         values="val_score")[piv.columns]
            assert val.notna().all().all(), (model, key, "missing val_score")
        sel_scores, picks = [], []
        for held in oriented.index:
            if nested:
                pick = _pick(val.loc[held], [USED], 0.0)
                picks.append(pick)
                sel_scores.append(piv.loc[held, pick])
                continue
            same_repeat = [i for i in oriented.index if i[0] == held[0] and i != held]
            pick = _pick(oriented.loc[same_repeat].mean(axis=0), [default, USED], rtol)
            picks.append(pick)
            sel_scores.append(piv.loc[held, pick])
        sel = float(np.mean(sel_scores))
        dflt, none = float(piv[default].mean()), float(piv[USED].mean())
        pool = pools[(model, key)]
        norm = lambda v: ape._rank_and_norm(pool, v, higher_better)[1]  # noqa: E731

        def cmp(a, b):  # +1 a better, -1 a worse, 0 tied (relative tolerance)
            if abs(a - b) <= rtol * max(abs(a), abs(b), 1e-12):
                return 0
            return 1 if sign * (a - b) > 0 else -1

        rows.append({
            "model": model, "key": key, "dataset": sub["dataset"].iloc[0],
            "fixed_default": default, "selected_recipes": ";".join(picks),
            "n_distinct_selected": len(set(picks)),
            "frac_folds_selecting_default": float(np.mean([p == default for p in picks])),
            "frac_folds_selecting_none": float(np.mean([p == USED for p in picks])),
            "selected_score": sel, "default_score": dflt, "none_score": none,
            "selected_norm": norm(sel), "default_norm": norm(dflt), "none_norm": norm(none),
            "cmp_vs_default": cmp(sel, dflt), "cmp_vs_none": cmp(sel, none),
            "cmp_default_vs_none": cmp(dflt, none),
        })
    out = pd.DataFrame(rows)
    out["gain_vs_default"] = out["selected_norm"] - out["default_norm"]
    out["gain_vs_none"] = out["selected_norm"] - out["none_norm"]
    out["default_gain_vs_none"] = out["default_norm"] - out["none_norm"]
    return out


_SEL_COLS = ["selected_norm", "default_norm", "none_norm", "gain_vs_default", "gain_vs_none",
             "default_gain_vs_none"]


def _sel_point(df: pd.DataFrame) -> dict:
    rec = {c: df[c].mean() for c in _SEL_COLS}
    for arm in ("vs_default", "vs_none"):
        rec[f"pct_worse_{arm}"] = 100 * (df[f"cmp_{arm}"] < 0).mean()
        rec[f"pct_tied_{arm}"] = 100 * (df[f"cmp_{arm}"] == 0).mean()
        rec[f"pct_better_{arm}"] = 100 * (df[f"cmp_{arm}"] > 0).mean()
    rec["pct_default_worse_than_none"] = 100 * (df["cmp_default_vs_none"] < 0).mean()
    rec["mean_frac_folds_selecting_default"] = df["frac_folds_selecting_default"].mean()
    return rec


def _selection_summary(sel: pd.DataFrame, n_bootstrap: int, seed: int) -> pd.DataFrame:
    """Per model and pooled over models (target-weighted, every (model, target) once), with
    dataset-clustered bootstrap CIs."""
    rows = []
    groups = [(m, g) for m, g in sel.groupby("model")] + [(POOLED, sel)]
    for i, (model, g) in enumerate(groups):
        rec = {"model": model, "n_model_targets": len(g), "n_datasets": g["dataset"].nunique(),
               "fixed_default": g["fixed_default"].iloc[0] if model != POOLED else "",
               **_sel_point(g)}
        if n_bootstrap > 0:
            rng = np.random.default_rng(seed + i)
            draws = [_sel_point(ape._dataset_cluster_resample(g, rng)) for _ in range(n_bootstrap)]
            draws = pd.DataFrame(draws)
            for c in draws.columns:
                rec[f"{c}_ci_low"] = np.percentile(draws[c], 2.5)
                rec[f"{c}_ci_high"] = np.percentile(draws[c], 97.5)
        rows.append(rec)
    return pd.DataFrame(rows)


def _study1_selection_reference(s1_cells: pd.DataFrame, task: str, models: list[str],
                                higher_better: bool, rtol: float, s1_fixed: dict,
                                n_bootstrap: int, seed: int, nested: bool = False) -> pd.DataFrame:
    """The same per-target selection on Study 1's own folds (n >= 50), same models and stratum,
    same tie snapping and degenerate-pool rule: the large-n reference the Study 9 numbers are
    read against. Caveat: Study 1's fixed-best was chosen on these very targets (in-sample over
    all of Study 1's targets of the stratum), which favours the default arm slightly here; the
    gain over `none` has no such asymmetry."""
    folds = s1_cells[(s1_cells["task_type"] == task) & s1_cells["model"].isin(models)
                     & s1_cells["repeat"].eq(0)].copy()
    if folds.empty:
        return pd.DataFrame()
    folds = folds.sort_values(["model", "recipe", "key", "repeat", "fold"], kind="stable")
    per_cell = (folds.groupby(["model", "recipe", "key", "dataset", "task_type"], as_index=False)
                .agg(score=("score", "mean"), constant_prediction=("constant_prediction", "any")))
    per_cell = apk._snap_near_ties(per_cell, rtol)
    deg = _degenerate_pools(per_cell).set_index(["model", "key"]).index
    per_cell = per_cell[~per_cell.set_index(["model", "key"]).index.isin(deg)]
    sel = _per_dataset_selection(folds, per_cell, s1_fixed, higher_better, rtol, nested)
    out = _selection_summary(sel, n_bootstrap, seed)
    return out.assign(n_degenerate_pools_dropped=len(deg))


# ---------------------------------------------------------------------------------------------
# Study 1 vs Study 9
# ---------------------------------------------------------------------------------------------

def _ordered(scores: pd.DataFrame) -> list[str]:
    """Recipes best-first by mean within-model normalised score, mean rank breaking ties --
    the fixed-best criterion of analyze_prep_effects._tiers."""
    return scores.sort_values(["within_norm_score", "within_rank"], ascending=[False, True],
                              kind="stable")["recipe"].tolist()


def _s9_model_means(long: pd.DataFrame) -> pd.DataFrame:
    return (long.groupby(["model", "recipe"])[["within_norm_score", "within_rank"]].mean()
            .reset_index())


def _agreement(s1: pd.DataFrame, s9: pd.DataFrame, s1_fixed: dict) -> list[dict]:
    """Per model in both studies plus pooled over those models."""
    rows = []
    models = sorted(set(s1["model"]) & set(s9["model"]))
    frames = [(m, s1[s1["model"] == m], s9[s9["model"] == m]) for m in models]
    pool = lambda d: (d[d["model"].isin(models)].groupby("recipe")  # noqa: E731
                      [["within_norm_score", "within_rank"]].mean().reset_index())
    frames.append((POOLED, pool(s1), pool(s9)))
    for model, a, b in frames:
        a = a.set_index("recipe")
        b = b.set_index("recipe")
        common = sorted(set(a.index) & set(b.index))
        x, y = a.loc[common, "within_norm_score"], b.loc[common, "within_norm_score"]
        order9 = _ordered(b.reset_index())
        order1 = _ordered(a.reset_index())
        rec = {"model": model, "n_recipes": len(common),
               "spearman": spearmanr(x, y).statistic, "kendall": kendalltau(x, y).statistic,
               "s1_best": order1[0], "s9_best": order9[0],
               "s9_best_norm": b.loc[order9[0], "within_norm_score"],
               "s9_best_position_in_s1": order1.index(order9[0]) + 1,
               "s9_none_position": order9.index(USED) + 1,
               "s1_none_position": order1.index(USED) + 1}
        fb = s1_fixed.get(model) if model != POOLED else None
        if fb is not None and fb in b.index:
            rec.update({"s1_fixed_best": fb, "s1_fixed_best_position_in_s9": order9.index(fb) + 1,
                        "s1_fixed_best_s9_norm": b.loc[fb, "within_norm_score"],
                        "s1_fixed_best_s9_gain_vs_none": (b.loc[fb, "within_norm_score"]
                                                          - b.loc[USED, "within_norm_score"]),
                        "s1_fixed_best_s9_shortfall_vs_s9_best": (
                            b.loc[order9[0], "within_norm_score"] - b.loc[fb, "within_norm_score"])})
        rows.append(rec)
    return rows


def _study1_vs_study9_recipes(s1: pd.DataFrame, long: pd.DataFrame) -> pd.DataFrame:
    """Per (model, recipe) and pooled over the models in both studies: mean within-model
    normalised score in Study 1 and Study 9 (target level) -- the vectors the rank correlations
    in study1_vs_study9.csv are computed on."""
    s9 = _s9_model_means(long)
    models = sorted(set(s1["model"]) & set(s9["model"]))
    m = (s1[s1["model"].isin(models)][["model", "recipe", "within_norm_score"]]
         .rename(columns={"within_norm_score": "s1_within_norm"})
         .merge(s9[["model", "recipe", "within_norm_score"]]
                .rename(columns={"within_norm_score": "s9_within_norm"}), on=["model", "recipe"]))
    pooled = m.groupby("recipe")[["s1_within_norm", "s9_within_norm"]].mean().reset_index()
    return pd.concat([m, pooled.assign(model=POOLED)], ignore_index=True)


def _study1_vs_study9(s1_within: pd.DataFrame, long: pd.DataFrame, s1_fixed: dict,
                      n_bootstrap: int, seed: int) -> pd.DataFrame:
    point = pd.DataFrame(_agreement(s1_within, _s9_model_means(long), s1_fixed))
    if n_bootstrap <= 0:
        return point
    rng = np.random.default_rng(seed)
    cols = ["spearman", "kendall", "s1_fixed_best_s9_norm", "s1_fixed_best_s9_gain_vs_none",
            "s1_fixed_best_position_in_s9", "s9_none_position"]
    draws = []
    for _ in range(n_bootstrap):
        boot = pd.DataFrame(_agreement(s1_within,
                                       _s9_model_means(ape._dataset_cluster_resample(long, rng)),
                                       s1_fixed)).set_index("model").reindex(point["model"])
        draws.append(boot[[c for c in cols if c in boot]])
    point = point.set_index("model")
    for c in cols:
        if c not in point:
            continue
        stacked = np.vstack([d[c].to_numpy(dtype=float) for d in draws])
        with np.errstate(all="ignore"):
            point[f"{c}_ci_low"] = np.nanpercentile(stacked, 2.5, axis=0)
            point[f"{c}_ci_high"] = np.nanpercentile(stacked, 97.5, axis=0)
    return point.reset_index()


# ---------------------------------------------------------------------------------------------
# Summary text
# ---------------------------------------------------------------------------------------------

def _ci(row, col, fmt="{:+.3f}") -> str:
    val = fmt.format(row[col])
    lo, hi = row.get(f"{col}_ci_low"), row.get(f"{col}_ci_high")
    if lo is None or hi is None or pd.isna(lo) or pd.isna(hi):
        return val
    return f"{val} [{fmt.format(lo)}, {fmt.format(hi)}]"


def _summary_text(ctx: dict) -> str:
    L = ctx["lines"]
    out = ["Study 9 (tiny datasets, n < 50) -- recipe-selection analysis",
           f"Generated by scripts/analyze_small_n_study.py; repeats analysed: {ctx['repeats']}",
           ""] + L
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "small_n_study" / "manifest_bench_v1.json"))
    ap.add_argument("--fold-scores", nargs="*", default=None,
                    help="extract_kfold_fold_scores.py CSV(s). Default: the four fold-score files "
                         "in results/small_data/.")
    ap.add_argument("--results-root", default=str(REPO_ROOT / "results" / "kfold" / "study9" / "data"),
                    help="Local Study 9 pickle tree, used for cells missing from --fold-scores "
                         "if it exists.")
    ap.add_argument("--repeats", nargs="+", type=int, default=None,
                    help="Outer CV repeats analysed (default: the manifest's analysis_repeats, [0]).")
    ap.add_argument("--dataset-metadata", default=str(REPO_ROOT / "configs" / "dataset_metadata.json"))
    ap.add_argument("--model-metadata", default=str(REPO_ROOT / "configs" / "models" / "model_metadata.json"))
    ap.add_argument("--study1-dir", default=str(DEFAULT_STUDY1_DIR),
                    help="Study 1 k-fold analysis output (oracle_vs_used.csv, within_model_summary.csv).")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--tie-rtol", type=float, default=1e-6)
    ap.add_argument("--bootstrap", type=int, default=1000,
                    help="Dataset-clustered bootstrap draws (regression only; binary is never "
                         "bootstrapped).")
    ap.add_argument("--heldout-splits", type=int, default=200)
    ap.add_argument("--cd-alpha", type=float, default=0.05)
    ap.add_argument("--keep-degenerate-pools", action="store_true",
                    help="Keep (model, target) pools whose 23 recipe scores are all identical.")
    ap.add_argument("--exclude-collapsed", action="store_true",
                    help="Drop (model, recipe, target) cells with a constant-prediction fold.")
    ap.add_argument("--allow-incomplete", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val-scores", default=str(SMALL / "validation_scores.csv.gz"),
                    help="Fold extract with val_score (joined on rel_path): adds the per-task CV "
                         "variant of the per-dataset selection (regression).")
    ap.add_argument("--study1-val", nargs="*",
                    default=[str(REPO_ROOT / "results" / "main_grid" / "prediction_metrics.csv.gz")],
                    help="Study 1 prediction-metrics extracts with val_score (as "
                         "analyze_study1_native_effects.py --pred-metrics), for the per-task CV "
                         "variant of the Study 1 reference.")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config_path = Path(args.config)
    manifest = json.loads(config_path.read_text())
    repeats = args.repeats if args.repeats is not None else manifest.get("analysis_repeats", [0])
    models = ape._load_models(REPO_ROOT / manifest["models_file"])
    dataset_metadata = json.loads(Path(args.dataset_metadata).read_text())
    dataset_meta = ape._load_dataset_meta(Path(args.dataset_metadata))
    families = apk._model_families(Path(args.model_metadata), models)
    lines: list[str] = []

    def say(msg: str = "") -> None:
        print(msg)
        lines.append(msg)

    # ---- load ------------------------------------------------------------------------------
    expected = _expected_cells(manifest, models, dataset_metadata, repeats)
    fold_scores = args.fold_scores
    if fold_scores is None:
        fold_scores = [str(p) for p in DEFAULT_FOLD_SCORES if p.is_file()]
    cells = (_load_extracted(expected, [Path(p) for p in fold_scores]) if fold_scores
             else expected.iloc[:0].assign(score=np.nan))
    data_root = Path(args.results_root)
    missing = expected[~expected["rel_path"].isin(cells["rel_path"])]
    if not missing.empty and data_root.is_dir():
        local = apk._load_cell_scores(missing, data_root, out_dir / "cell_cache_local.csv",
                                      args.workers, [])
        cells = pd.concat([cells, local], ignore_index=True)
    say(f"Config: {config_path.relative_to(REPO_ROOT) if config_path.is_relative_to(REPO_ROOT) else config_path}")
    say(f"Fold scores: {', '.join(Path(p).name for p in fold_scores) or '-'}")
    say(f"Outer CV repeats analysed: {sorted(set(repeats))} (manifest analysis_repeats: "
        f"{manifest.get('analysis_repeats')})")

    cov = _coverage(expected, cells, dataset_metadata)
    cov.to_csv(out_dir / "coverage.csv", index=False)
    n_missing = int(cov["n_missing"].sum())
    say(f"\n== Coverage ==\nexpected fold results: {len(expected)}  present: {len(cells)}  "
        f"missing: {n_missing}")
    by_stratum = cov.groupby("task_type").agg(models=("model", "nunique"),
                                              datasets=("dataset", "nunique"),
                                              expected=("n_folds_expected", "sum"),
                                              present=("n_folds_present", "sum"))
    say(by_stratum.to_string())
    if n_missing:
        gaps = cov[cov["n_missing"] > 0]
        say(gaps.groupby(["model", "dataset"])["n_missing"].sum().to_string())
        if not args.allow_incomplete:
            sys.exit(f"{n_missing} expected fold result(s) missing; --allow-incomplete to continue.")
    cells.drop(columns=["target_idx"]).to_csv(out_dir / "cell_scores.csv", index=False)
    # Independence unit from here on: the sample series (sample_series.py; the two fuel
    # instruments record the same samples), for every bootstrap and held-out split below.
    cells["dataset"] = to_unit(cells["dataset"])
    dataset_meta = unit_meta(dataset_meta)

    # ---- per cell ---------------------------------------------------------------------------
    cells = cells.sort_values(["model", "recipe", "key", "repeat", "fold"], kind="stable")
    per_cell = (cells.groupby(["model", "recipe", "key", "dataset", "task_type", "metric"],
                              as_index=False)
                .agg(score=("score", "mean"), n_folds=("score", "size"),
                     constant_prediction=("constant_prediction", "any"),
                     time_train_s=("time_train_s", "sum")))
    per_cell = apk._snap_near_ties(per_cell, args.tie_rtol)
    flags = per_cell[per_cell["constant_prediction"]]
    flags.to_csv(out_dir / "collapse_flags.csv", index=False)
    degenerate = _degenerate_pools(per_cell)
    degenerate.to_csv(out_dir / "degenerate_pools.csv", index=False)

    fold_rate = cells.groupby(["task_type", "model"])["constant_prediction"].mean().rename(
        "frac_folds_constant")
    cell_rate = per_cell.groupby(["task_type", "model"])["constant_prediction"].agg(
        n_cells="size", n_cells_flagged="sum")
    n_pools = per_cell.groupby(["task_type", "model"])["key"].nunique().rename("n_pools")
    deg = degenerate.groupby(["task_type", "model"]).size().rename("n_degenerate_pools")
    collapse = pd.concat([fold_rate, cell_rate, n_pools, deg], axis=1).fillna(0).reset_index()
    collapse["n_degenerate_pools"] = collapse["n_degenerate_pools"].astype(int)
    collapse.to_csv(out_dir / "collapse_summary.csv", index=False)
    say("\n== Collapse (constant test predictions; binary = one predicted label, regression = "
        "zero spread) ==")
    say(collapse.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    say(f"Degenerate (model, target) pools -- all 23 recipes tie: {len(degenerate)} "
        f"({'kept' if args.keep_degenerate_pools else 'dropped from the recipe analysis'}); "
        + ", ".join(f"{m}: {n}" for m, n in degenerate.groupby("model").size().items()))

    if not args.keep_degenerate_pools:
        drop = degenerate.set_index(["model", "key"]).index
        per_cell = per_cell[~per_cell.set_index(["model", "key"]).index.isin(drop)]
    if args.exclude_collapsed:
        per_cell = per_cell[~per_cell["constant_prediction"]]
    per_cell["mcc"] = np.nan

    s1_dir = Path(args.study1_dir)
    s1_tiers = pd.read_csv(s1_dir / "oracle_vs_used.csv")
    s1_within = pd.read_csv(s1_dir / "within_model_summary.csv")
    s1_within = s1_within[s1_within["agg_level"] == "target"]
    s1_cells_path = s1_dir / "cell_scores.csv"
    s1_cells = pd.read_csv(s1_cells_path) if s1_cells_path.is_file() else None
    if args.val_scores:
        v = pd.read_csv(args.val_scores, usecols=["rel_path", "val_score"]).drop_duplicates("rel_path")
        cells = cells.drop(columns="val_score", errors="ignore").merge(v, on="rel_path", how="left")
    if args.study1_val and s1_cells is not None:
        from analyze_study1_native_effects import load_pred_metrics
        pm = load_pred_metrics([Path(x) for x in args.study1_val], s1_cells[s1_cells["repeat"] == 0])
        s1_cells = s1_cells.merge(pm[["model", "recipe", "key", "fold", "val_score"]],
                                  on=["model", "recipe", "key", "fold"], how="left")
    if s1_cells is None:
        say(f"(no {s1_cells_path}: Study 1 per-target selection reference skipped)")

    frames = {k: [] for k in ["cell_ranks", "within", "recipe", "tiers", "cd_summary", "cd_ranks",
                              "cd_pairs", "elo", "heldout", "heldout_splits", "selection",
                              "selection_summary", "selection_s1", "s1s9", "s1s9_recipes",
                              "nested", "nested_summary", "nested_s1"]}
    for task_idx, (task, metric, hb) in enumerate(STRATA):
        long = per_cell[per_cell["task_type"] == task].drop(columns=["task_type", "metric"])
        if long.empty:
            continue
        nboot = 0 if task in NO_BOOTSTRAP_STRATA else args.bootstrap
        stratum = {"task_type": task, "metric": metric}
        say(f"\n==================== {task} ({metric}, {'higher' if hb else 'lower'} is better)"
            f" ====================")
        say(f"{long['key'].nunique()} targets, {long['dataset'].nunique()} datasets, "
            f"{long['model'].nunique()} models ({', '.join(sorted(long['model'].unique()))}); "
            f"bootstrap draws: {nboot}"
            + ("  -- ANECDOTAL: point estimates only" if task in NO_BOOTSTRAP_STRATA else ""))
        long = long.merge(dataset_meta, on="dataset", how="left")
        long = ape._add_within_model_stats(long, hb)
        long = ape._add_global_stats(long, hb)
        long = ape._add_beats_used(long, hb)
        frames["cell_ranks"].append(
            long[["model", "recipe", "key", "dataset", "domain", "score", "within_rank",
                  "within_norm_score", "global_rank", "global_norm_score", "beats_used"]]
            .assign(task_type=task, metric=metric, higher_better=hb,
                    model_family=long["model"].map(families)))
        seed = 20261021 + 1000 * task_idx
        for i, level in enumerate(ape.AGG_LEVELS):
            frames["within"].append(ape._aggregate_level_ci(long, level, nboot, seed + i)
                                    .assign(**stratum))
            frames["recipe"].append(ape._recipe_level_ci(long, level, nboot, seed + 500 + i)
                                    .assign(**stratum))
        tiers = ape._tiers_ci(long, hb, nboot, seed + 900)
        frames["tiers"].append(tiers.assign(**stratum))
        cd_summary, cd_ranks, cd_pairs = apk._cd_analysis(long, args.cd_alpha)
        frames["cd_summary"].append(cd_summary.assign(**stratum))
        frames["cd_ranks"].append(cd_ranks.assign(**stratum))
        frames["cd_pairs"].append(cd_pairs.assign(**stratum))
        frames["elo"].append(apk._elo_analysis(long, nboot, seed + 700).assign(**stratum))
        if args.heldout_splits > 0:
            heldout, heldout_splits = apk._heldout_fixed_best(long, args.heldout_splits, seed + 800, hb)
            frames["heldout"].append(heldout.assign(**stratum))
            frames["heldout_splits"].append(heldout_splits.assign(**stratum))
        else:
            heldout = None

        # --- (1) recipe ranking --------------------------------------------------------------
        rec = frames["recipe"][-len(ape.AGG_LEVELS)].sort_values("within_norm_score", ascending=False)
        rec = rec.reset_index(drop=True)
        say("\n-- Recipe ranking: mean within-model normalised score, target level, pooled over "
            "models (95% dataset-bootstrap CI) --")
        for pos, row in rec.iterrows():
            say(f"  {pos + 1:2d}. {row['recipe']:18s} {_ci(row, 'within_norm_score', '{:.3f}')}"
                f"   win rate vs none {row['win_rate']:.2f}")
        for lvl_frame in frames["recipe"][-len(ape.AGG_LEVELS) + 1:]:
            lv = lvl_frame.sort_values("within_norm_score", ascending=False)["recipe"].tolist()
            say(f"  [{lvl_frame['agg_level'].iloc[0]} level] top 3: {', '.join(lv[:3])}; "
                f"none at {lv.index(USED) + 1}/{len(lv)}")
        for _, row in cd_summary.iterrows():
            say(f"  Friedman ({row['blocking']}, n={row['n_blocks']}): p={row['friedman_p']:.2g}, "
                f"CD={row['cd']:.2f}; best {row['best_recipe']} ({row['best_avg_rank']:.2f}), none "
                f"{row['none_avg_rank']:.2f} (position {row['none_position']}); separated better "
                f"than none: {row['separated_better_than_none'] or '-'}; worse: "
                f"{row['separated_worse_than_none'] or '-'}")

        # --- tiers ----------------------------------------------------------------------------
        say("\n-- Used (none) / Study 9 fixed-best / oracle, global normalised score; gain = "
            "fixed-best minus none (within-model normalised score) --")
        for _, row in tiers.iterrows():
            say(f"  {row['model']:7s} fixed-best {row['fixed_best_recipe']:18s} "
                f"gain within {_ci(row, 'gain_within_norm')}  global {_ci(row, 'gain_global_norm')}"
                f"  | used {row['used_global_norm']:.3f} fixed {row['fixed_best_global_norm']:.3f}"
                f" oracle {row['oracle_global_norm']:.3f}")

        # --- (2) held-out fixed-best -----------------------------------------------------------
        if heldout is not None:
            say(f"\n-- Held-out fixed-best ({args.heldout_splits} random dataset halves; select on "
                "one half, gain over none on the other; within-model normalised score, 2.5-97.5% "
                "over splits) --")
            if heldout["few_datasets_flag"].any():
                say("  (fewer than 3 datasets per half: ANECDOTAL)")
            for _, row in heldout.iterrows():
                say(f"  {row['model']:21s} held-out {row['heldout_gain_within_norm_mean']:+.3f} "
                    f"[{row['heldout_gain_within_norm_p2.5']:+.3f}, "
                    f"{row['heldout_gain_within_norm_p97.5']:+.3f}]  in-sample (eval half) "
                    f"{row['insample_eval_half_gain_within_norm_mean']:+.3f}  "
                    f"P(held-out>0)={row['frac_heldout_gain_within_positive']:.2f}  match full "
                    f"fixed-best {row['match_rate_full_fixed_best']:.2f}")

        # --- (3) per-dataset selection --------------------------------------------------------
        s1_fixed = (s1_tiers[s1_tiers["task_type"] == task].set_index("model")["fixed_best_recipe"]
                    .to_dict())
        fold_rows = cells[(cells["task_type"] == task)
                          & cells.set_index(["model", "key"]).index.isin(
                              long.set_index(["model", "key"]).index.unique())]
        sel = _per_dataset_selection(fold_rows, long, s1_fixed, hb, args.tie_rtol)
        sel_sum = _selection_summary(sel, nboot, seed + 600)
        frames["selection"].append(sel.assign(**stratum))
        frames["selection_summary"].append(sel_sum.assign(**stratum))
        say("\n-- Per-dataset recipe selection (pick on 2 folds of repeat 0, score on the 3rd), "
            "vs the model's Study 1 fixed-best recipe and vs none; within-model normalised score --")
        for _, row in sel_sum.iterrows():
            say(f"  {row['model']:21s} {row['fixed_default'] or '':18s} n={row['n_model_targets']:3d}"
                f"  sel-default {_ci(row, 'gain_vs_default')}  sel-none {_ci(row, 'gain_vs_none')}"
                f"  default-none {_ci(row, 'default_gain_vs_none')}  worse than default "
                f"{row['pct_worse_vs_default']:.0f}% (tied {row['pct_tied_vs_default']:.0f}%), worse "
                f"than none {row['pct_worse_vs_none']:.0f}%")
        if s1_cells is not None:
            s1_nboot = 0 if task in NO_BOOTSTRAP_STRATA else args.bootstrap
            ref = _study1_selection_reference(s1_cells, task, sorted(long["model"].unique()), hb,
                                              args.tie_rtol, s1_fixed, s1_nboot, seed + 650)
            if not ref.empty:
                frames["selection_s1"].append(ref.assign(**stratum))
                say(f"  Study 1 reference (n >= 50; same models, same procedure; S1 fixed-best is "
                    f"in-sample there; {int(ref['n_degenerate_pools_dropped'].iloc[0])} degenerate "
                    "pools dropped):")
                for _, row in ref.iterrows():
                    say(f"  {row['model']:21s} {row['fixed_default'] or '':18s} "
                        f"n={row['n_model_targets']:3d}  sel-default {_ci(row, 'gain_vs_default')}"
                        f"  sel-none {_ci(row, 'gain_vs_none')}  default-none "
                        f"{_ci(row, 'default_gain_vs_none')}  worse than default "
                        f"{row['pct_worse_vs_default']:.0f}% (tied {row['pct_tied_vs_default']:.0f}%),"
                        f" worse than none {row['pct_worse_vs_none']:.0f}%")

        # --- (3b) per-dataset selection by per-task CV (regression) ---------------------------
        if args.val_scores and task == "regression":
            nst = _per_dataset_selection(fold_rows, long, s1_fixed, hb, args.tie_rtol, nested=True)
            nst_sum = _selection_summary(nst, nboot, seed + 600)
            frames["nested"].append(nst.assign(**stratum))
            frames["nested_summary"].append(nst_sum.assign(**stratum))
            pooled = nst_sum[nst_sum["model"] == POOLED].iloc[0]
            say(f"\n-- Per-dataset selection by per-task CV: sel-none {_ci(pooled, 'gain_vs_none')}, "
                f"sel-default {_ci(pooled, 'gain_vs_default')}, worse than none "
                f"{pooled['pct_worse_vs_none']:.0f}% --")
            if args.study1_val and s1_cells is not None:
                ref = _study1_selection_reference(s1_cells, task, sorted(long["model"].unique()), hb,
                                                  args.tie_rtol, s1_fixed, args.bootstrap, seed + 650,
                                                  nested=True)
                frames["nested_s1"].append(ref.assign(**stratum))
                pooled = ref[ref["model"] == POOLED].iloc[0]
                say(f"  Study 1 reference: sel-none {_ci(pooled, 'gain_vs_none')}, worse than none "
                    f"{pooled['pct_worse_vs_none']:.0f}%")

        # --- (4) Study 1 vs Study 9 -----------------------------------------------------------
        s1w = s1_within[s1_within["task_type"] == task][["model", "recipe", "within_norm_score",
                                                          "within_rank"]]
        s1s9 = _study1_vs_study9(s1w, long, s1_fixed, nboot, seed + 300)
        frames["s1s9"].append(s1s9.assign(**stratum))
        frames["s1s9_recipes"].append(_study1_vs_study9_recipes(s1w, long).assign(**stratum))
        s1_targets = int(s1_tiers[s1_tiers["task_type"] == task]["n_targets"].max())
        say(f"\n-- Study 1 ({s1_targets} targets) vs Study 9: Spearman of the 23-recipe ordering, "
            "Study 1 fixed-best's position and gain over none in Study 9 --")
        for _, row in s1s9.iterrows():
            fb = row.get("s1_fixed_best")
            fb_txt = (f"S1 fixed-best {fb} -> S9 position {int(row['s1_fixed_best_position_in_s9'])}"
                      f"/23, gain vs none {_ci(row, 's1_fixed_best_s9_gain_vs_none')}"
                      if isinstance(fb, str) else "")
            say(f"  {row['model']:21s} rho {_ci(row, 'spearman', '{:+.2f}')}  S9 best "
                f"{row['s9_best']} (S1 pos {row['s9_best_position_in_s1']}); none S1 "
                f"{row['s1_none_position']} / S9 {row['s9_none_position']}  {fb_txt}")

    lead = ["task_type", "metric"]

    def write(key, name):
        if frames[key]:
            df = pd.concat(frames[key], ignore_index=True)
            df[lead + [c for c in df.columns if c not in lead]].to_csv(out_dir / name, index=False)

    write("cell_ranks", "within_cell_ranks.csv")
    write("recipe", "recipe_summary.csv")
    write("within", "within_model_summary.csv")
    within_all = pd.concat(frames["within"], ignore_index=True)
    within_all[["model", "recipe", "task_type", "metric", "agg_level", "global_rank",
                "global_norm_score", "n_units"]].to_csv(out_dir / "global_summary.csv", index=False)
    write("tiers", "oracle_vs_used.csv")
    write("cd_summary", "cd_friedman_nemenyi.csv")
    write("cd_ranks", "cd_average_ranks.csv")
    write("cd_pairs", "cd_recipe_pairs.csv")
    write("elo", "recipe_elo.csv")
    write("heldout", "heldout_fixed_best.csv")
    write("heldout_splits", "heldout_fixed_best_splits.csv")
    write("selection", "per_dataset_selection.csv")
    write("selection_summary", "per_dataset_selection_summary.csv")
    write("selection_s1", "per_dataset_selection_study1_reference.csv")
    write("nested", "per_dataset_selection_nested.csv")
    write("nested_summary", "per_dataset_selection_nested_summary.csv")
    write("nested_s1", "per_dataset_selection_nested_study1_reference.csv")
    write("s1s9", "study1_vs_study9.csv")
    write("s1s9_recipes", "study1_vs_study9_recipes.csv")
    (out_dir / "summary.txt").write_text(_summary_text({"lines": lines, "repeats": sorted(set(repeats))}))
    print(f"\nWritten to {out_dir}")


if __name__ == "__main__":
    main()
