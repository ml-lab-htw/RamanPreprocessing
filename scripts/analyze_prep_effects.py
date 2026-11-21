#!/usr/bin/env python
r"""Phase 4: aggregate preprocessing-recipe effects across the model grid.

Answers this study's core question -- which preprocessing recipe helps which model, under
which conditions -- from the per-recipe metrics CSVs (``results/<run>/metrics/*.csv``,
produced by ``run_benchmark.py --step metrics``, one directory per recipe in
``scripts/generate_prep_configs.py::RECIPES``).

Standalone script: run directly, no orchestrator needed --
    python scripts/analyze_prep_effects.py --results-root results --run-prefix pilot_prep_

Two comparison sets are reported, because they answer different questions:
  * **within-model**: this (model, recipe)'s score ranked/normalized against that SAME
    model's other primary-analysis recipes on the same target. Directly answers "which recipe is best
    for this model" -- the primary research question. Not a leaderboard artifact: a
    higher-parameter model doesn't inflate another model's within-model numbers.
  * **global**: this (model, recipe)'s score ranked/normalized against the WHOLE grid
    (every model x every recipe) on that target. Answers "how good is this configuration
    overall" -- e.g. whether a TFM with no preprocessing already beats every DL model at
    its best recipe. Uses this study's own grid as the comparison population (no external
    leaderboard file needed, unlike raman_bench_paper's ablation_preprocessing.py, which
    compares against a separate v1_default run).

Normalized score follows the Salinas & Erickson (TabRepo) convention used elsewhere in the
RamanBench ecosystem: best of the comparison set -> 1, median -> 0, clipped at 0. Rank is
competition ranking (ties share the better place): rank = 1 + count(strictly better).

Recipe-selection tiers, low to high leakage (per model, within-model comparison set):
  * "used": the ``none`` recipe (augmentation-only baseline). This study's own reference
    point -- NOT necessarily each model's published literature default (PLS/Ridge/KNN may
    have different canonical recipes in other work); stated explicitly as a scope choice,
    not silently assumed.
  * "fixed_best": the single recipe with the lowest mean within-model rank across ALL
    targets -- chosen once, the way a real deployment would pick one pipeline. No
    per-target leakage.
  * "oracle": the best of that model's recipes selected INDEPENDENTLY per target, using
    that target's own score. A genuine upper bound, not an achievable protocol.

Robustness (docs/studies.md (Analysis conventions)): win-rate-vs-none and within-model rank
are each computed at three aggregation levels -- target (finest grain, weights multi-target
datasets more), dataset (average targets within a dataset first), domain (average datasets
within a domain first, using configs/dataset_metadata.json's ``domain`` field) -- so a
recipe's apparent effect can be checked for stability across grains, not just reported once.

Known exclusions applied before aggregation:
  * Missing (model, recipe, key) cells (failed/OOM/excluded runs -- see
    docs/studies.md (Models)'s "Pilot QA: known, permanent gaps" section) are simply absent
    from the metrics CSVs and therefore from every mean computed here -- no special-casing
    needed, but a model/recipe with materially fewer available targets than others gets a
    coverage warning (partial rows are not comparable to full ones).
  * SANet collapse-to-constant-prediction (docs/studies.md (Models)'s SANet note,
    same issue #10 thread as RamanTransformer): flagged via Matthews correlation
    coefficient == 0, sklearn's return value when the confusion matrix has a zero row/column
    -- the standard signature of a classifier that always predicts one class. This is a
    proxy for issue #10's own "exact DUMMY-baseline match" method (no DUMMY model run in
    this grid to compare against directly) -- documented substitution, not the original
    method. Flagged rows are excluded from all aggregates and counted in the printed report.

Outputs (under ``<results-root>/analysis/``):
  within_model_summary.csv   per (model, recipe, task_type): mean within-model rank/norm
                              score/win-rate-vs-none at each aggregation level
  global_summary.csv         per (model, recipe, task_type): mean global rank/norm score
  oracle_vs_used.csv         per (model, task_type): used/fixed_best/oracle tiers
  sanet_collapse_flags.csv   flagged (model=SANET, recipe, key) rows, excluded from the above
  spectral_quality_effects.csv
                              domain-adjusted change in recipe benefit per +10 proxy dB,
                              by task, model family, and recipe, with dataset-bootstrap intervals
  spectral_quality_dataset_benefits.csv
                              dataset-level normalized-score benefit rows underlying those fits
  spectral_quality_tertiles.csv
                              low/middle/high within-task sensitivity summary (secondary only)

Usage
-----
    python scripts/analyze_prep_effects.py
    python scripts/analyze_prep_effects.py --results-root results --run-prefix pilot_prep_
"""

from __future__ import annotations

import argparse
import binascii
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from recipe_rule import median_rule  # noqa: E402
from generate_prep_configs import PRIMARY_ANALYSIS_RECIPES  # noqa: E402

# The generated recipe roster is intentionally broader than the primary comparison set.  Import
# the explicit scope so deferred/sensitivity recipes can never silently enter ranks or oracles.
RECIPE_NAMES = list(PRIMARY_ANALYSIS_RECIPES)
USED_RECIPE = "none"

TASKS = [
    ("classification", "classification_metrics.csv", "f1_score", True),
    ("regression", "regression_metrics.csv", "rmse", False),
]

AGG_LEVELS = ["target", "dataset", "domain"]
MIN_QUALITY_BOOTSTRAP_DATASETS = 10


def _load_models(models_path: Path) -> list[str]:
    with open(models_path) as f:
        return json.load(f)


def _load_dataset_meta(meta_path: Path) -> pd.DataFrame:
    with open(meta_path) as f:
        meta = json.load(f)
    required = {"domain", "spectral_quality_proxy_db"}
    missing = {k: sorted(required - set(v)) for k, v in meta.items() if required - set(v)}
    if missing:
        raise ValueError(f"Dataset metadata lacks conditional-analysis fields: {missing}")
    return pd.DataFrame([{
        "dataset": k,
        "domain": v["domain"],
        "spectral_quality_proxy_db": v["spectral_quality_proxy_db"],
    } for k, v in meta.items()])


def _load_model_families(path: Path, models: list[str]) -> dict[str, str]:
    metadata = json.loads(path.read_text())
    missing = sorted(set(models) - set(metadata))
    extra = sorted(set(metadata) - set(models))
    if missing or extra:
        raise ValueError(f"Model metadata/grid mismatch: missing={missing}, extra={extra}")
    return {model: metadata[model]["family"] for model in models}


def _recipe_metric_path(results_root: Path, run_prefix: str, recipe: str, metric_file: str) -> Path:
    return results_root / f"{run_prefix}{recipe}" / "metrics" / metric_file


def _dataset_id_from_key(key: str, target_idx) -> str:
    """"<dataset_id>_<target_idx>" -> "<dataset_id>". The metrics CSV's own "dataset"
    column is a display name (e.g. "Pathogenic Bacteria"), not the dataset_id key used
    in configs/dataset_metadata.json (e.g. "bacteria_identification") -- derive it from
    "key" instead, since dataset_id itself can contain underscores so a naive rsplit
    isn't safe without anchoring on the known numeric suffix.
    """
    suffix = f"_{int(target_idx)}"
    assert key.endswith(suffix), f"key {key!r} does not end with expected suffix {suffix!r}"
    return key[: -len(suffix)]


def _load_recipe_scores(results_root: Path, run_prefix: str, recipe: str,
                         metric_file: str, metric: str) -> pd.DataFrame:
    """Per (model, key) mean-over-seed score for one recipe, or empty."""
    path = _recipe_metric_path(results_root, run_prefix, recipe, metric_file)
    if not path.is_file():
        return pd.DataFrame(columns=["model", "key", "dataset", "score", "mcc"])
    df = pd.read_csv(path)
    if metric not in df.columns:
        return pd.DataFrame(columns=["model", "key", "dataset", "score", "mcc"])
    df = df.copy()
    df["dataset_id"] = [_dataset_id_from_key(k, t) for k, t in zip(df["key"], df["target_idx"])]
    agg = {metric: "mean"}
    if "matthews_corrcoef" in df.columns:
        agg["matthews_corrcoef"] = "mean"
    g = df.groupby(["model", "key", "dataset_id"]).agg(agg).reset_index()
    g = g.rename(columns={metric: "score", "matthews_corrcoef": "mcc", "dataset_id": "dataset"})
    if "mcc" not in g.columns:
        g["mcc"] = np.nan
    g["recipe"] = recipe
    return g[["model", "recipe", "key", "dataset", "score", "mcc"]]


def _collect_long(results_root: Path, run_prefix: str, metric_file: str, metric: str,
                   models: list[str]) -> pd.DataFrame:
    frames = [_load_recipe_scores(results_root, run_prefix, r, metric_file, metric)
              for r in RECIPE_NAMES]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()
    long = pd.concat(frames, ignore_index=True)
    return long[long["model"].isin(models)]


def _flag_sanet_collapse(long: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split off SANET rows with mcc == 0 (constant-prediction proxy, see module docstring).

    Returns (clean, flagged).
    """
    is_sanet = long["model"] == "SANET"
    collapsed = is_sanet & long["mcc"].fillna(1.0).abs().lt(1e-9)
    flagged = long[collapsed].copy()
    clean = long[~collapsed].copy()
    return clean, flagged


def _rank_and_norm(pool: pd.Series, target_value: float, higher_better: bool) -> tuple[float, float]:
    """Competition rank + TabRepo-style normalized score of target_value within pool
    (pool includes target_value itself)."""
    if higher_better:
        n_better = int((pool > target_value).sum())
        e = pool
        e_self = target_value
    else:
        n_better = int((pool < target_value).sum())
        e = -pool
        e_self = -target_value
    rank = n_better + 1
    med, best = e.median(), e.max()
    denom = best - med
    # Same convention as RamanBench's leaderboard._per_dataset_scores: a degenerate pool
    # (best == median, e.g. a model collapsed to one prediction under most recipes) scores 0.
    norm = float((e_self - med) / denom) if denom > 1e-9 else 0.0
    return rank, min(max(norm, 0.0), 1.0)


def _add_within_model_stats(long: pd.DataFrame, higher_better: bool) -> pd.DataFrame:
    """Per row: rank/norm_score among the SAME model's recipes on the SAME key."""
    out_rank, out_norm = [], []
    for (model, key), sub in long.groupby(["model", "key"]):
        pool = sub.set_index("recipe")["score"]
        for recipe, val in pool.items():
            r, n = _rank_and_norm(pool, val, higher_better)
            out_rank.append((model, key, recipe, r))
            out_norm.append((model, key, recipe, n))
    rank_df = pd.DataFrame(out_rank, columns=["model", "key", "recipe", "within_rank"])
    norm_df = pd.DataFrame(out_norm, columns=["model", "key", "recipe", "within_norm_score"])
    return long.merge(rank_df, on=["model", "key", "recipe"]).merge(
        norm_df, on=["model", "key", "recipe"])


def _add_global_stats(long: pd.DataFrame, higher_better: bool) -> pd.DataFrame:
    """Per row: rank/norm_score among the WHOLE grid (every model x every recipe) on
    the SAME key."""
    out_rank, out_norm = [], []
    for key, sub in long.groupby("key"):
        pool = sub.set_index(["model", "recipe"])["score"]
        for (model, recipe), val in pool.items():
            r, n = _rank_and_norm(pool, val, higher_better)
            out_rank.append((model, recipe, key, r))
            out_norm.append((model, recipe, key, n))
    rank_df = pd.DataFrame(out_rank, columns=["model", "recipe", "key", "global_rank"])
    norm_df = pd.DataFrame(out_norm, columns=["model", "recipe", "key", "global_norm_score"])
    return long.merge(rank_df, on=["model", "recipe", "key"]).merge(
        norm_df, on=["model", "recipe", "key"])


def _add_beats_used(long: pd.DataFrame, higher_better: bool) -> pd.DataFrame:
    used = (long[long["recipe"] == USED_RECIPE][["model", "key", "score"]]
            .rename(columns={"score": "used_score"}))
    m = long.merge(used, on=["model", "key"], how="left")
    m["beats_used"] = (m["score"] > m["used_score"]) if higher_better else (m["score"] < m["used_score"])
    return m


def _aggregate_level(long: pd.DataFrame, level: str) -> pd.DataFrame:
    """Collapse to one row per (model, recipe, <level-unit>) by averaging, then average
    over units -- i.e. equal weighting per dataset/domain instead of per target."""
    if level == "target":
        unit_cols = ["model", "recipe", "key"]
    elif level == "dataset":
        unit_cols = ["model", "recipe", "dataset"]
    elif level == "domain":
        unit_cols = ["model", "recipe", "domain"]
    else:
        raise ValueError(level)
    per_unit = (long.groupby(unit_cols)
                .agg(within_rank=("within_rank", "mean"),
                     within_norm_score=("within_norm_score", "mean"),
                     global_rank=("global_rank", "mean"),
                     global_norm_score=("global_norm_score", "mean"),
                     win_rate=("beats_used", "mean"))
                .reset_index())
    return (per_unit.groupby(["model", "recipe"])
            .agg(within_rank=("within_rank", "mean"),
                 within_norm_score=("within_norm_score", "mean"),
                 global_rank=("global_rank", "mean"),
                 global_norm_score=("global_norm_score", "mean"),
                 win_rate=("win_rate", "mean"),
                 n_units=(unit_cols[-1], "nunique"))
            .reset_index()
            .assign(agg_level=level))


_AGG_METRIC_COLS = ["within_rank", "within_norm_score", "global_rank",
                    "global_norm_score", "win_rate"]


def _aggregate_recipe_level(long: pd.DataFrame, level: str) -> pd.DataFrame:
    """Like ``_aggregate_level`` but pooled over models: one row per recipe, equal weight
    per level-unit. This is the headline 'does recipe X beat none on average' summary."""
    if level == "target":
        unit = "key"
    elif level == "dataset":
        unit = "dataset"
    else:
        unit = "domain"
    per_unit = (long.groupby(["recipe", unit])
                .agg(within_rank=("within_rank", "mean"),
                     within_norm_score=("within_norm_score", "mean"),
                     global_rank=("global_rank", "mean"),
                     global_norm_score=("global_norm_score", "mean"),
                     win_rate=("beats_used", "mean"))
                .reset_index())
    return (per_unit.groupby("recipe")
            .agg(within_rank=("within_rank", "mean"),
                 within_norm_score=("within_norm_score", "mean"),
                 global_rank=("global_rank", "mean"),
                 global_norm_score=("global_norm_score", "mean"),
                 win_rate=("win_rate", "mean"),
                 n_units=(unit, "nunique"))
            .reset_index()
            .assign(agg_level=level))


def _recipe_level_ci(long: pd.DataFrame, level: str, n_bootstrap: int,
                     seed: int) -> pd.DataFrame:
    point = _aggregate_recipe_level(long, level).set_index("recipe")
    for col in _AGG_METRIC_COLS:
        point[f"{col}_ci_low"] = np.nan
        point[f"{col}_ci_high"] = np.nan
    if n_bootstrap <= 0:
        return point.reset_index()
    rng = np.random.default_rng(seed)
    draws = {col: [] for col in _AGG_METRIC_COLS}
    for _ in range(n_bootstrap):
        boot = _aggregate_recipe_level(_dataset_cluster_resample(long, rng), level)
        boot = boot.set_index("recipe").reindex(point.index)
        for col in _AGG_METRIC_COLS:
            draws[col].append(boot[col].to_numpy())
    for col in _AGG_METRIC_COLS:
        with np.errstate(all="ignore"):
            stacked = np.vstack(draws[col])
            point[f"{col}_ci_low"] = np.nanpercentile(stacked, 2.5, axis=0)
            point[f"{col}_ci_high"] = np.nanpercentile(stacked, 97.5, axis=0)
    return point.reset_index()


def _dataset_cluster_resample(long: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """One dataset-clustered bootstrap replicate: resample whole datasets with replacement
    (all model/recipe/seed rows for a dataset move together), giving each drawn copy fresh
    ``dataset``/``key`` ids so duplicates are not silently collapsed by a later groupby."""
    groups = {d: g for d, g in long.groupby("dataset", sort=False)}
    unique = np.array(list(groups))
    parts = []
    for i, d in enumerate(rng.choice(unique, size=len(unique), replace=True)):
        g = groups[d].copy()
        g["dataset"] = g["dataset"].astype(str) + f"#{i}"
        g["key"] = g["key"].astype(str) + f"#{i}"
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def _aggregate_level_ci(long: pd.DataFrame, level: str, n_bootstrap: int,
                        seed: int) -> pd.DataFrame:
    """``_aggregate_level`` plus dataset-clustered 95% percentile CIs on every metric.

    Same clustering as the spectral-quality bootstrap: between-dataset variability, not
    within-dataset pseudo-replication. ``n_bootstrap <= 0`` -> NaN CI columns (fast path).
    """
    point = _aggregate_level(long, level).set_index(["model", "recipe"])
    for col in _AGG_METRIC_COLS:
        point[f"{col}_ci_low"] = np.nan
        point[f"{col}_ci_high"] = np.nan
    if n_bootstrap <= 0:
        return point.reset_index()
    rng = np.random.default_rng(seed)
    draws = {col: [] for col in _AGG_METRIC_COLS}
    for _ in range(n_bootstrap):
        boot = _aggregate_level(_dataset_cluster_resample(long, rng), level)
        boot = boot.set_index(["model", "recipe"]).reindex(point.index)
        for col in _AGG_METRIC_COLS:
            draws[col].append(boot[col].to_numpy())
    for col in _AGG_METRIC_COLS:
        stacked = np.vstack(draws[col])
        with np.errstate(all="ignore"):
            point[f"{col}_ci_low"] = np.nanpercentile(stacked, 2.5, axis=0)
            point[f"{col}_ci_high"] = np.nanpercentile(stacked, 97.5, axis=0)
    return point.reset_index()


def median_rule_wide(wide: pd.DataFrame, higher_better: bool) -> str:
    """Median rule (``recipe_rule.median_rule``) on a targets x recipes table of raw scores."""
    none = wide[USED_RECIPE]
    E = (-(wide.sub(none, axis=0)) if higher_better else np.log(wide.div(none, axis=0)))
    return median_rule(E.drop(columns=USED_RECIPE), "classification" if higher_better else "regression")


def _tiers(long: pd.DataFrame, higher_better: bool) -> pd.DataFrame:
    """Per model: used / fixed_best / oracle tiers (within-model comparison set)."""
    rows = []
    for model, sub in long.groupby("model"):
        wide = sub.pivot_table(index="key", columns="recipe", values="score")
        if USED_RECIPE not in wide.columns:
            continue
        # Fixed-best (the model's best recipe) = median rule on the native effects against
        # ``none`` (``recipe_rule.median_rule``); was the highest mean
        # within-model normalised score.
        fixed_best_recipe = median_rule_wide(wide, higher_better)
        oracle_per_key = wide.max(axis=1) if higher_better else wide.min(axis=1)

        used_sub = sub[sub["recipe"] == USED_RECIPE]
        fixed_sub = sub[sub["recipe"] == fixed_best_recipe]

        oracle_global_rank, oracle_global_norm = [], []
        for key, val in oracle_per_key.dropna().items():
            key_pool = long.loc[long["key"] == key].set_index(["model", "recipe"])["score"]
            # oracle isn't tied to one recipe identity, so look up its GLOBAL standing
            # by temporarily inserting its value into the full-grid pool for that key.
            pool = pd.concat([key_pool, pd.Series({(model, "__oracle__"): val})])
            r, n = _rank_and_norm(pool, val, higher_better)
            oracle_global_rank.append(r)
            oracle_global_norm.append(n)

        rows.append({
            "model": model,
            "used_recipe": USED_RECIPE,
            "used_within_rank": used_sub["within_rank"].mean(),
            "used_within_norm": used_sub["within_norm_score"].mean(),
            "used_global_rank": used_sub["global_rank"].mean(),
            "used_global_norm": used_sub["global_norm_score"].mean(),
            "fixed_best_recipe": fixed_best_recipe,
            "fixed_best_within_rank": fixed_sub["within_rank"].mean(),
            "fixed_best_within_norm": fixed_sub["within_norm_score"].mean(),
            "fixed_best_global_rank": fixed_sub["global_rank"].mean(),
            "fixed_best_global_norm": fixed_sub["global_norm_score"].mean(),
            # No oracle_within_* column: oracle is DEFINED as the best value in the
            # same within-model pool it would be compared against, so a within-model
            # rank/norm-score for it is trivially 1 / best every time -- exactly the
            # self-referential trap this module's docstring warns about. Only oracle's
            # standing against the full grid (global) is a non-trivial number.
            "oracle_global_rank": np.mean(oracle_global_rank) if oracle_global_rank else np.nan,
            "oracle_global_norm": np.mean(oracle_global_norm) if oracle_global_rank else np.nan,
            "n_targets": wide.shape[0],
        })
    tiers = pd.DataFrame(rows)
    if not tiers.empty:
        # Gain of the fixed-best recipe over the used one (positive = fixed-best ranks better).
        # Computed per draw in _tiers_ci, so its CI is paired and re-selects fixed-best.
        tiers["gain_within_rank"] = tiers["used_within_rank"] - tiers["fixed_best_within_rank"]
        tiers["gain_global_rank"] = tiers["used_global_rank"] - tiers["fixed_best_global_rank"]
        tiers["gain_within_norm"] = tiers["fixed_best_within_norm"] - tiers["used_within_norm"]
        tiers["gain_global_norm"] = tiers["fixed_best_global_norm"] - tiers["used_global_norm"]
    return tiers


_TIER_METRIC_COLS = [
    "used_within_rank", "used_within_norm", "used_global_rank", "used_global_norm",
    "fixed_best_within_rank", "fixed_best_within_norm", "fixed_best_global_rank",
    "fixed_best_global_norm", "oracle_global_rank", "oracle_global_norm",
    "gain_within_rank", "gain_global_rank", "gain_within_norm", "gain_global_norm",
]


def _tiers_ci(long: pd.DataFrame, higher_better: bool, n_bootstrap: int,
              seed: int) -> pd.DataFrame:
    """``_tiers`` plus dataset-clustered 95% percentile CIs on every tier metric."""
    point = _tiers(long, higher_better).set_index("model")
    for col in _TIER_METRIC_COLS:
        point[f"{col}_ci_low"] = np.nan
        point[f"{col}_ci_high"] = np.nan
    if n_bootstrap <= 0:
        return point.reset_index()
    rng = np.random.default_rng(seed)
    draws = {col: [] for col in _TIER_METRIC_COLS}
    for _ in range(n_bootstrap):
        boot = _tiers(_dataset_cluster_resample(long, rng), higher_better)
        boot = boot.set_index("model").reindex(point.index)
        for col in _TIER_METRIC_COLS:
            draws[col].append(boot[col].to_numpy() if col in boot
                              else np.full(len(point), np.nan))
    for col in _TIER_METRIC_COLS:
        with np.errstate(all="ignore"):
            stacked = np.vstack(draws[col])
            point[f"{col}_ci_low"] = np.nanpercentile(stacked, 2.5, axis=0)
            point[f"{col}_ci_high"] = np.nanpercentile(stacked, 97.5, axis=0)
    return point.reset_index()


def _nemenyi_cd(k: int, n: int, alpha: float = 0.05) -> float:
    """Nemenyi critical difference for k treatments over n blocks (Demsar 2006, eq. 5).

    Shared by ``plot_prep_effects.py``'s CD diagram and ``analyze_prep_effects_kfold.py``'s
    Friedman/Nemenyi tables, so the plotted and tabulated CD can never disagree."""
    from scipy.stats import studentized_range
    q = studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2.0)
    return float(q * np.sqrt(k * (k + 1) / (6.0 * n)))


def _cd_cliques(avg_ranks: pd.Series, cd: float) -> list[tuple[int, int]]:
    """Maximal groups of consecutive (rank-ordered) recipes spanning <= CD; drop any
    clique fully contained in another. avg_ranks must be sorted ascending."""
    names = list(avg_ranks.index)
    vals = avg_ranks.to_numpy()
    bars = []
    for i in range(len(names)):
        j = i
        while j + 1 < len(names) and vals[j + 1] - vals[i] <= cd:
            j += 1
        if j > i:
            bars.append((i, j))
    return [b for b in bars if not any(o[0] <= b[0] and b[1] <= o[1] and o != b for o in bars)]


def _coverage_warnings(long: pd.DataFrame, task_name: str) -> None:
    counts = long.groupby(["model", "recipe"])["key"].nunique().reset_index(name="n_keys")
    max_by_model = counts.groupby("model")["n_keys"].transform("max")
    partial = counts[counts["n_keys"] < max_by_model]
    if partial.empty:
        return
    print(f"  [{task_name}] coverage gaps (recipe has fewer targets than that model's max):")
    for _, row in partial.iterrows():
        print(f"    {row['model']:16s} {row['recipe']:24s} {row['n_keys']} targets")


def _quality_slope(frame: pd.DataFrame) -> float:
    """Within-domain OLS slope in normalized-score benefit per 10 proxy dB.

    Demeaning both variables within domain is equivalent to including domain fixed effects,
    but remains identified in bootstrap samples that omit an entire domain.
    """
    quality = frame["spectral_quality_proxy_db"] / 10.0
    outcome = frame["benefit_vs_none"]
    quality_centered = quality - quality.groupby(frame["domain"]).transform("mean")
    outcome_centered = outcome - outcome.groupby(frame["domain"]).transform("mean")
    denominator = float(np.square(quality_centered).sum())
    if len(frame) < 3 or denominator < 1e-10:
        return np.nan
    return float((quality_centered * outcome_centered).sum() / denominator)


def _bootstrap_quality_slope(frame: pd.DataFrame, n_bootstrap: int, seed: int) -> tuple[float, float]:
    """Dataset-clustered percentile interval; all model rows for a dataset move together."""
    datasets = frame["dataset"].unique()
    if len(datasets) < MIN_QUALITY_BOOTSTRAP_DATASETS:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    slopes = []
    groups = {dataset: frame[frame["dataset"] == dataset] for dataset in datasets}
    for _ in range(n_bootstrap):
        sampled = rng.choice(datasets, size=len(datasets), replace=True)
        bootstrap = pd.concat([groups[dataset] for dataset in sampled], ignore_index=True)
        slope = _quality_slope(bootstrap)
        if np.isfinite(slope):
            slopes.append(slope)
    if not slopes:
        return np.nan, np.nan
    return tuple(np.percentile(slopes, [2.5, 97.5]))


def _conditional_quality_effects(
    long: pd.DataFrame,
    task_name: str,
    model_families: dict[str, str],
    n_bootstrap: int,
    higher_better: bool | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estimate how recipe benefit changes with continuous spectral quality.

    Benefit is the native gain over the same model/target's `none` when ``higher_better`` is
    given (the paper's primary measure: minus the log RMSE ratio, or the
    balanced-accuracy difference), else the within-model normalized score minus that of `none`. Targets are averaged within dataset before fitting, preventing
    multi-target datasets from receiving extra weight. Domain indicators control the main
    corpus-composition confounder; intervals resample whole datasets.
    """
    recipe_counts = long.groupby(["model", "key"])["recipe"].transform("nunique")
    total_model_targets = long[["model", "key"]].drop_duplicates().shape[0]
    long = long[recipe_counts == len(RECIPE_NAMES)].copy()
    complete_model_targets = long[["model", "key"]].drop_duplicates().shape[0]

    if higher_better is None:
        none = (long[long["recipe"] == USED_RECIPE]
                [["model", "key", "within_norm_score"]]
                .rename(columns={"within_norm_score": "none_within_norm_score"}))
        benefits = long.merge(none, on=["model", "key"], how="inner")
        benefits["benefit_vs_none"] = (
            benefits["within_norm_score"] - benefits["none_within_norm_score"]
        )
    else:
        none = long[long["recipe"] == USED_RECIPE][["model", "key", "score"]].rename(columns={"score": "none_score"})
        benefits = long.merge(none, on=["model", "key"], how="inner")
        benefits["benefit_vs_none"] = (benefits["score"] - benefits["none_score"] if higher_better
                                       else -np.log(benefits["score"] / benefits["none_score"]))
    benefits["model_family"] = benefits["model"].map(model_families)
    per_model_dataset = (benefits[benefits["recipe"] != USED_RECIPE]
                   .groupby(["model", "model_family", "recipe", "dataset", "domain"], as_index=False)
                   .agg(benefit_vs_none=("benefit_vs_none", "mean"),
                        spectral_quality_proxy_db=("spectral_quality_proxy_db", "first"),
                        n_targets=("key", "nunique")))
    per_dataset = (per_model_dataset
                   .groupby(["model_family", "recipe", "dataset", "domain"], as_index=False)
                   .agg(benefit_vs_none=("benefit_vs_none", "mean"),
                        spectral_quality_proxy_db=("spectral_quality_proxy_db", "first"),
                        n_models=("model", "nunique"),
                        n_targets=("n_targets", "sum")))
    per_dataset["task_type"] = task_name
    quality_by_dataset = (per_dataset[["dataset", "spectral_quality_proxy_db"]]
                          .drop_duplicates("dataset").set_index("dataset")
                          ["spectral_quality_proxy_db"])
    domain_by_dataset = per_dataset.drop_duplicates("dataset").set_index("dataset")["domain"]
    percentile = quality_by_dataset.groupby(domain_by_dataset).rank(method="average", pct=True)
    tertile = pd.cut(percentile, bins=[0, 1 / 3, 2 / 3, 1],
                     labels=["low", "middle", "high"], include_lowest=True)
    per_dataset["spectral_quality_tertile"] = per_dataset["dataset"].map(tertile)

    rows = []
    for (family, recipe), frame in per_dataset.groupby(["model_family", "recipe"]):
        seed_text = f"{task_name}|{family}|{recipe}".encode()
        seed = binascii.crc32(seed_text)
        low, high = _bootstrap_quality_slope(frame, n_bootstrap, seed)
        rows.append({
            "task_type": task_name,
            "model_family": family,
            "recipe": recipe,
            "quality_beta_per_10db": _quality_slope(frame),
            "quality_beta_ci_low": low,
            "quality_beta_ci_high": high,
            "mean_benefit_vs_none": frame["benefit_vs_none"].mean(),
            "n_datasets": frame["dataset"].nunique(),
            "min_models_per_dataset": frame["n_models"].min(),
            "max_models_per_dataset": frame["n_models"].max(),
            "complete_model_targets": complete_model_targets,
            "excluded_incomplete_model_targets": total_model_targets - complete_model_targets,
            "complete_coverage_fraction": (complete_model_targets / total_model_targets
                                           if total_model_targets else np.nan),
        })
    return pd.DataFrame(rows), per_dataset


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", default=str(REPO_ROOT / "results"))
    ap.add_argument("--run-prefix", default="pilot_prep_",
                     help="Prefix before the recipe name in each results subdir "
                          "(default: pilot_prep_; use prep_ for the full grid)")
    ap.add_argument("--models", default=str(REPO_ROOT / "configs" / "models" / "curated_all.json"))
    ap.add_argument("--dataset-metadata", default=str(REPO_ROOT / "configs" / "dataset_metadata.json"))
    ap.add_argument("--model-metadata", default=str(REPO_ROOT / "configs" / "models" / "model_metadata.json"))
    ap.add_argument("--quality-bootstrap", type=int, default=1000,
                    help="Dataset-clustered bootstrap repetitions for spectral-quality slopes.")
    ap.add_argument("--bootstrap", type=int, default=1000,
                    help="Dataset-clustered bootstrap repetitions for the 95%% CIs attached "
                         "to every aggregated metric (within/global rank, norm score, win "
                         "rate, and the used/fixed-best/oracle tiers). 0 disables (fast).")
    ap.add_argument("--out-dir", default=None, help="Default: <results-root>/analysis")
    ap.add_argument("--include-sanet-collapse", action="store_true",
                     help="Skip the SANET mcc==0 exclusion (_flag_sanet_collapse) instead of "
                          "removing those rows. Off by default -- this is a sensitivity-ablation "
                          "flag for scripts/analyze_recipe_significance.py's Delta-vs-exclusion "
                          "report, not a change to the default analysis. Run once without this "
                          "flag (default out-dir) and once with it (a separate --out-dir), then "
                          "diff the two within_cell_ranks.csv/recipe_summary.csv outputs.")
    args = ap.parse_args()

    results_root = Path(args.results_root)
    out_dir = Path(args.out_dir) if args.out_dir else results_root / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    output_names = [
        "within_model_summary.csv",
        "recipe_summary.csv",
        "global_summary.csv",
        "oracle_vs_used.csv",
        "within_cell_ranks.csv",
        "sanet_collapse_flags.csv",
        "spectral_quality_effects.csv",
        "spectral_quality_dataset_benefits.csv",
        "spectral_quality_tertiles.csv",
    ]
    for name in output_names:
        (out_dir / name).unlink(missing_ok=True)

    models = _load_models(Path(args.models))
    dataset_meta = _load_dataset_meta(Path(args.dataset_metadata))
    model_families = _load_model_families(Path(args.model_metadata), models)

    within_frames, global_frames, tier_frames, flagged_frames = [], [], [], []
    quality_frames, quality_dataset_frames, cell_rank_frames = [], [], []
    recipe_frames = []
    for task_idx, (task_name, metric_file, metric, higher_better) in enumerate(TASKS):
        long = _collect_long(results_root, args.run_prefix, metric_file, metric, models)
        if long.empty:
            print(f"[{task_name}] no data found under {results_root}/{args.run_prefix}*/metrics/")
            continue

        long, flagged = _flag_sanet_collapse(long)
        if not flagged.empty:
            flagged_frames.append(flagged.assign(task_type=task_name))
            if args.include_sanet_collapse:
                print(f"[{task_name}] SANET collapse (mcc==0): {len(flagged)} (recipe, key) "
                      "rows flagged but KEPT (--include-sanet-collapse)")
                long = pd.concat([long, flagged], ignore_index=True)
            else:
                print(f"[{task_name}] SANET collapse (mcc==0): flagged and excluded "
                      f"{len(flagged)} (recipe, key) rows")

        long = long.merge(dataset_meta, on="dataset", how="left")
        long = _add_within_model_stats(long, higher_better)
        long = _add_global_stats(long, higher_better)
        long = _add_beats_used(long, higher_better)

        quality, quality_datasets = _conditional_quality_effects(
            long, task_name, model_families, args.quality_bootstrap
        )
        scope = "pilot_diagnostic" if args.run_prefix.startswith("pilot_") else "full_grid"
        quality["analysis_scope"] = scope
        quality_datasets["analysis_scope"] = scope
        quality_frames.append(quality)
        quality_dataset_frames.append(quality_datasets)

        _coverage_warnings(long, task_name)

        cell_rank_frames.append(
            long[["model", "recipe", "key", "dataset", "domain",
                  "score", "within_rank", "within_norm_score",
                  "global_rank", "global_norm_score", "beats_used"]]
            .assign(task_type=task_name,
                    higher_better=higher_better,
                    model_family=long["model"].map(model_families))
        )

        boot_base = 20260828 + 1000 * task_idx
        for i, level in enumerate(AGG_LEVELS):
            agg = _aggregate_level_ci(long, level, args.bootstrap, seed=boot_base + i)
            agg["task_type"] = task_name
            within_frames.append(agg)
            rec = _recipe_level_ci(long, level, args.bootstrap, seed=boot_base + 500 + i)
            rec["task_type"] = task_name
            recipe_frames.append(rec)

        tiers = _tiers_ci(long, higher_better, args.bootstrap, seed=boot_base + 900)
        tiers["task_type"] = task_name
        tier_frames.append(tiers)

        print(f"\n[{task_name}] mean win-rate vs '{USED_RECIPE}' by recipe (target-level, all models):")
        target_level = [f for f in within_frames if (f["task_type"] == task_name).all()
                         and (f["agg_level"] == "target").all()]
        if target_level:
            wr = (target_level[-1].groupby("recipe")["win_rate"].mean()
                  .sort_values(ascending=False))
            for recipe, rate in wr.items():
                print(f"    {recipe:24s} {rate:.2%}")

    if flagged_frames:
        flags_all = pd.concat(flagged_frames, ignore_index=True)
        flags_all.to_csv(out_dir / "sanet_collapse_flags.csv", index=False)
        print(f"\nWritten: {out_dir / 'sanet_collapse_flags.csv'}")

    if cell_rank_frames:
        cells_all = pd.concat(cell_rank_frames, ignore_index=True)
        cells_all.to_csv(out_dir / "within_cell_ranks.csv", index=False)
        print(f"Written: {out_dir / 'within_cell_ranks.csv'} "
              f"({len(cells_all)} (model, recipe, target) rows -- feeds the CD diagram)")

    if quality_frames:
        quality_all = pd.concat(quality_frames, ignore_index=True)
        quality_all.to_csv(out_dir / "spectral_quality_effects.csv", index=False)
        quality_datasets_all = pd.concat(quality_dataset_frames, ignore_index=True)
        quality_datasets_all.to_csv(out_dir / "spectral_quality_dataset_benefits.csv", index=False)
        tertiles = (quality_datasets_all
                    .groupby(["task_type", "domain", "model_family", "recipe",
                              "spectral_quality_tertile"],
                             observed=True)
                    .agg(mean_benefit_vs_none=("benefit_vs_none", "mean"),
                         median_benefit_vs_none=("benefit_vs_none", "median"),
                         n_datasets=("dataset", "nunique"),
                         mean_models_per_dataset=("n_models", "mean"))
                    .reset_index())
        tertiles.to_csv(out_dir / "spectral_quality_tertiles.csv", index=False)
        print(f"\nWritten: {out_dir / 'spectral_quality_effects.csv'}")
        print(f"Written: {out_dir / 'spectral_quality_dataset_benefits.csv'}")
        print(f"Written: {out_dir / 'spectral_quality_tertiles.csv'}")

    if recipe_frames:
        pd.concat(recipe_frames, ignore_index=True).to_csv(
            out_dir / "recipe_summary.csv", index=False)
        print(f"Written: {out_dir / 'recipe_summary.csv'} "
              "(per recipe, model-averaged, with bootstrap CIs)")

    if within_frames:
        within_all = pd.concat(within_frames, ignore_index=True)
        within_all.to_csv(out_dir / "within_model_summary.csv", index=False)
        within_all[["model", "recipe", "task_type", "agg_level",
                    "global_rank", "global_norm_score", "n_units"]].to_csv(
            out_dir / "global_summary.csv", index=False)
        print(f"\nWritten: {out_dir / 'within_model_summary.csv'}")
        print(f"Written: {out_dir / 'global_summary.csv'}")

    if tier_frames:
        tiers_all = pd.concat(tier_frames, ignore_index=True)
        tiers_all.to_csv(out_dir / "oracle_vs_used.csv", index=False)
        print(f"Written: {out_dir / 'oracle_vs_used.csv'}")
        print("\nOracle vs used (target-level within-model rank, lower=better):")
        for _, row in tiers_all.iterrows():
            print(f"  {row['model']:16s} [{row['task_type']:14s}] "
                  f"used={row['used_within_rank']:.1f}  "
                  f"fixed_best({row['fixed_best_recipe']})={row['fixed_best_within_rank']:.1f}  "
                  f"oracle={_oracle_rank_display(row)}")


def _oracle_rank_display(row: pd.Series) -> str:
    v = row.get("oracle_global_rank")
    return f"{v:.1f} (global)" if pd.notna(v) else "n/a"


if __name__ == "__main__":
    main()
