#!/usr/bin/env python
r"""Study 1 (Pipeline B, repeated k-fold): aggregate preprocessing-recipe effects across models.

k-fold port of ``scripts/analyze_prep_effects.py``. That script's ranking, normalization,
recipe-selection tiers, dataset-clustered bootstrap CIs, and spectral-quality analysis are
imported and reused unchanged; only score *loading* is new, because Pipeline B writes one
gzip-pickled result per (model, recipe, dataset, target, repeat, fold) under
``results/kfold/v1/data/<framework>_c1_BAG_L1__recipe_<recipe>/<dataset>__<target>/<repeat>_<fold>/
results.pkl`` instead of one metrics CSV per recipe run.

Scope is exactly Study 1's jobspec (``scripts/build_kfold_jobspecs_study1.py``): the 15 models in
``configs/models/study1_active.json``, the 23 ``PRIMARY_ANALYSIS_RECIPES``, the 100-target subset,
repeat 0, folds 0-2. The same result tree also holds other studies' cells (Study 2 parameter
variants, extra repeats of ``none``, out-of-scope datasets), so cells are selected from the
expected list, never by globbing.

Metric policy: balanced accuracy for all classification targets,
binary and multiclass alike (higher is better), RMSE for regression (lower). The two are analysed
as separate strata (``task_type`` = classification / regression) and never pooled. The fits were
run with ROC AUC / log loss; classification cells are re-scored by balanced accuracy from the
stored predictions (on loading, or in --extra-cell-scores files by swap_classification_metric.py). Fold scores are averaged into one (model, recipe, target) score first.

Constant-prediction flag: generalizes the old SANet-only ``mcc == 0`` check to every model. A
fold is flagged when its test predictions are constant (one predicted class, or zero spread for
regression); a (model, recipe, target) cell is flagged when any fold is. Flagged cells are written
to ``collapse_flags.csv`` and kept by default (``--exclude-collapsed`` drops them).

All-tied pools: a (model, target) whose recipe scores are all identical after tie snapping (LightGBM
predicting the training mean under every recipe when its minimum leaf size exceeds the bagged
training splits) carries no information about recipes. Such pools are listed in
``degenerate_pools.csv`` and dropped from every analysis, the same rule as the tiny-dataset study
(``--keep-degenerate-pools`` keeps them).

Bag folds: the per-cell number of fitted bag folds (``n_bag_folds``; 3 for every model, 1 for
kNN) is recorded in ``cell_scores.csv`` and summarized in ``protocol_summary.csv``.

Outputs (``--out-dir``, default ``results/main_grid/analysis``): the same files as
``analyze_prep_effects.py`` (within_model_summary, recipe_summary, global_summary, oracle_vs_used,
within_cell_ranks, spectral_quality_*), plus cell_scores.csv (one row per fold), coverage.csv,
collapse_flags.csv, and protocol_summary.csv.

Significance layer, per stratum, figures via ``plot_prep_effects_kfold.py``:
  cd_friedman_nemenyi.csv  Friedman (tie-corrected chi2 + Iman-Davenport F) and Nemenyi CD for
                           four blockings (see ``CD_BLOCKINGS``: (model, target) primary;
                           (model, dataset), dataset-only and dataset-family as
                           non-independence robustness checks), the recipes the CD separates from ``none`` and the top group.
  cd_average_ranks.csv     mean rank per recipe and blocking, separation from ``none``.
  cd_recipe_pairs.csv      every recipe pair, rank difference, separated or not.
  recipe_elo.csv           Bradley-Terry Elo (``none`` = 1000, 400/ln10 scale) from pairwise recipe
                           matches within each (model, target), ties = half wins, dataset-
                           clustered bootstrap CIs; blockings model_target and model_dataset
                           (each (model, dataset) weighted once).
  heldout_fixed_best.csv   per (stratum, model): fixed-best chosen on a random half of the
                           datasets, scored on the other half (``--heldout-splits`` seeded
                           splits); held-out vs in-sample gain over ``none`` in within-model and
                           global normalised score; plus heldout_fixed_best_splits.csv per split.
                           ``n_splits_used*`` count the splits a gain is defined on (fewer than
                           ``n_splits`` only when --exclude-collapsed leaves a half without a
                           ``none`` cell for a model; those splits are skipped, not zeroed).
  heldout_fixed_best_family.csv  the same with whole dataset families split (``_family``), so
                           no family sits on both sides; plus ..._family_splits.csv.

Usage
-----
    python scripts/analyze_prep_effects_kfold.py
    python scripts/analyze_prep_effects_kfold.py --bootstrap 0 --quality-bootstrap 0   # fast pass
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import analyze_prep_effects as ape  # noqa: E402
import analyze_recipe_significance as ars  # noqa: E402  -- Elo scale/anchor/L2 conventions
from build_kfold_jobspecs_study1 import (  # noqa: E402
    CLASSIFICATION_ONLY_MODELS, DEFAULT_DATASET_LISTS, dataset_targets,
)
from generate_prep_configs import PRIMARY_ANALYSIS_RECIPES  # noqa: E402
from select_recipe_from_descriptors import _family  # noqa: E402

# Framework directory prefix -> RamanBench model key. CPU prefixes confirmed
# (analyze_kfold_param_ablation.py); GPU prefixes confirmed against the real result tree.
FRAMEWORK_BY_MODEL = {
    "PLS": "PLS", "PCR": "PCR", "RIDGE": "Ridge", "KNN": "KNeighbors", "SVM": "SVM",
    "PCALDA": "PCA-LDA", "RF": "RandomForest", "XGB": "XGBoost", "GBM": "LightGBM",
    "DEEPCNN": "DeepCNN", "REZERONET": "ReZeroNet", "RAMANPFN": "RamanPFN",
    "TABPFN-V3.5": "TA-TabPFN-3.5", "KUMO-TABULAR": "TA-Kumo-Tabular", "TABICLV2": "TA-TabICLv2",
}

# configs/models/model_metadata.json is keyed to the 21-model curated_all.json universe and must
# not gain extra keys (analyze_prep_effects.py's default run checks an exact match), so Study 1's
# swapped-in models get their family here instead.
EXTRA_MODEL_FAMILIES = {
    "TABPFN-V3.5": "Tabular foundation",
    "KUMO-TABULAR": "Tabular foundation",
    "TABICLV2": "Tabular foundation",
}

STRATA = [  # (task_type, metric, higher_better)
    ("classification", "balanced_accuracy", True),
    ("regression", "rmse", False),
]
# Metric the fits were run with; classification is re-scored by balanced accuracy on loading.
_METRIC_BY_PROBLEM = {"binary": "roc_auc", "multiclass": "log_loss", "regression": "rmse",
                      "classification": "balanced_accuracy"}

N_REPEATS, N_SPLITS = 1, 3
# Outer CV repeats analysed (--repeats). Repeat 0 only -- one 3-fold CV run -- is the project-wide
# setup. Study 1 was fitted with n_repeats=1, so this only
# makes the existing restriction explicit; it does not change Study 1's input.
DEFAULT_REPEATS = tuple(range(N_REPEATS))


def _expected_cells(models: list[str], dataset_metadata: dict, dataset_lists: list[str],
                    repeats=DEFAULT_REPEATS) -> pd.DataFrame:
    targets = dataset_targets(dataset_lists, dataset_metadata, None)
    rows = []
    for model in models:
        framework = FRAMEWORK_BY_MODEL[model]
        for recipe in PRIMARY_ANALYSIS_RECIPES:
            for dataset, target_idx, task_type in targets:
                if model in CLASSIFICATION_ONLY_MODELS and task_type != "Classification":
                    continue
                for repeat in sorted(set(repeats)):
                    for fold in range(N_SPLITS):
                        rows.append({
                            "model": model, "recipe": recipe, "dataset": dataset,
                            "target_idx": target_idx, "key": f"{dataset}__{target_idx}",
                            "repeat": repeat, "fold": fold,
                            "rel_path": (f"{framework}_c1_BAG_L1__recipe_{recipe}/"
                                         f"{dataset}__{target_idx}/{repeat}_{fold}/results.pkl"),
                        })
    return pd.DataFrame(rows)


def _constant_prediction(result: dict) -> bool:
    artifacts = result.get("simulation_artifacts") or {}
    preds = artifacts.get("pred_proba_dict_test") or {}
    if not preds:
        return False
    pred = np.asarray(next(iter(preds.values())), dtype=float)
    if pred.size == 0:
        return False
    if result["problem_type"] == "regression":
        scale = max(float(np.abs(pred).max()), 1.0)
        return float(pred.std()) <= 1e-9 * scale
    labels = (pred > 0.5).astype(int) if pred.ndim == 1 else pred.argmax(axis=1)
    return np.unique(labels).size == 1


def _load_cell(path: str) -> dict:
    try:
        with gzip.open(path, "rb") as f:
            result = pickle.load(f)
    except (EOFError, OSError, pickle.UnpicklingError) as exc:
        raise ValueError(f"Unreadable result file {path}: {exc!r}") from exc
    problem_type = result["problem_type"]
    metric = _METRIC_BY_PROBLEM.get(problem_type)
    if metric is None or result["metric"] != metric:
        raise ValueError(f"{path}: problem_type={problem_type!r} metric={result['metric']!r} "
                         "does not match the Study 1 metric policy")
    error = float(result["metric_error"])
    if problem_type != "regression":
        # One classification stratum scored by balanced accuracy, recomputed from
        # the stored test predictions exactly as extract_kfold_fold_scores.py does.
        from extract_kfold_fold_scores import _prediction_metrics
        problem_type, metric = "classification", "balanced_accuracy"
        error = 1.0 - _prediction_metrics(result)["balanced_accuracy"]
    bag_info = (result.get("simulation_artifacts") or {}).get("bag_info") or {}
    return {
        "task_type": problem_type,
        "metric": metric,
        # tabarena reports every metric as an error; ROC AUC is the one flipped relative to
        # its native higher-is-better statistic.
        "score": 1.0 - error if metric in ("roc_auc", "balanced_accuracy") else error,
        # Fitted bag children, not fit_kwargs_extra["num_bag_folds"]: most results do not
        # record the latter.
        "n_bag_folds": len(bag_info.get("val_idx_per_child") or []) or None,
        "time_train_s": result.get("time_train_s"),
        "time_infer_s": result.get("time_infer_s"),
        "constant_prediction": _constant_prediction(result),
        "task_name": result["task_metadata"]["name"],
    }


def _load_cell_scores(expected: pd.DataFrame, data_root: Path, cache_path: Path,
                      workers: int, extra_scores: list[Path]) -> pd.DataFrame:
    """Per-fold scores for every expected cell present on disk, reusing a cache keyed by
    (rel_path, mtime) so reruns only parse new or changed files. Cells not on disk are taken
    from ``extra_scores`` CSVs (same columns, extracted where the results live) if listed."""
    expected = expected.copy()
    expected["abs_path"] = [str(data_root / p) for p in expected["rel_path"]]
    present = expected[[os.path.isfile(p) for p in expected["abs_path"]]].copy()
    present["mtime"] = [os.path.getmtime(p) for p in present["abs_path"]]

    cache = pd.read_csv(cache_path) if cache_path.is_file() else pd.DataFrame()
    loaded_cols = ["task_type", "metric", "score", "n_bag_folds", "time_train_s",
                   "time_infer_s", "constant_prediction", "task_name"]
    if not cache.empty and {"rel_path", "mtime", *loaded_cols} <= set(cache.columns):
        cache = cache[["rel_path", "mtime", *loaded_cols]]
        present = present.merge(cache, on=["rel_path", "mtime"], how="left")
    else:
        for col in loaded_cols:
            present[col] = np.nan
    todo = present["score"].isna()
    print(f"cells: expected={len(expected)} present={len(present)} "
          f"cached={int((~todo).sum())} to_parse={int(todo.sum())}")
    if todo.any():
        paths = present.loc[todo, "abs_path"].tolist()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            parsed = list(pool.map(_load_cell, paths, chunksize=64))
        parsed = pd.DataFrame(parsed, index=present.index[todo])
        for col in loaded_cols:
            present[col] = present[col].astype(object)
            present.loc[todo, col] = parsed[col]
    present["constant_prediction"] = present["constant_prediction"].astype(bool)
    present["score"] = present["score"].astype(float)
    bad = present[present["task_name"] != present["key"]]
    if not bad.empty:
        raise ValueError(f"{len(bad)} result(s) whose task name does not match their path, "
                         f"e.g. {bad.iloc[0]['rel_path']}")
    present = present.drop(columns=["abs_path"])
    present.to_csv(cache_path, index=False)
    if extra_scores:
        extra = pd.concat([pd.read_csv(p) for p in extra_scores], ignore_index=True)
        extra = extra.drop_duplicates("rel_path")
        remote = expected[~expected["rel_path"].isin(present["rel_path"])].drop(columns=["abs_path"])
        remote = remote.merge(extra[["rel_path", *loaded_cols]], on="rel_path", how="inner")
        remote["constant_prediction"] = remote["constant_prediction"].astype(bool)
        bad = remote[remote["task_name"] != remote["key"]]
        if not bad.empty:
            raise ValueError(f"{len(bad)} extra score row(s) whose task name does not match "
                             f"their path, e.g. {bad.iloc[0]['rel_path']}")
        print(f"cells from --extra-cell-scores: {len(remote)}")
        present = pd.concat([present, remote], ignore_index=True)
    return present


def _coverage(expected: pd.DataFrame, cells: pd.DataFrame) -> pd.DataFrame:
    have = cells.groupby(["model", "recipe"]).size().rename("n_folds_present")
    want = expected.groupby(["model", "recipe"]).size().rename("n_folds_expected")
    cov = pd.concat([want, have], axis=1).fillna(0).astype(int).reset_index()
    cov["n_missing"] = cov["n_folds_expected"] - cov["n_folds_present"]
    return cov


def degenerate_pools(per_cell: pd.DataFrame) -> pd.DataFrame:
    """(model, key) pools whose recipe scores are all identical (after tie snapping)."""
    g = per_cell.groupby(["model", "key", "dataset", "task_type"])
    out = g.agg(n_recipes=("recipe", "size"), n_distinct_scores=("score", "nunique"),
                score=("score", "first")).reset_index()
    return out[out["n_distinct_scores"] == 1].drop(columns="n_distinct_scores")


def drop_degenerate(cells: pd.DataFrame, pools: Path) -> pd.DataFrame:
    """Rows of ``cells`` outside the all-tied (model, key) pools listed in ``pools``."""
    deg = pd.read_csv(pools, usecols=["model", "key"])
    return cells[~cells.set_index(["model", "key"]).index.isin(deg.set_index(["model", "key"]).index)]


def _snap_near_ties(per_cell: pd.DataFrame, rtol: float) -> pd.DataFrame:
    """Within each target, give scores that differ by at most ``rtol`` (relative) one shared value.

    PLS autoscales internally, so its ``none`` and ``stdscale`` scores differ only at ~1e-9 and
    would otherwise be ranked as a win or loss. Consecutive sorted scores are chained into one
    group when each gap is within tolerance; every member takes the group's first value.
    """
    if rtol <= 0:
        return per_cell
    per_cell = per_cell.copy()
    for _, idx in per_cell.groupby("key").groups.items():
        scores = per_cell.loc[idx, "score"].sort_values(kind="stable")
        values = scores.to_numpy(dtype=float).copy()
        for i in range(1, len(values)):
            if abs(values[i] - values[i - 1]) <= rtol * max(abs(values[i]), abs(values[i - 1]), 1e-12):
                values[i] = values[i - 1]
        per_cell.loc[scores.index, "score"] = values
    return per_cell


def _model_families(path: Path, models: list[str]) -> dict[str, str]:
    metadata = json.loads(path.read_text())
    families = {m: metadata[m]["family"] for m in models if m in metadata}
    families.update({m: f for m, f in EXTRA_MODEL_FAMILIES.items() if m in models})
    missing = sorted(set(models) - set(families))
    if missing:
        raise ValueError(f"No model family for {missing}; add to EXTRA_MODEL_FAMILIES")
    return families


# ---------------------------------------------------------------------------------------------
# Critical-difference analysis (Friedman + Nemenyi)
# ---------------------------------------------------------------------------------------------

# Block definitions for the Friedman test; recipes are the treatments throughout.
#   model_target   primary: one block per (model, target), values = within-model ranks.
#   model_dataset  robustness: within-model ranks averaged over a dataset's targets, re-ranked, so
#                  a dataset with 12 targets is one block per model rather than 12.
#   dataset        most conservative: ranks averaged over every model and target of a dataset,
#                  re-ranked. Blocks are then the only (approximately) independent units; the
#                  first two blockings still share targets across models and targets within a
#                  dataset, so their n overstates the number of independent observations.
# "family": datasets sharing a FAMILY_PREFIXES prefix (same lab/sample source, e.g. the seven
# bioprocess instruments) form one block.
# model_family: ranks averaged within (model, dataset family) blocks, so related datasets count once
CD_BLOCKINGS = ("model_target", "model_dataset", "model_family", "dataset", "family")
PRIMARY_BLOCKING = "model_target"


def _block_ranks(long: pd.DataFrame, blocking: str) -> pd.DataFrame:
    """Blocks x recipes matrix of average ranks (1 = best, ties averaged), complete blocks only."""
    if blocking == "model_target":
        vals = long.pivot_table(index=["model", "key"], columns="recipe", values="within_rank")
    elif blocking == "model_dataset":
        vals = (long.groupby(["model", "dataset", "recipe"])["within_rank"].mean()
                .unstack("recipe"))
    elif blocking == "model_family":
        vals = (long.assign(family=long["dataset"].map(_family))
                .groupby(["model", "family", "recipe"])["within_rank"].mean().unstack("recipe"))
    elif blocking == "dataset":
        vals = long.groupby(["dataset", "recipe"])["within_rank"].mean().unstack("recipe")
    elif blocking == "family":
        vals = (long.assign(family=long["dataset"].map(_family))
                .groupby(["family", "recipe"])["within_rank"].mean().unstack("recipe"))
    else:
        raise ValueError(blocking)
    return vals.dropna(axis=0, how="any").rank(axis=1, method="average")


def _friedman_nemenyi(ranks: pd.DataFrame, alpha: float) -> tuple[dict, pd.Series, pd.DataFrame]:
    """Friedman (tie-corrected chi2 and Iman-Davenport F) + Nemenyi CD on a block-rank matrix.

    Returns the summary dict, the ascending mean ranks, and every recipe pair with its rank
    difference and whether the Nemenyi test separates it (|difference| > CD)."""
    from scipy.stats import f as f_dist, friedmanchisquare

    n, k = ranks.shape
    # Stable sort after sorting by name, so recipes with equal mean rank keep a fixed order.
    avg = ranks.mean(axis=0).sort_index().sort_values(kind="stable")
    if n >= 2:
        chi2, p = friedmanchisquare(*[ranks[c].to_numpy() for c in ranks.columns])
        denom = n * (k - 1) - chi2
        ff = (n - 1) * chi2 / denom if denom > 0 else np.inf
        p_id = float(f_dist.sf(ff, k - 1, (k - 1) * (n - 1))) if np.isfinite(ff) else 0.0
    else:
        chi2 = p = ff = p_id = np.nan
    cd = ape._nemenyi_cd(k, n, alpha)
    names = list(avg.index)
    pairs = []
    for i in range(k):
        for j in range(i + 1, k):
            diff = avg.iloc[j] - avg.iloc[i]
            pairs.append({"recipe_better": names[i], "recipe_worse": names[j],
                          "avg_rank_better": avg.iloc[i], "avg_rank_worse": avg.iloc[j],
                          "rank_diff": diff, "separated": bool(diff > cd)})
    pairs = pd.DataFrame(pairs)
    summary = {"n_blocks": n, "k_recipes": k, "friedman_chi2": chi2, "friedman_p": p,
               "iman_davenport_f": ff, "iman_davenport_p": p_id, "alpha": alpha, "cd": cd}
    return summary, avg, pairs


def _cd_analysis(long: pd.DataFrame, alpha: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Friedman/Nemenyi per blocking for one stratum: (summary, average ranks, recipe pairs)."""
    used = ape.USED_RECIPE
    summaries, rank_rows, pair_frames = [], [], []
    for blocking in CD_BLOCKINGS:
        ranks = _block_ranks(long, blocking)
        if ranks.shape[0] < 2:
            continue
        summary, avg, pairs = _friedman_nemenyi(ranks, alpha)
        cd = summary["cd"]
        best = avg.index[0]
        none_rank = avg[used]
        top_group = [r for r in avg.index if avg[r] - avg[best] <= cd]
        better_than_none = [r for r in avg.index if none_rank - avg[r] > cd]
        worse_than_none = [r for r in avg.index if avg[r] - none_rank > cd]
        summaries.append({
            "blocking": blocking, **summary,
            "n_datasets": long["dataset"].nunique(), "n_targets": long["key"].nunique(),
            "n_models": long["model"].nunique(),
            "best_recipe": best, "best_avg_rank": avg[best], "none_avg_rank": none_rank,
            "none_position": int(list(avg.index).index(used)) + 1,
            "n_separated_pairs": int(pairs["separated"].sum()), "n_pairs": len(pairs),
            "top_group": ";".join(top_group),
            "separated_better_than_none": ";".join(better_than_none),
            "separated_worse_than_none": ";".join(worse_than_none),
        })
        for pos, (recipe, r) in enumerate(avg.items(), start=1):
            rank_rows.append({
                "blocking": blocking, "recipe": recipe, "avg_rank": r, "position": pos,
                "rank_diff_vs_none": r - none_rank,
                "vs_none": ("better" if none_rank - r > cd else
                            "worse" if r - none_rank > cd else "not_separated"),
                "in_top_group": recipe in top_group, "cd": cd, "n_blocks": summary["n_blocks"],
            })
        pair_frames.append(pairs.assign(blocking=blocking, cd=cd))
    return (pd.DataFrame(summaries), pd.DataFrame(rank_rows),
            pd.concat(pair_frames, ignore_index=True) if pair_frames else pd.DataFrame())


# ---------------------------------------------------------------------------------------------
# Bradley-Terry Elo
# ---------------------------------------------------------------------------------------------

def _dataset_win_matrices(long: pd.DataFrame, recipes: list[str], blocking: str
                          ) -> tuple[list[str], np.ndarray]:
    """Per dataset, the k x k matrix W[i, j] = weighted wins of recipe i over recipe j.

    One match per recipe pair within each (model, target) block, decided by within-model rank
    (equal ranks = the scores are tied after ``--tie-rtol`` snapping = half a win each).
    ``model_target`` weights every block 1 (every block has all recipes, so this equals
    TabArena's equal-weight-per-task battles); ``model_dataset`` weights each block by
    1 / (number of the dataset's targets for that model), so every (model, dataset) counts once.
    The BT likelihood depends on the matches only through W, so bootstrapping datasets reduces
    to reweighting these per-dataset matrices.
    """
    idx = {r: i for i, r in enumerate(recipes)}
    k = len(recipes)
    datasets = sorted(long["dataset"].unique())
    pos = {d: i for i, d in enumerate(datasets)}
    out = np.zeros((len(datasets), k, k))
    n_targets = long.groupby(["model", "dataset"])["key"].nunique()
    for (model, key), sub in long.groupby(["model", "key"], sort=False):
        dataset = sub["dataset"].iloc[0]
        r = np.full(k, np.nan)
        r[sub["recipe"].map(idx).to_numpy()] = sub["within_rank"].to_numpy(dtype=float)
        present = ~np.isnan(r)
        wins = (r[:, None] < r[None, :]).astype(float) + 0.5 * (r[:, None] == r[None, :])
        np.fill_diagonal(wins, 0.0)
        wins[~present, :] = 0.0
        wins[:, ~present] = 0.0
        weight = 1.0 if blocking == "model_target" else 1.0 / n_targets[(model, dataset)]
        out[pos[dataset]] += weight * wins
    return datasets, out


def _bt_fit_counts(wins: np.ndarray) -> np.ndarray:
    """Bradley-Terry log-strengths from a win matrix, same objective and L2 penalty as
    ``analyze_recipe_significance._bt_fit`` (p(i beats j) = sigmoid(b_i - b_j)), but on
    aggregated counts with an analytic gradient so a 1000-draw bootstrap takes seconds."""
    from scipy.optimize import minimize
    from scipy.special import expit, log_expit

    k = wins.shape[0]
    lam = ars.BT_L2_REG

    def fun(beta):
        d = beta[:, None] - beta[None, :]
        loss = -(wins * log_expit(d)).sum() + lam * np.sum(beta ** 2)
        g = wins * expit(-d)  # d/d(d_ij) of -W_ij log sigmoid(d_ij) is -W_ij sigmoid(-d_ij)
        grad = -g.sum(axis=1) + g.sum(axis=0) + 2 * lam * beta
        return loss, grad

    return minimize(fun, np.zeros(k), jac=True, method="L-BFGS-B").x


def _elo_analysis(long: pd.DataFrame, n_bootstrap: int, seed: int) -> pd.DataFrame:
    """BT Elo per recipe for each Elo blocking, `none` = 1000, dataset-clustered bootstrap CIs.

    Point estimate = full-data MLE (this repo's ``analyze_recipe_significance.py`` convention).
    RamanBench/TabArena's ``compute_elo`` reports the bootstrap median instead and anchors a
    model (RF) rather than a recipe; ``elo_boot_median`` is written alongside for comparison."""
    recipes = sorted(long["recipe"].unique())
    anchor = recipes.index(ape.USED_RECIPE)
    frames = []
    for b_idx, blocking in enumerate(("model_target", "model_dataset")):
        datasets, per_dataset = _dataset_win_matrices(long, recipes, blocking)

        def to_elo(beta):
            return (beta - beta[anchor]) * ars.ELO_SCALE + ars.ELO_ANCHOR

        point = to_elo(_bt_fit_counts(per_dataset.sum(axis=0)))
        frame = pd.DataFrame({"recipe": recipes, "elo": point})
        frame["elo_ci_low"] = frame["elo_ci_high"] = frame["elo_boot_median"] = np.nan
        frame["frac_boot_above_none"] = np.nan
        if n_bootstrap > 0:
            rng = np.random.default_rng(seed + b_idx)
            n_d = len(datasets)
            draws = np.empty((n_bootstrap, len(recipes)))
            for b in range(n_bootstrap):
                counts = np.bincount(rng.integers(0, n_d, n_d), minlength=n_d)
                draws[b] = to_elo(_bt_fit_counts(np.tensordot(counts, per_dataset, axes=1)))
            frame["elo_ci_low"] = np.percentile(draws, 2.5, axis=0)
            frame["elo_ci_high"] = np.percentile(draws, 97.5, axis=0)
            frame["elo_boot_median"] = np.median(draws, axis=0)
            frame["frac_boot_above_none"] = (draws > ars.ELO_ANCHOR).mean(axis=0)
        frame = frame.sort_values("elo", ascending=False)
        frame["position"] = np.arange(1, len(frame) + 1)
        frames.append(frame.assign(blocking=blocking, n_datasets=len(datasets),
                                   n_blocks=long.groupby(["model", "key"]).ngroups,
                                   n_bootstrap=n_bootstrap))
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------------------------
# Held-out fixed-best check
# ---------------------------------------------------------------------------------------------

MIN_HELDOUT_DATASETS_PER_HALF = 3


def _select_fixed_best(W: pd.DataFrame, datasets, higher_better: bool) -> str:
    """The model's best recipe over ``datasets`` by the median rule (``recipe_rule.median_rule``,
    the same rule as ``analyze_prep_effects._tiers``. ``W``: one model's
    (dataset, key) x recipe table of raw scores."""
    sub = W[W.index.get_level_values("dataset").isin(list(datasets))]
    return ape.median_rule_wide(sub, higher_better)


def _gain(sums: pd.DataFrame, datasets, recipe: str) -> tuple[float, float]:
    """(within, global) normalised-score gain of ``recipe`` over `none`, averaged over the
    targets of ``datasets`` (target-weighted, like the main analysis).

    (NaN, NaN) when ``recipe`` or `none` has no cell in ``datasets`` for this model -- possible
    under ``--exclude-collapsed`` when every `none` cell of a half was dropped as collapsed. The
    split is then skipped for that model by the NaN-aware aggregation in ``_heldout_fixed_best``.
    """
    sub = sums[sums["dataset"].isin(datasets)].groupby("recipe")[
        ["n", "within_norm", "global_norm"]].sum()
    if recipe not in sub.index or ape.USED_RECIPE not in sub.index:
        return np.nan, np.nan
    sel, used = sub.loc[recipe], sub.loc[ape.USED_RECIPE]
    return (sel["within_norm"] / sel["n"] - used["within_norm"] / used["n"],
            sel["global_norm"] / sel["n"] - used["global_norm"] / used["n"])


def _native_gain(sums: pd.DataFrame, datasets, recipe: str) -> float:
    """Mean native effect of ``recipe`` against `none` over the targets of ``datasets`` (log RMSE
    ratio, or minus the metric difference for higher-is-better metrics; negative = better)."""
    sub = sums[sums["dataset"].isin(datasets) & (sums["recipe"] == recipe)]
    return float(sub["native"].sum() / sub["n_native"].sum()) if sub["n_native"].sum() else np.nan


def _native_median(N: pd.DataFrame, datasets, recipe: str) -> float:
    """Median native effect of ``recipe`` against `none` over the targets of ``datasets`` (one
    model's (dataset, key) x recipe table of native effects; negative = better). The paper's held-out check reports this median."""
    if recipe not in N.columns:
        return np.nan
    v = N.loc[N.index.get_level_values("dataset").isin(list(datasets)), recipe].dropna()
    return float(v.median()) if len(v) else np.nan


def _frac_positive(gains: pd.Series) -> float:
    """Share of splits with a positive gain, over the splits where the gain is defined."""
    gains = gains.dropna()
    return (gains > 0).mean() if len(gains) else np.nan


def _n_splits_used(per_split: pd.DataFrame) -> dict[str, int]:
    """Splits with a defined gain, per evaluation half. Within- and global gains are NaN together
    (same missing `none` cell), so one count per half covers both."""
    return {"n_splits_used": int(per_split["heldout_gain_within_norm"].notna().sum()),
            "n_splits_used_insample_sel_half":
                int(per_split["insample_sel_half_gain_within_norm"].notna().sum()),
            "n_splits_used_insample_eval_half":
                int(per_split["insample_eval_half_gain_within_norm"].notna().sum())}


def _heldout_fixed_best(long: pd.DataFrame, n_splits: int, seed: int, higher_better: bool,
                        unit_of=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select the fixed-best recipe on a random half of the stratum's datasets, score it on the
    other half; repeated ``n_splits`` times with one seeded split sequence shared by all models.

    ``unit_of`` (dataset -> unit, e.g. ``_family``) splits whole units instead of datasets, so
    datasets of one family never sit on both sides; the halves then
    hold half the units, and their dataset counts vary per split.

    Per split and model this records the held-out gain over `none` (selected on A, scored on B),
    the in-sample gain on the selection half (selected on A, scored on A), and the in-sample
    gain on the evaluation half (selected on B, scored on B; same evaluation targets as the
    held-out gain, so held-out minus this is the selection optimism on identical data).
    Selection never sees the evaluation half's scores: within- and global normalised scores are
    computed per target, so no statistic of one half depends on the other.

    A gain is NaN when the half it is scored on has no `none` cell for the model (see ``_gain``).
    Means, percentiles and positive fractions are then taken over the remaining splits only, and
    ``n_splits_used_<gain>`` records how many splits each gain column is based on (= ``n_splits``
    unless cells were excluded).
    """
    # Native effect against `none` per (model, recipe, target), negative = better: log RMSE
    # ratio (lower-is-better metrics) or minus the difference (higher-is-better metrics).
    none = long.loc[long["recipe"] == ape.USED_RECIPE].set_index(["model", "key"])["score"]
    ref = none.reindex(pd.MultiIndex.from_frame(long[["model", "key"]])).to_numpy()
    x = long["score"].to_numpy()
    long = long.assign(native=-(x - ref) if higher_better else np.log(x / ref))
    sums = (long.groupby(["model", "recipe", "dataset"])
            .agg(n=("key", "size"), within_norm=("within_norm_score", "sum"),
                 within_rank=("within_rank", "sum"), global_norm=("global_norm_score", "sum"),
                 native=("native", "sum"), n_native=("native", "count"))
            .reset_index())
    datasets = np.array(sorted(long["dataset"].unique()))
    n_d = len(datasets)
    unit = np.array([unit_of(d) for d in datasets]) if unit_of else datasets
    units = np.array(sorted(set(unit)))
    n_u = len(units)
    rng = np.random.default_rng(seed)
    splits = [rng.permutation(n_u) for _ in range(n_splits)]
    split_sets = []
    for p in splits:
        first = set(units[p[:n_u // 2]])
        in_first = np.array([u in first for u in unit])
        split_sets.append((frozenset(datasets[in_first]), frozenset(datasets[~in_first])))
    # dataset count of the selection half (fixed for dataset splits, the mean for unit splits)
    n_sel = round(float(np.mean([len(a) for a, _ in split_sets])), 1) if unit_of else n_d // 2
    n_distinct = len({a for a, _ in split_sets})

    rows, summary = [], []
    for model, msums in sums.groupby("model"):
        W = long[long["model"] == model].pivot_table(index=["dataset", "key"], columns="recipe",
                                                     values="score")
        N = long[long["model"] == model].pivot_table(index=["dataset", "key"], columns="recipe",
                                                     values="native")
        full_best = _select_fixed_best(W, datasets, higher_better)
        full_within, full_global = _gain(msums, datasets, full_best)
        per_split = []
        for s, (sel_half, eval_half) in enumerate(split_sets):
            chosen = _select_fixed_best(W, sel_half, higher_better)
            eval_best = _select_fixed_best(W, eval_half, higher_better)
            hw, hg = _gain(msums, eval_half, chosen)
            hn = _native_gain(msums, eval_half, chosen)
            hm = _native_median(N, eval_half, chosen)
            sw, sg = _gain(msums, sel_half, chosen)
            ew, eg = _gain(msums, eval_half, eval_best)
            per_split.append({
                "model": model, "split": s, "selected_recipe": chosen,
                "matches_full_fixed_best": chosen == full_best,
                "heldout_gain_within_norm": hw, "heldout_gain_global_norm": hg,
                "heldout_native_effect": hn, "heldout_native_median": hm,
                "insample_sel_half_gain_within_norm": sw, "insample_sel_half_gain_global_norm": sg,
                "insample_eval_half_gain_within_norm": ew, "insample_eval_half_gain_global_norm": eg,
            })
        ps = pd.DataFrame(per_split)
        rows.append(ps)
        modal = ps["selected_recipe"].value_counts()
        rec = {"model": model, "n_datasets": n_d, "n_units": n_u, "n_select_datasets": n_sel,
               "n_eval_datasets": n_d - n_sel, "n_splits": n_splits,
               "n_distinct_splits": n_distinct,
               "full_fixed_best": full_best,
               "full_insample_gain_within_norm": full_within,
               "full_insample_gain_global_norm": full_global,
               "full_insample_native_effect": _native_gain(msums, datasets, full_best),
               "full_insample_native_median": _native_median(N, datasets, full_best),
               "match_rate_full_fixed_best": ps["matches_full_fixed_best"].mean(),
               "modal_selected_recipe": modal.index[0],
               "modal_selected_share": modal.iloc[0] / n_splits,
               "n_distinct_selected": len(modal)}
        for col in ["heldout_gain_within_norm", "heldout_gain_global_norm",
                    "insample_sel_half_gain_within_norm", "insample_sel_half_gain_global_norm",
                    "insample_eval_half_gain_within_norm", "insample_eval_half_gain_global_norm"]:
            rec[f"{col}_mean"] = ps[col].mean()
            rec[f"{col}_p2.5"] = ps[col].quantile(0.025)
            rec[f"{col}_p97.5"] = ps[col].quantile(0.975)
        rec["heldout_native_effect_mean"] = ps["heldout_native_effect"].mean()
        rec["heldout_native_effect_p2.5"] = ps["heldout_native_effect"].quantile(0.025)
        rec["heldout_native_effect_p97.5"] = ps["heldout_native_effect"].quantile(0.975)
        # median over the held-out targets per split, summarized by its median over the splits
        rec["heldout_native_median_med"] = ps["heldout_native_median"].median()
        rec["heldout_native_median_p2.5"] = ps["heldout_native_median"].quantile(0.025)
        rec["heldout_native_median_p97.5"] = ps["heldout_native_median"].quantile(0.975)
        rec["frac_heldout_gain_within_positive"] = _frac_positive(ps["heldout_gain_within_norm"])
        rec["frac_heldout_gain_global_positive"] = _frac_positive(ps["heldout_gain_global_norm"])
        rec.update(_n_splits_used(ps))
        summary.append(rec)

    splits_df = pd.concat(rows, ignore_index=True)
    summary = pd.DataFrame(summary)
    # Stratum-level row: per split, the mean over models; intervals over splits.
    by_split = splits_df.groupby("split")[[c for c in splits_df.columns if "gain" in c]].mean()
    pooled = {"model": "__mean_over_models__", "n_datasets": n_d, "n_units": n_u,
              "n_select_datasets": n_sel,
              "n_eval_datasets": n_d - n_sel, "n_splits": n_splits,
              "n_distinct_splits": n_distinct,
              "full_insample_gain_within_norm": summary["full_insample_gain_within_norm"].mean(),
              "full_insample_gain_global_norm": summary["full_insample_gain_global_norm"].mean(),
              "match_rate_full_fixed_best": splits_df["matches_full_fixed_best"].mean()}
    for col in by_split.columns:
        pooled[f"{col}_mean"] = by_split[col].mean()
        pooled[f"{col}_p2.5"] = by_split[col].quantile(0.025)
        pooled[f"{col}_p97.5"] = by_split[col].quantile(0.975)
    pooled["frac_heldout_gain_within_positive"] = _frac_positive(by_split["heldout_gain_within_norm"])
    pooled["frac_heldout_gain_global_positive"] = _frac_positive(by_split["heldout_gain_global_norm"])
    pooled.update(_n_splits_used(by_split))
    summary = pd.concat([summary, pd.DataFrame([pooled])], ignore_index=True)
    summary["few_datasets_flag"] = (n_u - n_u // 2 < MIN_HELDOUT_DATASETS_PER_HALF
                                    or n_u // 2 < MIN_HELDOUT_DATASETS_PER_HALF)
    return summary, splits_df


def _write_significance(out_dir: Path, cd_summary, cd_ranks, cd_pairs, elo, heldout,
                        heldout_splits, heldout_family, heldout_family_splits) -> None:
    lead = ["task_type", "metric"]

    def write(frames, name):
        if frames:
            df = pd.concat(frames, ignore_index=True)
            df[lead + [c for c in df.columns if c not in lead]].to_csv(out_dir / name, index=False)

    write(cd_summary, "cd_friedman_nemenyi.csv")
    write(cd_ranks, "cd_average_ranks.csv")
    write(cd_pairs, "cd_recipe_pairs.csv")
    write(elo, "recipe_elo.csv")
    write(heldout, "heldout_fixed_best.csv")
    write(heldout_splits, "heldout_fixed_best_splits.csv")
    write(heldout_family, "heldout_fixed_best_family.csv")
    write(heldout_family_splits, "heldout_fixed_best_family_splits.csv")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tie-rtol", type=float, default=1e-6,
                    help="Relative tolerance under which two scores of one target count as tied "
                         "(0 disables). See _snap_near_ties.")
    ap.add_argument("--results-root", default=str(REPO_ROOT / "results" / "kfold" / "v1" / "data"))
    ap.add_argument("--models", default=str(REPO_ROOT / "configs" / "models" / "study1_active.json"))
    ap.add_argument("--dataset-lists", nargs="+",
                    default=[str(REPO_ROOT / p) for p in DEFAULT_DATASET_LISTS])
    ap.add_argument("--dataset-metadata", default=str(REPO_ROOT / "configs" / "dataset_metadata.json"))
    ap.add_argument("--model-metadata", default=str(REPO_ROOT / "configs" / "models" / "model_metadata.json"))
    ap.add_argument("--bootstrap", type=int, default=1000,
                    help="Dataset-clustered bootstrap repetitions for aggregate CIs (0 = off).")
    ap.add_argument("--quality-bootstrap", type=int, default=1000,
                    help="Dataset-clustered bootstrap repetitions for spectral-quality slopes.")
    ap.add_argument("--elo-bootstrap", type=int, default=None,
                    help="Dataset-clustered bootstrap repetitions for Elo CIs (default: --bootstrap).")
    ap.add_argument("--cd-alpha", type=float, default=0.05,
                    help="Significance level of the Nemenyi critical difference.")
    ap.add_argument("--heldout-splits", type=int, default=200,
                    help="Random half/half dataset splits for the held-out fixed-best check "
                         "(0 = off).")
    ap.add_argument("--exclude-collapsed", action="store_true",
                    help="Drop (model, recipe, target) cells with constant test predictions "
                         "in any fold instead of only flagging them.")
    ap.add_argument("--keep-degenerate-pools", action="store_true",
                    help="Keep (model, target) pools whose recipe scores are all tied (dropped by default).")
    ap.add_argument("--uniform-bagging-only", action="store_true",
                    help="Sensitivity check: keep only (model, target) groups whose cells were all "
                         "fitted with the same number of bag folds, so no recipe comparison mixes "
                         "bagging protocols.")
    ap.add_argument("--repeats", nargs="+", type=int, default=list(DEFAULT_REPEATS),
                    help="Outer CV repeats whose fold results are expected and analysed "
                         "(default: %(default)s -- repeat 0 only, the project-wide setup; "
                         "Study 1 has no other repeats). Cells are selected by path, so "
                         "other repeats in the shared tree or in --extra-cell-scores are never read.")
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="Run even if expected cells are missing (otherwise abort).")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "results" / "main_grid" / "analysis"))
    ap.add_argument("--cell-cache", default=None,
                    help="Parsed per-fold score cache of the local results.pkl files (default: "
                         "<out-dir>/cell_scores.csv). It is rewritten on every run, so it must not "
                         "be one of the --extra-cell-scores files.")
    ap.add_argument("--extra-cell-scores", nargs="*", default=[],
                    help="Per-fold score CSVs (cell_scores.csv columns) extracted on another "
                         "machine, used for expected cells whose results.pkl is not on local disk.")
    ap.add_argument("--series-map", default=None,
                    help="JSON with a 'series' object {series: [datasets]}. "
                         "Datasets of one sample series then "
                         "form one unit in the dataset-level aggregates, the clustered bootstrap, "
                         "the Friedman/Nemenyi and Bradley-Terry blockings and the held-out split; "
                         "unlisted datasets are their own series. The spectral-quality analysis "
                         "and within_cell_ranks.csv keep the original datasets.")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    models = ape._load_models(Path(args.models))
    unknown = sorted(set(models) - set(FRAMEWORK_BY_MODEL))
    if unknown:
        raise ValueError(f"No framework prefix for {unknown}; add to FRAMEWORK_BY_MODEL after "
                         "checking the real result directory names")
    dataset_metadata = json.loads(Path(args.dataset_metadata).read_text())
    dataset_meta = ape._load_dataset_meta(Path(args.dataset_metadata))
    model_families = _model_families(Path(args.model_metadata), models)
    series_of = {}
    if args.series_map:
        for series, members in json.loads(Path(args.series_map).read_text())["series"].items():
            for dataset in members:
                series_of[dataset] = series

    expected = _expected_cells(models, dataset_metadata, args.dataset_lists, args.repeats)
    print(f"Outer CV repeats analysed (--repeats): {sorted(set(args.repeats))}")
    cache_path = Path(args.cell_cache) if args.cell_cache else out_dir / "cell_scores.csv"
    if any(cache_path.resolve() == Path(p).resolve() for p in args.extra_cell_scores):
        raise SystemExit(f"--cell-cache {cache_path} is also passed as --extra-cell-scores; the cache "
                         "is rewritten from the local results.pkl files and would overwrite it. "
                         "Use a new --out-dir or pass a different --cell-cache.")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cells = _load_cell_scores(expected, Path(args.results_root), cache_path, args.workers,
                              [Path(p) for p in args.extra_cell_scores])
    coverage = _coverage(expected, cells)
    coverage.to_csv(out_dir / "coverage.csv", index=False)
    n_missing = int(coverage["n_missing"].sum())
    if n_missing:
        print("Missing folds per model:")
        print(coverage.groupby("model")["n_missing"].sum().loc[lambda s: s > 0].to_string())
        if not args.allow_incomplete:
            sys.exit(f"{n_missing} expected fold result(s) missing; rerun with "
                     "--allow-incomplete for a partial analysis.")

    protocol = (cells.groupby(["model", "recipe", "n_bag_folds"], dropna=False).size()
                .rename("n_folds").reset_index())
    protocol.to_csv(out_dir / "protocol_summary.csv", index=False)
    mixed = protocol.groupby("model")["n_bag_folds"].nunique(dropna=False).loc[lambda s: s > 1]
    if not mixed.empty:
        print("Models whose cells mix bag-fold settings (see protocol_summary.csv):")
        print(protocol[protocol["model"].isin(mixed.index)]
              .groupby(["model", "n_bag_folds"], dropna=False)["n_folds"].sum().to_string())

    if args.uniform_bagging_only:
        n_settings = cells.groupby(["model", "key"])["n_bag_folds"].transform("nunique")
        dropped = cells.loc[n_settings > 1, ["model", "key"]].drop_duplicates()
        print(f"--uniform-bagging-only: dropping {len(dropped)} (model, target) group(s) that mix "
              "bag-fold settings")
        print(dropped.groupby("model").size().to_string())
        cells = cells[n_settings == 1]

    # One score per (model, recipe, target): mean over folds. Sort first so the summation order
    # is fixed: recipes a model is invariant to (e.g. trees under stdscale) give bit-identical
    # fold scores, and an order-dependent last-bit difference in the mean would otherwise turn
    # that exact tie into an arbitrary win that varies with the parallel load order.
    cells = cells.sort_values(["model", "recipe", "key", "repeat", "fold"], kind="stable")
    per_cell = (cells.groupby(["model", "recipe", "key", "dataset", "task_type", "metric"],
                              as_index=False)
                .agg(score=("score", "mean"), n_folds=("score", "size"),
                     constant_prediction=("constant_prediction", "any"),
                     time_train_s=("time_train_s", "sum")))
    per_cell = _snap_near_ties(per_cell, args.tie_rtol)
    flags = per_cell[per_cell["constant_prediction"]]
    flags.to_csv(out_dir / "collapse_flags.csv", index=False)
    print(f"Constant-prediction cells: {len(flags)} of {len(per_cell)} "
          f"({'excluded' if args.exclude_collapsed else 'kept, flagged'})")
    if not flags.empty:
        print(flags.groupby(["model", "task_type"]).size().to_string())
    deg = degenerate_pools(per_cell)
    deg.to_csv(out_dir / "degenerate_pools.csv", index=False)
    print(f"All-tied (model, target) pools: {len(deg)} "
          f"({'kept' if args.keep_degenerate_pools else 'dropped'})")
    if not deg.empty:
        print(deg.groupby(["model", "task_type"]).size().to_string())
    if not args.keep_degenerate_pools:
        per_cell = per_cell[~per_cell.set_index(["model", "key"]).index.isin(deg.set_index(["model", "key"]).index)]
    if args.exclude_collapsed:
        per_cell = per_cell[~per_cell["constant_prediction"]]
    per_cell["mcc"] = np.nan  # ape's frames carry this column; the collapse check above replaces it

    within_frames, tier_frames, recipe_frames = [], [], []
    quality_frames, quality_dataset_frames, cell_rank_frames = [], [], []
    cd_summary_frames, cd_rank_frames, cd_pair_frames = [], [], []
    elo_frames, heldout_frames, heldout_split_frames = [], [], []
    heldout_family_frames, heldout_family_split_frames = [], []
    elo_bootstrap = args.bootstrap if args.elo_bootstrap is None else args.elo_bootstrap
    for task_idx, (task_name, metric, higher_better) in enumerate(STRATA):
        long = per_cell[per_cell["task_type"] == task_name].drop(columns=["task_type", "metric"])
        if long.empty:
            print(f"[{task_name}] no cells")
            continue
        print(f"\n[{task_name}] {long['key'].nunique()} targets, {long['dataset'].nunique()} "
              f"datasets, {long['model'].nunique()} models, metric={metric}")
        long = long.merge(dataset_meta, on="dataset", how="left")
        long = ape._add_within_model_stats(long, higher_better)
        long = ape._add_global_stats(long, higher_better)
        long = ape._add_beats_used(long, higher_better)

        quality, quality_datasets = ape._conditional_quality_effects(
            long, task_name, model_families, args.quality_bootstrap, higher_better)
        quality["analysis_scope"] = "full_grid"
        quality_datasets["analysis_scope"] = "full_grid"
        quality_frames.append(quality)
        quality_dataset_frames.append(quality_datasets)

        ape._coverage_warnings(long, task_name)
        cell_rank_frames.append(
            long[["model", "recipe", "key", "dataset", "domain", "score", "within_rank",
                  "within_norm_score", "global_rank", "global_norm_score", "beats_used"]]
            .assign(task_type=task_name, metric=metric, higher_better=higher_better,
                    model_family=long["model"].map(model_families)))
        if series_of:
            # From here on "dataset" is the independence unit: a sample series.
            long["dataset"] = long["dataset"].map(lambda d: series_of.get(d, d))
            print(f"[{task_name}] {long['dataset'].nunique()} sample series")

        # Seed offset by stratum name, fixed to the stratum's position in the three-stratum list
        # used earlier (binary, multiclass, regression), so regression keeps its
        # bootstrap draws; classification takes multiclass's.
        boot_base = 20261019 + 1000 * {"binary": 0, "multiclass": 1, "classification": 1,
                                       "regression": 2}[task_name]
        for i, level in enumerate(ape.AGG_LEVELS):
            agg = ape._aggregate_level_ci(long, level, args.bootstrap, seed=boot_base + i)
            within_frames.append(agg.assign(task_type=task_name, metric=metric))
            rec = ape._recipe_level_ci(long, level, args.bootstrap, seed=boot_base + 500 + i)
            recipe_frames.append(rec.assign(task_type=task_name, metric=metric))
        tiers = ape._tiers_ci(long, higher_better, args.bootstrap, seed=boot_base + 900)
        tier_frames.append(tiers.assign(task_type=task_name, metric=metric))

        stratum = {"task_type": task_name, "metric": metric}
        cd_summary, cd_ranks, cd_pairs = _cd_analysis(long, args.cd_alpha)
        cd_summary_frames.append(cd_summary.assign(**stratum))
        cd_rank_frames.append(cd_ranks.assign(**stratum))
        cd_pair_frames.append(cd_pairs.assign(**stratum))
        for _, row in cd_summary.iterrows():
            print(f"[{task_name}] Friedman ({row['blocking']}, n={row['n_blocks']}): "
                  f"chi2={row['friedman_chi2']:.1f} p={row['friedman_p']:.2g}; "
                  f"CD={row['cd']:.2f}; best={row['best_recipe']} ({row['best_avg_rank']:.2f}), "
                  f"none={row['none_avg_rank']:.2f}; better than none: "
                  f"{row['separated_better_than_none'] or '-'}")
        elo = _elo_analysis(long, elo_bootstrap, seed=boot_base + 700)
        elo_frames.append(elo.assign(**stratum))
        top = elo[elo["blocking"] == "model_target"].head(5)
        print(f"[{task_name}] Elo top 5 (none = 1000): " + ", ".join(
            f"{r.recipe} {r.elo:.0f} [{r.elo_ci_low:.0f}, {r.elo_ci_high:.0f}]"
            for r in top.itertuples()))
        if args.heldout_splits > 0:
            heldout, heldout_splits = _heldout_fixed_best(long, args.heldout_splits,
                                                          seed=boot_base + 800,
                                                          higher_better=higher_better)
            mismatch = heldout.merge(tiers[["model", "fixed_best_recipe"]], on="model")
            mismatch = mismatch[mismatch["full_fixed_best"] != mismatch["fixed_best_recipe"]]
            if not mismatch.empty:
                raise RuntimeError(f"held-out check's full-data fixed-best disagrees with "
                                   f"_tiers for {mismatch['model'].tolist()}")
            used_cols = ["n_splits_used", "n_splits_used_insample_sel_half",
                         "n_splits_used_insample_eval_half"]
            skipped = heldout[(heldout[used_cols] < heldout["n_splits"].to_numpy()[:, None])
                              .any(axis=1)]
            for row in skipped.itertuples():
                print(f"[{task_name}] held-out check, {row.model}: splits skipped for a missing "
                      f"'{ape.USED_RECIPE}' cell -- used held-out {row.n_splits_used}, "
                      f"sel-half {row.n_splits_used_insample_sel_half}, "
                      f"eval-half {row.n_splits_used_insample_eval_half} of {row.n_splits}")
            heldout_frames.append(heldout.assign(**stratum))
            heldout_split_frames.append(heldout_splits.assign(**stratum))
            fam, fam_splits = _heldout_fixed_best(long, args.heldout_splits, seed=boot_base + 850,
                                                  higher_better=higher_better, unit_of=_family)
            heldout_family_frames.append(fam.assign(**stratum))
            heldout_family_split_frames.append(fam_splits.assign(**stratum))

        rec_target = recipe_frames[-len(ape.AGG_LEVELS)]
        print(f"[{task_name}] win-rate vs '{ape.USED_RECIPE}' by recipe (target level, all models):")
        for _, row in rec_target.sort_values("win_rate", ascending=False).iterrows():
            print(f"    {row['recipe']:20s} {row['win_rate']:.1%}  "
                  f"mean within-rank {row['within_rank']:.1f}")

    pd.concat(cell_rank_frames, ignore_index=True).to_csv(out_dir / "within_cell_ranks.csv", index=False)
    pd.concat(recipe_frames, ignore_index=True).to_csv(out_dir / "recipe_summary.csv", index=False)
    within_all = pd.concat(within_frames, ignore_index=True)
    within_all.to_csv(out_dir / "within_model_summary.csv", index=False)
    within_all[["model", "recipe", "task_type", "metric", "agg_level", "global_rank",
                "global_norm_score", "n_units"]].to_csv(out_dir / "global_summary.csv", index=False)
    tiers_all = pd.concat(tier_frames, ignore_index=True)
    tiers_all.to_csv(out_dir / "oracle_vs_used.csv", index=False)

    quality_all = pd.concat(quality_frames, ignore_index=True)
    quality_all.to_csv(out_dir / "spectral_quality_effects.csv", index=False)
    quality_datasets_all = pd.concat(quality_dataset_frames, ignore_index=True)
    quality_datasets_all.to_csv(out_dir / "spectral_quality_dataset_benefits.csv", index=False)
    (quality_datasets_all
     .groupby(["task_type", "domain", "model_family", "recipe", "spectral_quality_tertile"],
              observed=True)
     .agg(mean_benefit_vs_none=("benefit_vs_none", "mean"),
          median_benefit_vs_none=("benefit_vs_none", "median"),
          n_datasets=("dataset", "nunique"),
          mean_models_per_dataset=("n_models", "mean"))
     .reset_index()
     .to_csv(out_dir / "spectral_quality_tertiles.csv", index=False))

    _write_significance(out_dir, cd_summary_frames, cd_rank_frames, cd_pair_frames, elo_frames,
                        heldout_frames, heldout_split_frames, heldout_family_frames,
                        heldout_family_split_frames)

    print("\nUsed / fixed-best / oracle (within-model rank of 23, lower = better):")
    for _, row in tiers_all.iterrows():
        print(f"  {row['model']:13s} [{row['task_type']:10s}] used={row['used_within_rank']:5.1f}  "
              f"fixed_best({row['fixed_best_recipe']})={row['fixed_best_within_rank']:5.1f}  "
              f"oracle global rank={row['oracle_global_rank']:.1f}")
    print(f"\nWritten to {out_dir}")


if __name__ == "__main__":
    main()
