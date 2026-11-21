#!/usr/bin/env python
"""Analyse Study 2's real (cross-model) k-fold preprocessing-parameter calibration run.

Reads the batched repeated-k-fold ("Pipeline B") result tree at
``results/kfold/v1/data/<framework>_c<N>_BAG_L<M>__recipe_<variant>/<dataset>__<target_idx>/
<repeat>_<fold>/results.pkl`` -- NOT the flat ``results/paramabl_*/metrics/*.csv`` layout that
``scripts/analyze_param_ablation.py`` (and the PLS-only preliminary run under
``results/analysis/param_ablation/pls_preliminary/``) consume. That script's variant/knob-group
discovery, delta computation, dataset-clustered bootstrap aggregation, and verdict logic are
reused unchanged (imported below); only score *loading* is new, because the k-fold pipeline
stores one gzip-pickled OOF result per (model, recipe, dataset, target, repeat, fold) rather than
one pre-aggregated ``metrics.csv`` per recipe run.

Binding rules (docs/studies.md), carried over from the flat-layout
script:
  - classification and regression are never pooled;
  - balanced accuracy (all classification targets, one stratum; pass fold
    scores rewritten by ``swap_classification_metric.py``) and raw RMSE (regression) are the
    headline metrics, read from each row's ``problem_type``/``metric`` fields (cross-checked
    against ``configs/dataset_metadata.json``'s ``n_classes``). Unswapped ROC AUC / log loss
    rows are still accepted as binary / multiclass strata;
  - repeated repeat/fold cells are averaged into one (model, recipe, target) score before any
    higher-level aggregation, exactly like the flat-layout script's seed averaging;
  - an oracle/best-swept-value comparison is a validation check on the fixed defaults, not a
    per-dataset tuning recommendation (see ``_verdicts`` in analyze_param_ablation.py).

The move/flat/family-dependent decision rule is DROPPED.
Study 2 answers "were Study 1's fixed preprocessing parameters a reasonable choice, and would
tuning them change Study 1's conclusions?". Primary outputs:
  kfold_param_ablation_best_by_family.csv   per knob group x task stratum x {overall, family,
      model} x aggregation unit: default and best swept value, gain over the default on Study 1's
      normalised scale (within-model and global; see "Study 1 scale" below) and on the
      within-knob scale, dataset-clustered CIs (re-selecting the best per draw, and with the
      selected value held fixed), and Study 1 reference magnitudes on the same cells.
  kfold_param_ablation_study1_rank_flips.csv / _study1_model_order.csv   headline robustness:
      does replacing a Study 1 recipe's default parameters with the best value change its
      position among Study 1's 23 recipes, the fixed-best recipe, or the model order.
  kfold_param_ablation_default_vs_study1*.csv, _none_bagfold_shift.csv, _protocol.csv
      protocol compatibility (split identity, bag folds, time limits).
Audit only (earlier framing, unchanged): effects, aggregates, verdict, rank_flips
(sign flip of the method-vs-none advantage across swept values, within-knob+none pool),
method_vs_none, coverage.

Repeats: only repeat 0 -- one 3-fold CV run, as in
Study 1 -- is analysed by default (--repeats, default [0]). The filter is applied to every fold
result, including the shared `none` baseline, directly after loading. The first seven knob groups'
repeats 1-2 exist on disk and are deliberately unused; pass --repeats 0 1 2 for an audit.

Standalone:
    python scripts/analyze_kfold_param_ablation.py \
        --fold-scores results/kfold/v1/analysis/study2/study2_fold_scores_htw_20261021.csv
    (fold-score CSV written where the fits are by scripts/extract_kfold_fold_scores.py; without
    --fold-scores the local pickles under --data-root are parsed instead)
"""

from __future__ import annotations

import argparse
import binascii
import gzip
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from analyze_param_ablation import (  # noqa: E402
    _variants, _effects, _aggregate, _verdicts, _json_params, _point, _default_mask,
)
from analyze_prep_effects import _dataset_cluster_resample, _rank_and_norm, median_rule_wide  # noqa: E402

# AutoGluon/tabarena's default per-model framework name (the "<key>_c<config_index+1>_BAG_L<n>"
# convention used for results/kfold/v1/data's directory names) does not match RamanBench's own
# short model keys for every model. This maps the k-fold pipeline's actual "nine CPU models"
# roster (docs/studies.md, Study 2 scope) -- confirmed against the
# real directory names on the cluster, not guessed. Fails loudly on an
# unrecognized prefix rather than silently mislabeling a model's family.
FRAMEWORK_TO_MODEL_KEY = {
    "PLS": "PLS",
    "PCR": "PCR",
    "Ridge": "RIDGE",
    "KNeighbors": "KNN",
    "SVM": "SVM",
    "PCA-LDA": "PCALDA",
    "RandomForest": "RF",
    "XGBoost": "XGB",
    "LightGBM": "GBM",
}

_RUN_DIR_RE = re.compile(r"^(?P<framework>.+)_c\d+_BAG_L\d+__recipe_(?P<variant>.+)$")

# No dataset is excluded by default. synthetic_organic_pigments_raw used to be: its earlier Study 2
# cells regressed against a meaningless row-index target (raman_data#44), whose RMSE scale
# dominated pooled deltas. It was re-run as the 5-class classification task it is (log loss), so
# the reason no longer applies; --exclude-datasets remains available for sensitivity checks.
DEFAULT_EXCLUDED_DATASETS: list[str] = []

# Outer CV repeats analysed by default: the first run
# only -- repeat 0, one 3-fold CV, matching Study 1's n_repeats=1 x n_splits=3. The first seven
# knob groups (sg/asls/derivative/airpls/arpls/emsc/wavelet) were fitted with 3 repeats; their
# repeats 1-2 stay on disk but are excluded unless --repeats asks for them. See
# docs/studies.md (Study 2)'s "Repeat 0 only" section.
DEFAULT_REPEATS: tuple[int, ...] = (0,)


def _filter_repeats(folds: pd.DataFrame, repeats) -> pd.DataFrame:
    """Keep only fold results whose outer repeat is in `repeats` -- swept variants and `none`
    alike -- and log what was dropped. Called directly after loading so no later aggregation
    (effects, none baseline, Study 1 scale, Study 8's nested selection) ever sees other repeats."""
    repeats = sorted({int(r) for r in repeats})
    keep = folds["repeat"].isin(repeats)
    dropped = folds.loc[~keep]
    if len(dropped):
        by = dropped.assign(kind=np.where(dropped["variant"] == "none", "none", "variant")) \
            .groupby(["kind", "repeat"]).size().to_dict()
        print(f"--repeats {repeats}: kept {int(keep.sum())} fold result(s), dropped {len(dropped)} "
              f"from other repeats {by}")
    else:
        print(f"--repeats {repeats}: kept all {int(keep.sum())} fold result(s)")
    if not keep.any():
        raise SystemExit(f"No fold results left for repeats {repeats}")
    return folds[keep].reset_index(drop=True)


def _model_key(framework: str) -> str:
    if framework not in FRAMEWORK_TO_MODEL_KEY:
        raise ValueError(
            f"Unrecognized AutoGluon framework prefix {framework!r}; add it to "
            "FRAMEWORK_TO_MODEL_KEY (scripts/analyze_kfold_param_ablation.py) after "
            "confirming its RamanBench model key -- do not guess a mapping silently.")
    return FRAMEWORK_TO_MODEL_KEY[framework]


def _metric_policy_from_result(problem_type: str) -> tuple[str, str, float]:
    """(classification_subtype, metric, direction), straight from the result's own
    problem_type rather than a second, possibly-stale dataset_metadata.json lookup."""
    if problem_type == "regression":
        return "regression", "rmse", -1.0
    if problem_type == "classification":  # swap_classification_metric.py output
        return "classification", "balanced_accuracy", 1.0
    if problem_type == "binary":
        return "binary", "roc_auc", 1.0
    if problem_type == "multiclass":
        return "multiclass", "log_loss", -1.0
    raise ValueError(f"Unrecognized problem_type {problem_type!r}")


def _native_score(metric: str, metric_error: float) -> float:
    """tabarena's metric_error is always oriented so lower means worse, to report every
    metric uniformly as an 'error'. roc_auc is the one metric of the three where that
    orientation is flipped relative to its native higher-is-better statistic."""
    if metric == "roc_auc":
        return 1.0 - metric_error
    return metric_error  # rmse, log_loss: the error already is the native metric


def _check_n_classes(dataset: str, subtype: str, dataset_metadata: dict) -> None:
    n_classes = dataset_metadata.get(dataset, {}).get("n_classes")
    if n_classes is None:
        return  # domain/metadata gaps are reported once, in main(); not fatal here
    n_classes = int(n_classes)
    expected = {"regression": None, "binary": 2}.get(subtype, "multiclass")
    if subtype == "regression" and n_classes not in (0, None):
        # Some regression datasets still carry a stale n_classes field; only classification
        # subtypes are load-bearing here, so this is a soft check.
        return
    if subtype == "classification" and n_classes < 2:
        raise ValueError(f"{dataset}: result says classification but dataset_metadata n_classes={n_classes}")
    if subtype == "binary" and n_classes != 2:
        raise ValueError(f"{dataset}: result says binary but dataset_metadata n_classes={n_classes}")
    if subtype == "multiclass" and n_classes <= 2:
        raise ValueError(f"{dataset}: result says multiclass but dataset_metadata n_classes={n_classes}")


def _iter_result_files(data_root: Path, variant: str, strict: bool = True):
    """`strict=True` (the default, used for Study 2's own swept parameter variants) fails
    loudly on a framework prefix outside `FRAMEWORK_TO_MODEL_KEY` -- those variant directories
    should only ever be produced by this study's nine CPU models, so an unrecognized prefix
    there signals a real mapping gap worth catching.

    `strict=False` (used for the `none` recipe, see `_none_scores`) skips unrecognized
    frameworks instead: `results/kfold/v1/data` is the shared per-fold cache root for every
    model/study on the cluster (not just this one), and `recipe_none` in particular is written
    by every model in the full project roster (e.g. DEEPCNN/REZERONET/RAMANPFN and the rest of
    the 21-model grid), confirmed after a full 10-knob-group resync pulled those
    sibling studies' `none` baselines into the same directory tree. Those extra models are out
    of scope for this CPU-only calibration and must not abort the whole run."""
    unrecognized: set[str] = set()
    for model_dir in sorted(data_root.glob(f"*__recipe_{variant}")):
        m = _RUN_DIR_RE.match(model_dir.name)
        if not m or m.group("variant") != variant:
            continue
        framework = m.group("framework")
        if not strict and framework not in FRAMEWORK_TO_MODEL_KEY:
            unrecognized.add(framework)
            continue
        model_key = _model_key(framework)
        yield from ((model_key, p) for p in model_dir.glob("*/*/results.pkl"))
    if unrecognized:
        print(f"[_iter_result_files] skipped {len(unrecognized)} out-of-scope framework(s) "
              f"for recipe {variant!r}: {sorted(unrecognized)}")


def _load_one(pkl_path: Path) -> dict:
    with gzip.open(pkl_path, "rb") as f:
        return pickle.load(f)


def _load_fold_table(data_root: Path, variants: pd.DataFrame, dataset_metadata: dict,
                     fold_scores: list[Path], workers: int = 4,
                     train_sizes: dict | None = None) -> pd.DataFrame:
    """One row per (variant-or-none, model, key, repeat, fold) result, with protocol fields.

    Source is either ``--fold-scores`` CSVs written by ``scripts/extract_kfold_fold_scores.py``
    where the pickles live (the complete sweep tree is not published; see that script's docstring),
    or, with no CSV given, the local pickles parsed in-process with the same extractor. Either
    way every row passes the same checks the pickle loaders above apply: metric policy from the
    result's own problem_type, task name == path key, n_classes cross-check.

    Columns: model, variant, knob_group (NaN for none), key, dataset, repeat, fold, score,
    classification_subtype, metric, direction, task_type, n_bag_folds, time_limit,
    constant_prediction, n_train (training rows per fold, the split-identity fingerprint; from
    the extractor's num_samples or the --train-sizes map), rel_path."""
    from extract_kfold_fold_scores import extract_one, list_result_files
    known = set(variants["variant"])
    if fold_scores:
        raw = pd.concat([pd.read_csv(p, low_memory=False) for p in fold_scores], ignore_index=True)
        raw = raw.drop_duplicates("rel_path", keep="last")
        print(f"Read {len(raw)} per-fold rows from {len(fold_scores)} --fold-scores file(s).")
    else:
        from multiprocessing import Pool
        files = list_result_files(data_root, known | {"none"})
        with Pool(workers) as pool:
            raw = pd.DataFrame(pool.map(extract_one, [(str(data_root), p) for p in files], chunksize=100))
    raw = raw[raw["recipe"].isin(known | {"none"})]
    if "err" in raw and raw["err"].notna().any():
        bad = raw[raw["err"].notna()]
        print(f"WARNING: dropping {len(bad)} unreadable/mismatched result(s), e.g. "
              f"{bad.iloc[0]['rel_path']}: {bad.iloc[0]['err']}")
        raw = raw[raw["err"].isna()]
    # Strict for swept variants, lenient for the shared none tree (see _iter_result_files).
    unknown = set(raw.loc[raw["recipe"] != "none", "framework"]) - set(FRAMEWORK_TO_MODEL_KEY)
    if unknown:
        _model_key(sorted(unknown)[0])  # raises with the standard message
    raw = raw[raw["framework"].isin(FRAMEWORK_TO_MODEL_KEY)].copy()
    raw["model"] = raw["framework"].map(FRAMEWORK_TO_MODEL_KEY)
    raw["dataset"] = raw["key"].str.rsplit("__", n=1).str[0]
    policy = {pt: _metric_policy_from_result(pt) for pt in raw["problem_type"].unique()}
    raw["classification_subtype"] = raw["problem_type"].map(lambda p: policy[p][0])
    raw["direction"] = raw["problem_type"].map(lambda p: policy[p][2])
    mismatch = raw[raw["metric"] != raw["problem_type"].map(lambda p: policy[p][1])]
    if not mismatch.empty:
        raise ValueError(f"{len(mismatch)} result(s) whose metric does not match the policy for "
                         f"their problem_type, e.g. {mismatch.iloc[0]['rel_path']}")
    for dataset, subtype in raw[["dataset", "classification_subtype"]].drop_duplicates().itertuples(index=False):
        _check_n_classes(dataset, subtype, dataset_metadata)
    raw["task_type"] = np.where(raw["classification_subtype"] == "regression", "regression", "classification")
    group_of = dict(zip(variants["variant"], variants["knob_group"]))
    raw["variant"] = raw["recipe"]
    raw["knob_group"] = raw["recipe"].map(group_of)
    raw["constant_prediction"] = raw["constant_prediction"].astype(str).str.lower().eq("true")
    if "num_samples" not in raw:
        raw["num_samples"] = np.nan
    if train_sizes is not None:
        raw["num_samples"] = raw["num_samples"].fillna(raw["rel_path"].map(train_sizes))
    raw["n_train"] = raw["num_samples"]
    cols = ["model", "variant", "knob_group", "key", "dataset", "repeat", "fold", "score",
            "classification_subtype", "metric", "direction", "task_type", "n_bag_folds",
            "time_limit", "constant_prediction", "n_train", "rel_path"]
    out = raw[cols].astype({"repeat": int, "fold": int, "score": float})
    # Fixed summation order for every later mean (see analyze_prep_effects_kfold's note on
    # order-dependent last-bit differences turning exact ties into wins).
    return out.sort_values(["variant", "model", "key", "repeat", "fold"], kind="stable").reset_index(drop=True)


def _scores_from_folds(folds: pd.DataFrame, variants: pd.DataFrame) -> pd.DataFrame:
    """_load_scores' schema (every repeat/fold averaged), from the fold table."""
    parameter_cols = [c for c in variants if c.startswith("prep_")]
    sv = folds[folds["variant"] != "none"]
    scores = (sv.groupby(["model", "key", "dataset", "classification_subtype", "metric", "direction",
                          "task_type", "knob_group", "variant"], as_index=False, sort=False)
              .agg(score=("score", "mean"), n_seeds=("score", "size")))
    params = variants.set_index("variant")[parameter_cols]
    return scores.join(params, on="variant")


def _none_from_folds(folds: pd.DataFrame) -> pd.DataFrame:
    """_none_scores' schema (none_score over every repeat, none_score_repeat0), from the fold table."""
    frame = folds[folds["variant"] == "none"]
    if frame.empty:
        return pd.DataFrame()
    group_cols = ["task_type", "classification_subtype", "metric", "model", "key"]
    full = frame.groupby(group_cols, as_index=False).agg(none_score=("score", "mean"))
    repeat0 = (frame[frame["repeat"] == 0].groupby(group_cols, as_index=False)
               .agg(none_score_repeat0=("score", "mean")))
    return full.merge(repeat0, on=group_cols, how="left")


# ---------------------------------------------------------------------------------------------
# Study 1 scale
# ---------------------------------------------------------------------------------------------
# Study 2 now answers "were Study 1's fixed parameters reasonable, and would tuning them change
# Study 1's conclusions?" -- so its gains must be on Study 1's normalised-score scale. Each Study 2
# cell (variant, model, target) is normalised AGAINST THE FIXED Study 1 pool for that target:
# within-model = the model's 23 PRIMARY_ANALYSIS_RECIPES scores, global = every Study 1 model x
# recipe. Best and median come from Study 1's pool only, so the variant is placed on Study 1's
# scale without changing it. Clipped to [0, 1] like RamanBench (`s1_within`, `s1_global`); the
# unclipped value (`*_raw`, > 1 = beats Study 1's best recipe for that model/target) is kept and
# counted. Study 1 cells are n_repeats=1 x n_splits=3, so the Study 2 score placed on this scale
# is the mean over repeat 0, folds 0-2 only (same splits; verified via
# kfold_param_ablation_default_vs_study1.csv).
#
# Knob group -> the Study 1 recipe whose fixed parameters equal that group's default variant
# (checked against RamanBench's mixin defaults, which Study 1's recipe configs
# rely on: every default in analyze_param_ablation.KNOWN_GROUPS matches). The *_isolated groups
# have no Study 1 counterpart (single method without SNV/BC) and are placed on the scale only.
STUDY1_RECIPE_BY_GROUP = {
    "sg": "sg", "asls": "bc", "derivative": "sg_d1_snv", "airpls": "airpls_snv",
    "arpls": "arpls_snv", "emsc": "emsc", "wavelet": "wavelet_bc_snv", "crr": "crr_snv",
    "gcu": "gcu", "lvse": "lvse", "avgpool": "avgpool", "decimate": "decimate",
}
STUDY1_DIR = REPO_ROOT / "results" / "main_grid" / "analysis"
# Published per-fold scores of the complete parameter sweep (swept variants and the method-alone
# groups, the subject-structured dataset on subject-grouped folds). Used by default when present;
# pass --fold-scores with no value to parse local pickles instead.
CANONICAL_FOLD_SCORES = REPO_ROOT / "results" / "parameter_sweep" / "fold_scores.csv.gz"
METHOD_ALONE_FOLD_SCORES = REPO_ROOT / "results" / "parameter_sweep" / "method_alone_fold_scores.csv.gz"


def _default_fold_scores() -> list[str]:
    return [str(p) for p in (CANONICAL_FOLD_SCORES, METHOD_ALONE_FOLD_SCORES) if p.is_file()]
S1_TIE_RTOL = 1e-6  # analyze_prep_effects_kfold.py --tie-rtol default


def _s1_norm(value: float, med: float, best: float) -> tuple[float, float]:
    """(clipped, unclipped) RamanBench score of an ORIENTED value (higher better) against a
    fixed pool's oriented median/best. Degenerate pool -> (0, NaN), as _rank_and_norm."""
    denom = best - med
    if not np.isfinite(value) or not denom > 1e-9:
        return 0.0, np.nan
    raw = (value - med) / denom
    return float(min(max(raw, 0.0), 1.0)), float(raw)


def _snap_to_pool(value: float, pool: np.ndarray) -> float:
    """Study 1 snapped scores within 1e-6 (relative) to one value before normalising; snap a
    placed score onto a pool value it is that close to, so an exact reproduction of a Study 1
    cell lands exactly on that cell's normalised score."""
    if pool.size:
        i = int(np.argmin(np.abs(pool - value)))
        if abs(pool[i] - value) <= S1_TIE_RTOL * max(abs(pool[i]), abs(value), 1e-12):
            return float(pool[i])
    return value


def _study1_pools(s1: pd.DataFrame) -> tuple[dict, dict]:
    """Oriented (median, best, pool array) per (model, key) [within] and per key [global]."""
    s1 = s1.assign(oriented=np.where(s1["higher_better"].astype(bool), 1.0, -1.0) * s1["score"])
    within = {k: (g.median(), g.max(), g.to_numpy()) for k, g in s1.groupby(["model", "key"])["oriented"]}
    glob = {k: (g.median(), g.max(), g.to_numpy()) for k, g in s1.groupby("key")["oriented"]}
    return within, glob


def _place_on_study1(frame: pd.DataFrame, s1: pd.DataFrame, score_col: str, prefix: str) -> pd.DataFrame:
    """Add <prefix>_within, <prefix>_within_raw, <prefix>_global, <prefix>_global_raw for
    frame[score_col] (native metric), using frame['direction'] for orientation."""
    within, glob = _study1_pools(s1)
    out = {f"{prefix}_{c}": [] for c in ("within", "within_raw", "global", "global_raw")}
    for model, key, value, direction in frame[["model", "key", score_col, "direction"]].itertuples(index=False):
        oriented = direction * value
        for scope, pools, pool_key in (("within", within, (model, key)), ("global", glob, key)):
            if pool_key in pools and pd.notna(value):
                med, best, arr = pools[pool_key]
                clipped, raw = _s1_norm(_snap_to_pool(oriented, arr), med, best)
            else:
                clipped, raw = np.nan, np.nan
            out[f"{prefix}_{scope}"].append(clipped)
            out[f"{prefix}_{scope}_raw"].append(raw)
    return frame.assign(**out)


def _repeat0_scores(folds: pd.DataFrame, n_splits: int = 3) -> pd.DataFrame:
    """Per (variant, model, key): mean over repeat 0 folds 0..n_splits-1, only when all
    present -- Study 1's protocol (n_repeats=1, n_splits=3)."""
    r0 = folds[(folds["repeat"] == 0) & (folds["fold"] < n_splits)]
    agg = (r0.groupby(["variant", "knob_group", "model", "key", "dataset", "task_type",
                       "classification_subtype", "metric", "direction"], dropna=False,
                      as_index=False, sort=False)
           .agg(score_r0=("score", "mean"), n_folds_r0=("score", "size"),
                n_bag_folds_r0=("n_bag_folds", lambda s: ";".join(sorted({str(int(x)) for x in s.dropna()}))),
                time_limit_r0=("time_limit", "max"),
                split_sig=("n_train", _split_signature)))
    return agg[agg["n_folds_r0"] == n_splits].drop(columns="n_folds_r0")


def _split_signature(n_train: pd.Series) -> str:
    """Training-set sizes of folds 0..2 in fold order ('' if unknown). Callers sort by fold."""
    if n_train.isna().any():
        return ""
    return ";".join(str(int(x)) for x in n_train)


def _study1_split_signatures(s1_cells: pd.DataFrame) -> pd.DataFrame:
    """Per (model, recipe, key): Study 1's repeat-0 split signature; plus, per (model, key), the
    signature most Study 1 recipes share ('modal'), used to flag Study 2 cells on another split."""
    c = s1_cells[s1_cells["repeat"] == 0].sort_values(["model", "recipe", "key", "fold"])
    sig = (c.groupby(["model", "recipe", "key"])["n_train"].agg(_split_signature)
           .rename("s1_split_sig").reset_index())
    return sig


def _load_scores(data_root: Path, variants: pd.DataFrame, dataset_metadata: dict) -> pd.DataFrame:
    """Mirror analyze_param_ablation.py's _load_scores output schema (model, key, dataset,
    score, n_seeds, classification_subtype, metric, direction, task_type, knob_group,
    variant, + prep_* columns), sourced from per-fold pickles instead of metrics.csv."""
    parameter_cols = [c for c in variants if c.startswith("prep_")]
    cells: dict[tuple, list[float]] = {}
    cell_meta: dict[tuple, dict] = {}
    for row in variants.to_dict("records"):
        variant = row["variant"]
        n_files = 0
        for model_key, pkl_path in _iter_result_files(data_root, variant):
            n_files += 1
            result = _load_one(pkl_path)
            name = result["task_metadata"]["name"]
            if "__" not in name:
                raise ValueError(f"Unexpected task name {name!r} in {pkl_path}")
            dataset = name.rsplit("__", 1)[0]
            subtype, metric, direction = _metric_policy_from_result(result["problem_type"])
            if result["metric"] != metric:
                raise ValueError(
                    f"{pkl_path}: result metric {result['metric']!r} != policy metric "
                    f"{metric!r} for problem_type {result['problem_type']!r}")
            _check_n_classes(dataset, subtype, dataset_metadata)
            score = _native_score(metric, float(result["metric_error"]))
            cell = (variant, model_key, name)
            cells.setdefault(cell, []).append(score)
            cell_meta[cell] = {
                "dataset": dataset, "classification_subtype": subtype,
                "metric": metric, "direction": direction,
                "task_type": "regression" if subtype == "regression" else "classification",
                "knob_group": row["knob_group"],
            }
        if n_files == 0:
            print(f"[{row['knob_group']}/{variant}] no result files found under {data_root}")
    rows = []
    for (variant, model_key, key), scores in cells.items():
        meta = cell_meta[(variant, model_key, key)]
        record = {
            "model": model_key, "key": key, "dataset": meta["dataset"],
            "score": float(np.mean(scores)), "n_seeds": len(scores),
            "classification_subtype": meta["classification_subtype"],
            "metric": meta["metric"], "direction": meta["direction"],
            "task_type": meta["task_type"], "knob_group": meta["knob_group"],
            "variant": variant,
        }
        variant_row = variants.loc[variants["variant"] == variant]
        for col in parameter_cols:
            record[col] = variant_row.iloc[0].get(col, np.nan) if not variant_row.empty else np.nan
        rows.append(record)
    return pd.DataFrame(rows)


# Knob groups computed under the reduced protocol (n_repeats=1, num_bag_folds=3; see
# docs/studies.md, Parameter sweep) -- "none" itself was computed under
# the OLD protocol (3 repeats for 6 models, mostly num_bag_folds=8) and is not being recomputed
# ("old results stay as-is" per the project's own decision). Comparing a new-protocol variant's
# score against a "none" average pooled over 3 repeats would silently mix repeat counts on the
# two sides of the comparison, so for these groups only, "none" is restricted to repeat=0 --
# matching the new groups' own single-repeat depth and leaving num_bag_folds (3 vs mostly 8) as
# the one remaining, accepted difference.
NEW_PROTOCOL_GROUPS = {"crr", "gcu", "lvse", "avgpool", "decimate"}  # pooling


def _none_scores(data_root: Path, dataset_metadata: dict) -> pd.DataFrame:
    """k-fold analogue of analyze_param_ablation.py's _none_scores: the matched
    augmentation-only reference needed for rank-flip checks, read the same way as every
    other variant rather than from a separately-named flat run directory.

    Retains each file's repeat index (parsed from its `<repeat>_<fold>` parent directory name)
    and returns two aggregations side by side -- `none_score` (averaged over every repeat/fold
    found, the historical behavior, used for every pre-existing knob group) and
    `none_score_repeat0` (averaged over repeat 0's folds only, used for NEW_PROTOCOL_GROUPS) --
    so callers can pick the comparable one per knob group without a second disk scan."""
    rows = []
    for model_key, pkl_path in _iter_result_files(data_root, "none", strict=False):
        result = _load_one(pkl_path)
        name = result["task_metadata"]["name"]
        dataset = name.rsplit("__", 1)[0] if "__" in name else name
        subtype, metric, direction = _metric_policy_from_result(result["problem_type"])
        _check_n_classes(dataset, subtype, dataset_metadata)
        score = _native_score(metric, float(result["metric_error"]))
        repeat = int(pkl_path.parent.name.split("_")[0])
        rows.append({
            "task_type": "regression" if subtype == "regression" else "classification",
            "classification_subtype": subtype, "metric": metric,
            "model": model_key, "key": name, "none_score": score, "repeat": repeat,
        })
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    group_cols = ["task_type", "classification_subtype", "metric", "model", "key"]
    full = frame.groupby(group_cols, as_index=False).agg(none_score=("none_score", "mean"))
    repeat0 = (frame[frame["repeat"] == 0].groupby(group_cols, as_index=False)
               .agg(none_score_repeat0=("none_score", "mean")))
    return full.merge(repeat0, on=group_cols, how="left")


def _add_norm_vs_none(frame: pd.DataFrame, none: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-key (dataset__target) best=1/median=0 normalized score (analyze_param_ablation.py's
    `_add_key_norm_score` pattern, reusing `analyze_prep_effects.py::_rank_and_norm`), but with
    the pool for each key widened to include the `none` baseline itself alongside every model's
    every swept variant -- not just the swept variants, as `_effects()`'s own `norm_score` pools
    (that one only needs to compare swept variants against each other, so it has no reason to
    include `none`). `_rank_flips`/`_method_vs_none` compare scores directly against `none`, so
    `none` must sit on the same normalized scale as everything else being compared, or the
    difference is meaningless.

    Fixes the raw-unit pooling bug documented in docs/studies.md (Analysis conventions)'s "Cross-dataset pooling..." bullet
    for this module's `_method_vs_none` (and, newly, its local `_rank_flips`): PLS's RMSE under
    `lvse` on two tiny datasets (`tg_ecoli_fermentation`, `microgel_synthesis`) explodes to
    O(1e13-1e16) -- see docs/studies.md (Study 2) #11 -- which, pooled as a raw delta,
    swung `mean_advantage_vs_none` for lvse/regression to ~-7.1e13. Normalizing first means that
    outlier clips to `_rank_and_norm`'s `max(norm, 0.0)` floor instead of contaminating the pool,
    exactly like `synthetic_organic_pigments_raw`'s EMSC RMSE outlier already does for
    `_effects()`'s own normalized delta.

    Returns (frame with a new `norm_score_vs_none` column, none with new `norm_none_score` and
    `norm_none_score_repeat0` columns) -- deliberately NOT named `norm_score`/`norm_none`, to
    avoid colliding with `_effects()`'s own (differently-pooled) `norm_score` column when a
    caller passes `effects` in as `frame`.
    """
    frame = frame.copy()
    none = none.copy()
    frame["norm_score_vs_none"] = np.nan
    none["norm_none_score"] = np.nan
    none["norm_none_score_repeat0"] = np.nan
    if frame.empty or none.empty:
        return frame, none
    none_by_key = {key: sub for key, sub in none.groupby("key")}
    for key, sub in frame.groupby("key"):
        higher_better = bool(sub["direction"].iloc[0] > 0)
        none_sub = none_by_key.get(key)
        none_vals: list[float] = []
        if none_sub is not None:
            none_vals = pd.concat(
                [none_sub["none_score"], none_sub["none_score_repeat0"]]
            ).dropna().tolist()
        pool = pd.concat([sub["score"], pd.Series(none_vals, dtype=float)], ignore_index=True)
        frame.loc[sub.index, "norm_score_vs_none"] = [
            _rank_and_norm(pool, value, higher_better)[1] for value in sub["score"]
        ]
        if none_sub is not None:
            none.loc[none_sub.index, "norm_none_score"] = [
                _rank_and_norm(pool, value, higher_better)[1] if pd.notna(value) else np.nan
                for value in none_sub["none_score"]
            ]
            none.loc[none_sub.index, "norm_none_score_repeat0"] = [
                _rank_and_norm(pool, value, higher_better)[1] if pd.notna(value) else np.nan
                for value in none_sub["none_score_repeat0"]
            ]
    return frame, none


def _rank_flips(scores: pd.DataFrame, none: pd.DataFrame) -> pd.DataFrame:
    """Same shape/semantics as analyze_param_ablation.py's _rank_flips; reimplemented
    locally only because that module's version is written against its own _none_scores
    return type, which this script's is a drop-in match for -- kept here so a future
    schema change in one doesn't silently break the other."""
    columns = ["knob_group", "task_type", "classification_subtype", "metric", "model",
               "min_advantage_vs_none", "max_advantage_vs_none", "rank_flip",
               "n_variants", "n_targets", "status"]
    if none.empty:
        base = scores[["knob_group", "task_type", "classification_subtype", "metric", "model"]].drop_duplicates()
        for col in columns[5:-1]:
            base[col] = np.nan
        base["status"] = "unavailable: none metrics missing"
        return base.reindex(columns=columns)
    scores, none = _add_norm_vs_none(scores, none)
    merged = scores.merge(none, on=["task_type", "classification_subtype", "metric", "model", "key"], how="inner")
    is_new = merged["knob_group"].isin(NEW_PROTOCOL_GROUPS)
    norm_none = merged["norm_none_score_repeat0"].where(is_new, merged["norm_none_score"])
    # Both sides are already on the same per-key normalized (best=1/median=0-floor) scale, with
    # higher always meaning better -- no further `direction` multiply needed (see
    # _add_norm_vs_none's docstring and `_effects()`'s own norm_score/default_norm_score delta,
    # which works the same way).
    merged["advantage"] = merged["norm_score_vs_none"] - norm_none
    per_variant = (merged.groupby(["knob_group", "task_type", "classification_subtype", "metric", "model", "variant"])
                   .agg(advantage=("advantage", "mean"), n_targets=("key", "nunique"))
                   .reset_index())
    rows = []
    group_cols = ["knob_group", "task_type", "classification_subtype", "metric", "model"]
    for keys, frame in per_variant.groupby(group_cols):
        low, high = frame["advantage"].min(), frame["advantage"].max()
        rows.append(dict(zip(group_cols, keys)) | {
            "min_advantage_vs_none": low, "max_advantage_vs_none": high,
            "rank_flip": bool(low < 0 < high), "n_variants": frame["variant"].nunique(),
            "n_targets": frame["n_targets"].max(), "status": "available"})
    return pd.DataFrame(rows, columns=columns)


AGG_UNITS = ("target", "dataset", "domain")
SCALES = {  # scale name -> per-cell gain column (variant minus default variant, same model/target)
    "native": "gain_native",         # change against the default in the native metric, gain > 0:
                                     # -log(RMSE ratio) or the balanced-accuracy difference (fraction)
    "s1_within": "gain_s1_within",   # Study 1 within-model pool, repeat 0 (Study 1's protocol; audit)
    "s1_global": "gain_s1_global",   # Study 1 global pool, repeat 0
    "knob": "delta",                 # existing within-knob scale (_effects), --repeats (default 0)
}
# The paper's primary measure is the change in the native metric: the
# best swept value is the one with the largest mean native gain over the default, targets weighted
# equally (the target mean of tab:study1_recipe_ranks).
SELECT_SCALE = "native"


def native_gain(score: pd.Series, reference: pd.Series, direction: pd.Series) -> pd.Series:
    """Gain of ``score`` over ``reference`` (same cell), higher = better: the balanced-accuracy
    difference where higher is better (direction 1), minus the log ratio where lower is (RMSE)."""
    return pd.Series(np.where(direction > 0, score - reference, -np.log(score / reference)), index=score.index)


class _UnitPoint:
    """Vectorised _point() over variants for dataset-clustered bootstrap draws.

    For dataset multiplicities c (a resample), the point estimate per variant is
    mean over groups G of  sum_d c_d A[v,d] / sum_d c_d B[v,d]  (d in G), which equals
    analyze_param_ablation._point() on analyze_prep_effects._dataset_cluster_resample()'s output:
      target : A = sum of per-key means, B = #keys, one group;
      dataset: A = per-dataset mean,     B = 1,     one group;
      domain : A = sum of cells,         B = #cells, groups = domains (NaN domain dropped)."""

    def __init__(self, frame: pd.DataFrame, col: str, unit: str, variants: list[str], datasets: list[str]):
        f = frame.dropna(subset=[col])
        v_idx = {v: i for i, v in enumerate(variants)}
        d_idx = {d: i for i, d in enumerate(datasets)}
        A = np.zeros((len(variants), len(datasets)))
        B = np.zeros_like(A)
        if unit == "target":
            per = f.groupby(["variant", "dataset", "key"])[col].mean().groupby(["variant", "dataset"]).agg(["sum", "size"])
        elif unit == "dataset":
            per = f.groupby(["variant", "dataset"])[col].mean().to_frame("sum").assign(size=1)
        else:
            f = f.dropna(subset=["domain"])
            per = f.groupby(["variant", "dataset"])[col].agg(["sum", "size"])
        for (v, d), row in per.iterrows():
            A[v_idx[v], d_idx[d]] = row["sum"]
            B[v_idx[v], d_idx[d]] = row["size"]
        if unit == "domain":
            dom = frame.drop_duplicates("dataset").set_index("dataset")["domain"].reindex(datasets)
            groups = sorted(dom.dropna().unique())
            G = np.zeros((len(datasets), len(groups)))
            for i, d in enumerate(datasets):
                if pd.notna(dom[d]):
                    G[i, groups.index(dom[d])] = 1.0
        else:
            G = np.ones((len(datasets), 1))
        self.A, self.B, self.G = A, B, G

    def __call__(self, counts: np.ndarray) -> np.ndarray:
        num = (self.A * counts) @ self.G
        den = (self.B * counts) @ self.G
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
        out = np.full(ratio.shape[0], np.nan)
        ok = ~np.all(np.isnan(ratio), axis=1)
        out[ok] = np.nanmean(ratio[ok], axis=1)
        return out


def _scope_best(frame: pd.DataFrame, unit: str, n_boot: int, seed_key: str, default_variant: str
                ) -> dict:
    """Best variant on SELECT_SCALE and its gain over the default on every scale, with
    dataset-clustered 95% CIs. Two CIs per scale:
      *_ci_lo/hi           re-select the best variant in every draw (the CI of "the gain from
                           picking the best swept value", like Study 1's fixed-best gain CI);
      *_sel_ci_lo/hi       the point-selected variant held fixed (CI includes 0 = the selected
                           value is not distinguishable from the default)."""
    variants = sorted(frame["variant"].unique())
    datasets = sorted(frame["dataset"].unique())
    pts = {s: _UnitPoint(frame, c, unit, variants, datasets) for s, c in SCALES.items()}
    ones = np.ones(len(datasets))
    point = {s: p(ones) for s, p in pts.items()}
    sel = point[SELECT_SCALE]
    if np.all(np.isnan(sel)):
        return {}
    best_i = int(np.nanargmax(sel))
    out = {"best_variant": variants[best_i], "default_variant": default_variant,
           "n_variants": len(variants)}
    for s in SCALES:
        out[f"gain_{s}"] = float(point[s][best_i])
        out[f"default_check_{s}"] = float(point[s][variants.index(default_variant)]) if default_variant in variants else np.nan
    # The best variant per scale on its own (for audit: does the knob scale pick the same value?)
    for s in ("knob", "s1_within", "s1_global"):
        if not np.all(np.isnan(point[s])):
            own = int(np.nanargmax(point[s]))
            out[f"best_variant_own_{s}"] = variants[own]
            out[f"gain_own_{s}"] = float(point[s][own])
    if n_boot > 0:
        rng = np.random.default_rng(binascii.crc32(seed_key.encode()))
        n_d = len(datasets)
        best_draw = {s: [] for s in SCALES}
        fixed_draw = {s: [] for s in SCALES}
        picks = []
        for _ in range(n_boot):
            counts = np.bincount(rng.integers(0, n_d, n_d), minlength=n_d).astype(float)
            draws = {s: p(counts) for s, p in pts.items()}
            if np.all(np.isnan(draws[SELECT_SCALE])):
                continue
            j = int(np.nanargmax(draws[SELECT_SCALE]))
            picks.append(j)
            for s in SCALES:
                best_draw[s].append(draws[s][j])
                fixed_draw[s].append(draws[s][best_i])
        for s in SCALES:
            out[f"gain_{s}_ci_lo"], out[f"gain_{s}_ci_hi"] = np.nanpercentile(best_draw[s], [2.5, 97.5])
            out[f"gain_{s}_sel_ci_lo"], out[f"gain_{s}_sel_ci_hi"] = np.nanpercentile(fixed_draw[s], [2.5, 97.5])
        out["selection_stability"] = float(np.mean(np.array(picks) == best_i)) if picks else np.nan
    return out


def _study1_reference(s1: pd.DataFrame, oracle: pd.DataFrame, models: list[str], keys: set[str],
                      task: str, recipe: str | None, unit: str) -> dict:
    """Study 1 magnitudes on the SAME models x targets as a Study 2 scope, same aggregation unit:
    the mapped recipe's own effect over none, Study 1's fixed-best recipe (oracle_vs_used.csv,
    selected on all 100 targets) over none, and the best-minus-none spread of the leading
    recipe on these cells -- what a tuning gain should be compared against."""
    sub = s1[(s1["task_type"] == task) & s1["model"].isin(models) & s1["key"].isin(keys)]
    if sub.empty:
        return {}
    none = sub[sub["recipe"] == "none"].set_index(["model", "key"])[["within_norm_score", "global_norm_score", "score"]]
    direction = 1.0 if bool(sub["higher_better"].iloc[0]) else -1.0

    def with_none(rows: pd.DataFrame) -> pd.DataFrame:
        rows = rows.join(none, on=["model", "key"], rsuffix="_none")
        return rows.assign(dw=rows["within_norm_score"] - rows["within_norm_score_none"],
                           dg=rows["global_norm_score"] - rows["global_norm_score_none"],
                           dn=native_gain(rows["score"], rows["score_none"], pd.Series(direction, index=rows.index)))

    def vs_none(rows: pd.DataFrame) -> tuple[float, float, float]:
        rows = with_none(rows)
        return tuple(_point(rows.assign(delta=rows[c]), unit) for c in ("dn", "dw", "dg"))

    out = {}
    if recipe is not None:
        (out["s1_recipe_vs_none_native"], out["s1_recipe_vs_none_within"],
         out["s1_recipe_vs_none_global"]) = vs_none(sub[sub["recipe"] == recipe])
    fb = oracle[(oracle["task_type"] == task)].set_index("model")["fixed_best_recipe"]
    fb_rows = sub[sub["recipe"] == sub["model"].map(fb)]
    (out["s1_fixed_best_vs_none_native"], out["s1_fixed_best_vs_none_within"],
     out["s1_fixed_best_vs_none_global"]) = vs_none(fb_rows)
    # Leading recipe on these cells (pooled over the scope's models, largest mean native gain over
    # none), minus none.
    gains = with_none(sub[sub["recipe"] != "none"])
    lead = gains.groupby("recipe").apply(lambda g: _point(g.assign(delta=g["dn"]), unit), include_groups=False).idxmax()
    out["s1_leading_recipe_here"] = lead
    (out["s1_leading_vs_none_native"], out["s1_leading_vs_none_within"],
     out["s1_leading_vs_none_global"]) = vs_none(sub[sub["recipe"] == lead])
    full = oracle[(oracle["task_type"] == task) & oracle["model"].isin(models)]
    out["s1_fixed_best_gain_within_full_corpus"] = float(full["gain_within_norm"].mean()) if not full.empty else np.nan
    return out


def _best_by_family(cells: pd.DataFrame, variants: pd.DataFrame, parameter_cols: list[str],
                    s1: pd.DataFrame, oracle: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    """Primary sweep summary: per knob group x task stratum x
    {overall, family, model} x aggregation unit -- default value, best swept value (largest native gain; was Study 1's
    within-model scale), its gain over the default on the Study 1 within-model, Study 1 global
    and within-knob scales with dataset-clustered CIs, how many best-variant cells beat Study
    1's best recipe (unclipped > 1), and the Study 1 reference magnitudes on the same cells."""
    params = variants.set_index("variant")
    rows = []
    for (group, task, metric), gsub in cells.groupby(["knob_group", "classification_subtype", "metric"]):
        default_variant = gsub.loc[gsub["is_default"], "variant"]
        if default_variant.empty:
            continue
        default_variant = default_variant.iloc[0]
        scopes = [("overall", "ALL", gsub)]
        scopes += [("family", f, s) for f, s in gsub.groupby("model_family")]
        scopes += [("model", m, s) for m, s in gsub.groupby("model")]
        for level, label, scoped in scopes:
            for unit in AGG_UNITS:
                if unit == "domain" and scoped["domain"].isna().all():
                    continue
                res = _scope_best(scoped, unit, n_boot,
                                  f"{group}|{task}|{level}|{label}|{unit}", default_variant)
                if not res:
                    continue
                best_cells = scoped[scoped["variant"] == res["best_variant"]]
                row = {"knob_group": group, "task_type": task, "metric": metric,
                       "study1_recipe": STUDY1_RECIPE_BY_GROUP.get(group, ""),
                       "aggregation_level": level, "model_family_or_model": label,
                       "aggregation_unit": unit,
                       "default_value": _json_params(params.loc[default_variant], parameter_cols),
                       "best_value": _json_params(params.loc[res["best_variant"]], parameter_cols),
                       "best_is_default": res["best_variant"] == default_variant,
                       **res,
                       "n_best_cells_beating_s1_best_within": int((best_cells["s1_within_raw"] > 1 + 1e-12).sum()),
                       "n_best_cells_beating_s1_best_global": int((best_cells["s1_global_raw"] > 1 + 1e-12).sum()),
                       "n_models": scoped["model"].nunique(), "n_datasets": scoped["dataset"].nunique(),
                       "n_targets": scoped["key"].nunique(), "n_cells_best": len(best_cells)}
                row.update(_study1_reference(s1, oracle, sorted(scoped["model"].unique()),
                                             set(scoped["key"]), task,
                                             STUDY1_RECIPE_BY_GROUP.get(group), unit))
                rows.append(row)
    return pd.DataFrame(rows)


def _within_table(pool: pd.DataFrame, higher_better: bool) -> pd.DataFrame:
    """Within-model norm + competition rank for a (model, key, recipe, score) table, exactly
    Study 1's _add_within_model_stats (pool = that model's recipes on that key)."""
    out = []
    for (model, key), sub in pool.groupby(["model", "key"], sort=False):
        series = sub.set_index("recipe")["score"]
        for recipe, value in series.items():
            rank, norm = _rank_and_norm(series, value, higher_better)
            out.append((model, key, recipe, rank, norm))
    return pd.DataFrame(out, columns=["model", "key", "recipe", "within_rank", "within_norm_score"])


def _global_table(pool: pd.DataFrame, higher_better: bool) -> pd.DataFrame:
    out = []
    for key, sub in pool.groupby("key", sort=False):
        series = sub.set_index(["model", "recipe"])["score"]
        for (model, recipe), value in series.items():
            out.append((model, key, recipe, _rank_and_norm(series, value, higher_better)[1]))
    return pd.DataFrame(out, columns=["model", "key", "recipe", "global_norm_score"])


def _native_recipe_order(pool: pd.DataFrame, keys_by_model: dict, higher_better: bool) -> pd.DataFrame:
    """Per model: recipes ordered by the median native gain over none across the model's targets
    (the order of the paper's change against none; none itself has gain 0), recipe name breaking
    ties. Column ``norm`` holds the median gain (kept name: read by the rank-flip table)."""
    out = []
    for m, keys in keys_by_model.items():
        w = pool[(pool["model"] == m) & pool["key"].isin(keys)].pivot_table(index="key", columns="recipe", values="score")
        if w.empty:
            continue
        g = (w.sub(w["none"], axis=0) if higher_better else -np.log(w.div(w["none"], axis=0))).median()
        agg = g.rename("norm").reset_index().assign(model=m).sort_values(["norm", "recipe"], ascending=[False, True], kind="stable")
        agg["position"] = np.arange(1, len(agg) + 1)
        out.append(agg)
    return pd.concat(out, ignore_index=True)


def _recipe_order(within: pd.DataFrame) -> pd.DataFrame:
    """Per model: recipes ordered by mean within-model norm (Study 1's fixed-best criterion),
    mean within-rank breaking ties, recipe name last."""
    agg = within.groupby(["model", "recipe"]).agg(norm=("within_norm_score", "mean"),
                                                   rank=("within_rank", "mean")).reset_index()
    agg = agg.sort_values(["model", "norm", "rank", "recipe"], ascending=[True, False, True, True], kind="stable")
    agg["position"] = agg.groupby("model").cumcount() + 1
    return agg


def _median_choice(cells: pd.DataFrame, group: str, task: str, level: str, default_variant: str) -> dict:
    """Best swept value per model family or model: the largest median native gain against the
    default over its (model, target) pairs, a tie going to the default -- the selection of
    tab:study2_best (sweep_best_median) (medians; the
    largest mean over targets of best_by_family.csv before)."""
    from sweep_best_median import pick_best
    sub = cells[(cells["knob_group"] == group) & (cells["classification_subtype"] == task)]
    out = {}
    for label, s in sub.groupby("model_family" if level == "family" else "model"):
        w = s.pivot_table(index=["model", "key"], columns="variant", values="gain_native")
        assert not w.isna().any().any(), f"{group} {task} {label}: swept values cover different pairs"
        variants = list(w.columns)
        out[label] = variants[pick_best(np.median(w.to_numpy(), axis=0), variants, default_variant)]
    return out


def _study1_rank_flips(s1: pd.DataFrame, r0: pd.DataFrame, best: pd.DataFrame,
                       cells: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Does replacing a Study 1 recipe's default parameters with the Study 2 best value change
    Study 1's conclusions? For each knob group with a Study 1 recipe R, task stratum and
    selection (per-family best, per-model best; chosen by _median_choice, the largest median native
    gain over the (model, target) pairs), on the overlap targets:
      s1      : Study 1 as published (restricted to these targets);
      default : R's scores replaced by Study 2's default-variant scores (repeat 0) -- a control
                that isolates run-to-run/protocol differences (different runs, bag folds) from
                tuning;
      tuned   : R's scores replaced by the best variant's scores (repeat 0).
    Every recipe's median native change against none is recomputed per model after the
    replacement, and recipes are reordered by it. The model's best recipe ("fixed_best_*"
    columns) is chosen by the median rule (``recipe_rule.median_rule``, as in Study 1) on the arm's
    raw scores. Reported per model: R's
    position among the 23 recipes, the model's best recipe, Spearman of the 23-recipe order
    (tuned vs default), and -- second table -- the model order under R on the global scale
    (15 Study 1 models; GPU models keep their Study 1 R scores)."""
    from scipy.stats import spearmanr
    recipe_rows, model_rows = [], []
    sel = best[(best["aggregation_unit"] == "target") & best["aggregation_level"].isin(["family", "model"])]
    for (group, task), gsel in sel.groupby(["knob_group", "task_type"]):
        recipe = STUDY1_RECIPE_BY_GROUP.get(group)
        if recipe is None:
            continue
        s1_task = s1[s1["task_type"] == task]
        if s1_task.empty:
            continue
        higher_better = bool(s1_task["higher_better"].iloc[0])
        g_r0 = r0[r0["knob_group"] == group]
        default_variant = gsel["default_variant"].iloc[0]
        for level, lsel in gsel.groupby("aggregation_level"):
            choice = _median_choice(cells, group, task, level, default_variant)
            models = sorted(g_r0["model"].unique())
            family_of = s1_task.drop_duplicates("model").set_index("model")["model_family"]
            pick = {m: choice.get(family_of.get(m) if level == "family" else m) for m in models}
            # Overlap keys: Study 1 keys of this stratum with both default and pick present.
            keys_by_model = {}
            for m in models:
                have = g_r0[g_r0["model"] == m]
                kd = set(have.loc[have["variant"] == default_variant, "key"])
                kt = set(have.loc[have["variant"] == pick[m], "key"]) if pick[m] else set()
                keys_by_model[m] = kd & kt & set(s1_task.loc[s1_task["model"] == m, "key"])
            keys = set().union(*keys_by_model.values()) if keys_by_model else set()
            if not keys:
                continue
            base = s1_task[s1_task["key"].isin(keys)][["model", "key", "recipe", "score"]]
            arms = {"s1": base}
            for arm, variant_of in (("default", {m: default_variant for m in models}), ("tuned", pick)):
                repl = []
                for m in models:
                    v = variant_of[m]
                    sub = g_r0[(g_r0["model"] == m) & (g_r0["variant"] == v) & g_r0["key"].isin(keys_by_model[m])]
                    repl.append(sub[["model", "key", "score_r0"]])
                repl = pd.concat(repl).set_index(["model", "key"])["score_r0"]
                arm_pool = base.copy()
                is_r = arm_pool["recipe"] == recipe
                idx = pd.MultiIndex.from_frame(arm_pool.loc[is_r, ["model", "key"]])
                new = repl.reindex(idx).to_numpy()
                old = arm_pool.loc[is_r, "score"].to_numpy()
                arm_pool.loc[is_r, "score"] = np.where(np.isnan(new), old, new)
                arms[arm] = arm_pool
            orders, globals_ = {}, {}
            for arm, pool in arms.items():
                orders[arm] = _native_recipe_order(pool[pool["model"].isin(models)], keys_by_model, higher_better)
                glob = _global_table(pool, higher_better)
                globals_[arm] = glob[glob["recipe"] == recipe].groupby("model")["global_norm_score"].mean()
            for m in models:
                if not keys_by_model[m]:
                    continue
                o = {arm: orders[arm][orders[arm]["model"] == m].set_index("recipe") for arm in arms}
                rho = spearmanr(o["default"]["position"], o["tuned"]["position"].reindex(o["default"].index)).statistic
                rho_s1 = spearmanr(o["s1"]["position"], o["tuned"]["position"].reindex(o["s1"].index)).statistic
                fb = {}
                for arm, pool in arms.items():
                    w = pool[(pool["model"] == m) & pool["key"].isin(keys_by_model[m])].pivot_table(
                        index="key", columns="recipe", values="score")
                    fb[arm] = median_rule_wide(w, higher_better)
                recipe_rows.append({
                    "knob_group": group, "task_type": task, "selection": level, "model": m,
                    "model_family": family_of.get(m), "study1_recipe": recipe,
                    "tuned_variant": pick[m], "default_variant": default_variant,
                    "tuned_is_default": pick[m] == default_variant,
                    "n_targets": len(keys_by_model[m]),
                    "position_s1": int(o["s1"].loc[recipe, "position"]),
                    "position_default_swap": int(o["default"].loc[recipe, "position"]),
                    "position_tuned": int(o["tuned"].loc[recipe, "position"]),
                    "position_change_tuned_vs_default": int(o["default"].loc[recipe, "position"] - o["tuned"].loc[recipe, "position"]),
                    "norm_s1": o["s1"].loc[recipe, "norm"], "norm_default_swap": o["default"].loc[recipe, "norm"],
                    "norm_tuned": o["tuned"].loc[recipe, "norm"],
                    "fixed_best_s1": fb["s1"], "fixed_best_default_swap": fb["default"], "fixed_best_tuned": fb["tuned"],
                    "fixed_best_changed_by_tuning": fb["tuned"] != fb["default"],
                    "fixed_best_becomes_tuned_recipe": fb["tuned"] == recipe and fb["default"] != recipe,
                    "spearman_order_tuned_vs_default": rho, "spearman_order_tuned_vs_s1": rho_s1,
                })
            for arm_a, arm_b in (("default", "tuned"), ("s1", "tuned")):
                a, b = globals_[arm_a], globals_[arm_b]
                common = a.index.intersection(b.index)
                if len(common) < 2:
                    continue
                pos_a = a[common].rank(ascending=False, method="min")
                pos_b = b[common].rank(ascending=False, method="min")
                model_rows.append({
                    "knob_group": group, "task_type": task, "selection": level, "study1_recipe": recipe,
                    "comparison": f"{arm_b}_vs_{arm_a}", "n_models": len(common), "n_targets": len(keys),
                    "spearman_model_order": spearmanr(pos_a, pos_b).statistic,
                    "top_model_before": a[common].idxmax(), "top_model_after": b[common].idxmax(),
                    "top_model_changed": a[common].idxmax() != b[common].idxmax(),
                    "max_abs_position_change": int((pos_a - pos_b).abs().max()),
                    "n_models_moved": int((pos_a != pos_b).sum()),
                })
    return pd.DataFrame(recipe_rows), pd.DataFrame(model_rows)


def _default_vs_study1(folds: pd.DataFrame, r0: pd.DataFrame, s1: pd.DataFrame,
                       s1_cells: pd.DataFrame, variants: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Protocol/split compatibility: each knob group's DEFAULT variant has the same
    configuration as its Study 1 recipe, so on identical splits it should reproduce that
    recipe's Study 1 score up to run-to-run differences (bag folds, RamanBench version).
    Per (group, model, target): Study 2 default (repeat 0) vs Study 1 recipe score, raw and on
    Study 1's within-model scale, plus a per-FOLD identity check (identical fold scores for a
    deterministic model with the same bagging -- KNN uses 1 bag child in both -- is direct
    evidence the folds are the same splits)."""
    rows = []
    for group, recipe in STUDY1_RECIPE_BY_GROUP.items():
        gv = variants[variants["knob_group"] == group]
        mask = _default_mask(gv, group)
        if mask.sum() != 1:
            continue
        dv = gv.loc[mask, "variant"].iloc[0]
        d = r0[r0["variant"] == dv]
        s = s1[s1["recipe"] == recipe][["model", "key", "score", "within_norm_score"]]
        m = d.merge(s, on=["model", "key"], how="inner")
        m["knob_group"], m["study1_recipe"], m["default_variant"] = group, recipe, dv
        rows.append(m)
    cell = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if cell.empty:
        return cell, cell
    sigs = _study1_split_signatures(s1_cells).rename(columns={"recipe": "study1_recipe"})
    cell = cell.merge(sigs, on=["model", "study1_recipe", "key"], how="left")
    cell["same_split"] = np.where((cell["split_sig"] == "") | cell["s1_split_sig"].fillna("").eq(""),
                                  np.nan, (cell["split_sig"] == cell["s1_split_sig"]).astype(float))
    cell["rel_diff"] = (cell["score_r0"] - cell["score"]).abs() / cell["score"].abs().clip(lower=1e-12)
    cell["identical"] = cell["rel_diff"] <= S1_TIE_RTOL
    cell["abs_diff_s1_within"] = (cell["s1_within"] - cell["within_norm_score"]).abs()
    cell["abs_diff_native"] = native_gain(cell["score_r0"], cell["score"], cell["direction"]).abs()
    # Per-fold identity.
    f2 = folds[(folds["repeat"] == 0)][["variant", "model", "key", "fold", "score", "n_bag_folds"]]
    f1 = s1_cells[["recipe", "model", "key", "fold", "score", "n_bag_folds"]].rename(
        columns={"score": "score_s1_fold", "n_bag_folds": "n_bag_folds_s1"})
    pairs = cell[["knob_group", "default_variant", "study1_recipe", "model", "key"]].drop_duplicates()
    ff = (pairs.merge(f2, left_on=["default_variant", "model", "key"], right_on=["variant", "model", "key"])
          .merge(f1, left_on=["study1_recipe", "model", "key", "fold"], right_on=["recipe", "model", "key", "fold"]))
    ff["fold_identical"] = ((ff["score"] - ff["score_s1_fold"]).abs()
                            <= S1_TIE_RTOL * ff["score_s1_fold"].abs().clip(lower=1e-12))
    ff["same_bagging"] = ff["n_bag_folds"] == ff["n_bag_folds_s1"]
    fold_summary = (ff.groupby(["knob_group", "model", "same_bagging"])
                    .agg(n_folds=("fold_identical", "size"), frac_fold_identical=("fold_identical", "mean"))
                    .reset_index())
    summary = (cell.groupby(["knob_group", "study1_recipe", "task_type", "model"])
               .agg(n_targets=("key", "nunique"), frac_identical=("identical", "mean"),
                    frac_same_split=("same_split", "mean"),
                    median_rel_diff=("rel_diff", "median"),
                    mean_abs_diff_s1_within=("abs_diff_s1_within", "mean"),
                    mean_abs_diff_native=("abs_diff_native", "mean"),
                    mean_signed_diff_s1_within=("s1_within", "mean"),
                    s1_within_study1=("within_norm_score", "mean"),
                    n_bag_folds_s2=("n_bag_folds_r0", lambda s: ";".join(sorted(set(";".join(s).split(";"))))))
               .reset_index())
    summary["mean_signed_diff_s1_within"] -= summary["s1_within_study1"]
    summary = summary.merge(
        fold_summary.groupby(["knob_group", "model"]).apply(
            lambda g: pd.Series({"n_folds_compared": g["n_folds"].sum(),
                                 "frac_fold_identical": np.average(g["frac_fold_identical"], weights=g["n_folds"]),
                                 "frac_fold_identical_same_bagging": (
                                     g.loc[g["same_bagging"], "frac_fold_identical"].mean()
                                     if g["same_bagging"].any() else np.nan)}), include_groups=False
        ).reset_index(), on=["knob_group", "model"], how="left")
    return cell, summary


def _none_bagfold_shift(backup_root: Path, s1: pd.DataFrame, s1_cells: pd.DataFrame,
                        dataset_metadata: dict) -> pd.DataFrame:
    """Shared `none` cells, repeat 0: the earlier copies (mostly 8 bag children, kept in
    results/kfold/v1/bagfold_old_backup_20261019) vs the current Study 1 files (3), same splits,
    placed on Study 1's within-model scale. Read-only; evidence for the bag-fold-count question."""
    from extract_kfold_fold_scores import extract_one, list_result_files
    files = [p for p in list_result_files(backup_root, {"none"}) if p.split("/")[2].startswith("0_")]
    old = pd.DataFrame([extract_one((str(backup_root), p)) for p in files])
    if old.empty:
        return old
    if "err" in old:
        failed = old["err"].notna()
        if failed.all():
            raise SystemExit(f"none of the {len(old)} backup result files loaded, e.g. {old['err'].iloc[0]} "
                             "(unpickling needs the RamanBench/AutoGluon environment the fits ran in)")
        old = old[~failed]
    old = old[old["framework"].isin(FRAMEWORK_TO_MODEL_KEY)].copy()
    old["model"] = old["framework"].map(FRAMEWORK_TO_MODEL_KEY)
    cur = s1_cells[(s1_cells["recipe"] == "none") & (s1_cells["repeat"] == 0)][
        ["model", "key", "fold", "score", "n_bag_folds", "n_train"]]
    old["fold"] = old["fold"].astype(int)
    m = old.merge(cur, on=["model", "key", "fold"], suffixes=("_old", "_cur"))
    # Same split only: equal training-set size per fold (a changed split or the large-dataset
    # subsampling would otherwise be counted as a bag-fold effect).
    m["same_split"] = m["num_samples"].astype(float) == m["n_train"].astype(float)
    m = m[m.groupby(["model", "key"])["same_split"].transform("all")]
    cells = (m.groupby(["model", "key"]).agg(score_old=("score_old", "mean"), score_cur=("score_cur", "mean"),
                                             n_folds=("fold", "size"),
                                             bag_old=("n_bag_folds_old", "max"), bag_cur=("n_bag_folds_cur", "max"))
             .reset_index())
    cells = cells[cells["n_folds"] == 3]
    meta = s1.drop_duplicates(["model", "key"]).set_index(["model", "key"])[["task_type", "higher_better", "within_norm_score"]]
    cells = cells.join(meta, on=["model", "key"]).dropna(subset=["task_type"])
    cells["direction"] = np.where(cells["higher_better"].astype(bool), 1.0, -1.0)
    cells = _place_on_study1(cells, s1, "score_old", "old")
    cells = _place_on_study1(cells, s1, "score_cur", "cur")
    cells["diff_s1_within"] = cells["old_within"] - cells["cur_within"]
    cells["rel_diff"] = (cells["score_old"] - cells["score_cur"]).abs() / cells["score_cur"].abs().clip(lower=1e-12)
    return cells


def _method_vs_none(effects: pd.DataFrame, none: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    """Does each preprocessing METHOD (knob_group), at its own default parameter value,
    meaningfully beat no-preprocessing at all. Distinct question from
    _effects()'s delta (does a swept parameter VALUE beat that method's own default): this
    compares the default-parameter score directly against the matched `none` baseline,
    paired per (model, target), with the same dataset-clustered bootstrap CI convention
    _aggregate() uses for the parameter-calibration deltas. Uses only data _load_scores()/
    _effects()/_none_scores() already produce for the rank-flip check above -- no new
    compute, purely a new aggregation of already-collected Study 2 results."""
    columns = ["knob_group", "task_type", "classification_subtype", "metric",
               "aggregation_unit", "mean_advantage_vs_none", "ci_lo", "ci_hi", "verdict",
               "n_models", "n_datasets", "n_targets"]
    if none.empty or effects.empty:
        return pd.DataFrame(columns=columns)
    # Pool for normalization is built from the FULL `effects` table (every model, every swept
    # variant, every knob group for a given key), not just the default-value rows below -- see
    # _add_norm_vs_none's docstring. This mirrors analyze_param_ablation.py::_add_key_norm_score's
    # own "pool across every model and parameter variant for that key" convention, just widened
    # to also include the `none` baseline itself.
    effects, none = _add_norm_vs_none(effects, none)
    default_only = effects[effects["is_default"]]
    merged = default_only.merge(
        none, on=["task_type", "classification_subtype", "metric", "model", "key"], how="inner")
    is_new = merged["knob_group"].isin(NEW_PROTOCOL_GROUPS)
    norm_none = merged["norm_none_score_repeat0"].where(is_new, merged["norm_none_score"])
    # Normalized-score difference, not a raw-unit delta -- see _add_norm_vs_none's docstring and
    # docs/studies.md (Analysis conventions)'s "Cross-dataset pooling..." bullet (this function is the one it names as not yet
    # converted; this is that conversion).
    merged["delta"] = merged["norm_score_vs_none"] - norm_none
    rows = []
    for (group, task, subtype, metric), frame in merged.groupby(
            ["knob_group", "task_type", "classification_subtype", "metric"]):
        frame = frame.dropna(subset=["delta"])
        if frame.empty:
            continue
        units = ["target", "dataset"] + (["domain"] if "domain" in frame and frame["domain"].notna().any() else [])
        for aggregation_unit in units:
            draws = []
            if n_boot > 0:
                seed = binascii.crc32((group + "|" + task + "|" + subtype + "|" + metric
                                       + "|" + aggregation_unit).encode())
                rng = np.random.default_rng(seed)
                for _ in range(n_boot):
                    draws.append(_point(_dataset_cluster_resample(frame, rng), aggregation_unit))
            lo, hi = (np.percentile(draws, [2.5, 97.5]) if draws else (np.nan, np.nan))
            verdict = "helps" if lo > 0 else ("hurts" if hi < 0 else "inconclusive")
            rows.append({
                "knob_group": group, "task_type": task, "classification_subtype": subtype,
                "metric": metric, "aggregation_unit": aggregation_unit,
                "mean_advantage_vs_none": _point(frame, aggregation_unit),
                "ci_lo": lo, "ci_hi": hi, "verdict": verdict,
                "n_models": frame["model"].nunique(), "n_datasets": frame["dataset"].nunique(),
                "n_targets": frame["key"].nunique(),
            })
    return pd.DataFrame(rows, columns=columns)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-root", default=str(REPO_ROOT / "results"))
    parser.add_argument("--data-root", default=None,
                        help="Defaults to <results-root>/kfold/v1/data.")
    parser.add_argument("--fold-scores", nargs="*", default=_default_fold_scores(),
                        help="Per-fold score CSV(s) from scripts/extract_kfold_fold_scores.py, used "
                             "INSTEAD of parsing local pickles (the complete sweep tree is not published).")
    parser.add_argument("--config-dir", default=str(REPO_ROOT / "configs" / "param_ablation"))
    parser.add_argument("--variant-prefix", default="paramabl_",
                        help="Prefix stripped from each config's output_dir to get its "
                             "results/kfold/v1/data '__recipe_<variant>' suffix.")
    parser.add_argument("--model-metadata", default=str(
        REPO_ROOT / "configs" / "models" / "model_metadata.json"))
    parser.add_argument("--dataset-metadata", default=str(
        REPO_ROOT / "configs" / "dataset_metadata.json"))
    parser.add_argument("--study1-dir", default=str(STUDY1_DIR),
                        help="Study 1 k-fold analysis output (within_cell_ranks.csv, cell_scores.csv, "
                             "oracle_vs_used.csv) defining the Study 1 scale.")
    parser.add_argument("--bagfold-backup-root", default=str(
        REPO_ROOT / "results" / "kfold" / "v1" / "bagfold_old_backup_20261019"),
                        help="Read-only: earlier none copies for the bag-fold shift check "
                             "(skipped if missing).")
    parser.add_argument("--train-sizes", nargs="*", default=[
        str(REPO_ROOT / "results" / "parameter_sweep" / "train_sizes.csv.gz"),
        str(REPO_ROOT / "results" / "parameter_sweep" / "train_sizes_subject_grouped.csv")],
                        help="CSV(s) with rel_path,num_samples (training rows per fold result) used as "
                             "the split-identity fingerprint where --fold-scores lacks num_samples.")
    parser.add_argument("--skip-audit", action="store_true",
                        help="Do not recompute/write the earlier audit outputs (aggregates, "
                             "verdict, rank_flips, method_vs_none); existing files in --out-dir are left "
                             "untouched. Their bootstrap is the slow part (hours) and their inputs are "
                             "unchanged by the Study 1-scale work. effects/coverage/protocol are still written.")
    parser.add_argument("--split-matched-only", action="store_true",
                        help="Sensitivity: keep only Study-1-scale cells whose repeat-0 folds have the "
                             "same training-set sizes as Study 1's cells for that model/target.")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--repeats", nargs="+", type=int, default=list(DEFAULT_REPEATS),
                        help="Outer CV repeats to analyse (default: %(default)s). Applied to every "
                             "fold result -- swept variants AND the shared none baseline -- right "
                             "after loading, before any aggregation. Repeat 0 only is the project-wide "
                             "setup: one 3-fold CV run, matching Study 1; "
                             "repeats 1-2 of the first seven groups exist but are not used.")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--exclude-datasets", nargs="*", default=DEFAULT_EXCLUDED_DATASETS,
                        help="Dataset ids dropped from scores/none-scores before any aggregation "
                             "(default: %(default)s -- see DEFAULT_EXCLUDED_DATASETS comment). "
                             "Pass --exclude-datasets with no values to disable.")
    args = parser.parse_args()

    results_root = Path(args.results_root)
    data_root = Path(args.data_root) if args.data_root else results_root / "kfold" / "v1" / "data"
    out_dir = Path(args.out_dir) if args.out_dir else results_root / "parameter_sweep" / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.fold_scores and not data_root.is_dir():
        raise SystemExit(f"No such k-fold data root: {data_root}")

    variants = _variants(Path(args.config_dir), args.variant_prefix)
    if variants.empty:
        raise SystemExit(f"No parameter variants found in {args.config_dir}")

    dataset_metadata = json.loads(Path(args.dataset_metadata).read_text())
    train_sizes = {}
    for path in args.train_sizes:
        if Path(path).is_file():
            ts = pd.read_csv(path)
            train_sizes.update(zip(ts["rel_path"], ts["num_samples"]))
        else:
            print(f"WARNING: --train-sizes file {path} missing; split checks limited")
    folds = _load_fold_table(data_root, variants, dataset_metadata,
                             [Path(p) for p in args.fold_scores], args.workers, train_sizes)
    folds = _filter_repeats(folds, args.repeats)
    if args.exclude_datasets:
        dropped = int(folds["dataset"].isin(args.exclude_datasets).sum())
        folds = folds[~folds["dataset"].isin(args.exclude_datasets)].reset_index(drop=True)
        print(f"Excluded {dropped} fold result(s) from dataset(s) {args.exclude_datasets}.")
    scores = _scores_from_folds(folds, variants)
    if scores.empty:
        raise SystemExit(f"No k-fold results found for any known variant")
    print(f"Loaded {len(scores)} (model, recipe, target) cells from "
          f"{int(scores['n_seeds'].sum())} individual repeat/fold result files.")

    effects, parameter_cols = _effects(scores, variants)
    if effects.empty:
        raise SystemExit("No knob groups had both a recognized default and matching score data")

    model_metadata = json.loads(Path(args.model_metadata).read_text())
    family_of = {model: info["family"] for model, info in model_metadata.items()}
    domain_of = {dataset: info["domain"] for dataset, info in dataset_metadata.items()}
    effects["model_family"] = effects["model"].map(family_of).fillna("Unknown")
    effects["domain"] = effects["dataset"].map(domain_of)
    missing_domains = effects.loc[effects["domain"].isna(), "dataset"].unique()
    if len(missing_domains):
        print("Domain metadata missing for %d dataset(s); those cells are omitted only from "
              "domain-weighted aggregates: %s" %
              (len(missing_domains), ", ".join(map(str, sorted(missing_domains)))))

    # ---- audit outputs (earlier framing, kept unchanged) ----
    if not args.skip_audit:
        aggregates = _aggregate(effects, parameter_cols, args.bootstrap)
        verdicts = _verdicts(aggregates, parameter_cols)
        none_scores = _none_from_folds(folds)
        flips = _rank_flips(scores, none_scores)
        method_vs_none = _method_vs_none(effects, none_scores, args.bootstrap)
    coverage = (effects.groupby(["knob_group", "task_type", "classification_subtype", "metric", "variant"],
                                as_index=False)
                .agg(n_models=("model", "nunique"), n_targets=("key", "nunique"),
                     n_datasets=("dataset", "nunique"), n_cells=("delta", "count"),
                     min_seeds=("n_seeds", "min"), max_seeds=("n_seeds", "max")))
    protocol = (folds.assign(knob_group=folds["knob_group"].fillna("none"))
                .groupby(["knob_group", "model", "n_bag_folds", "time_limit"], dropna=False)
                .agg(n_folds=("score", "size"), n_repeats=("repeat", "nunique"),
                     n_targets=("key", "nunique")).reset_index())
    # Which outer repeats this run analysed (--repeats); n_repeats above counts those present.
    protocol["repeats_used"] = ";".join(str(r) for r in sorted(set(args.repeats)))

    effects.to_csv(out_dir / "kfold_param_ablation_effects.csv", index=False)
    if not args.skip_audit:
        aggregates.to_csv(out_dir / "kfold_param_ablation_aggregates.csv", index=False)
        verdicts.to_csv(out_dir / "kfold_param_ablation_verdict.csv", index=False)
        flips.to_csv(out_dir / "kfold_param_ablation_rank_flips.csv", index=False)
        method_vs_none.to_csv(out_dir / "kfold_param_ablation_method_vs_none.csv", index=False)
    coverage.to_csv(out_dir / "kfold_param_ablation_coverage.csv", index=False)
    protocol.to_csv(out_dir / "kfold_param_ablation_protocol.csv", index=False)

    # ---- Study 1 scale (primary) ----
    study1_dir = Path(args.study1_dir)
    s1 = pd.read_csv(study1_dir / "within_cell_ranks.csv")
    s1_cells_path = study1_dir / "cell_scores.csv"   # in the published tree: the fold scores next to the analysis
    s1_cells = pd.read_csv(s1_cells_path if s1_cells_path.is_file() else study1_dir.parent / "fold_scores.csv.gz",
                           low_memory=False)
    s1_cells["n_train"] = s1_cells["rel_path"].map(train_sizes)
    oracle = pd.read_csv(study1_dir / "oracle_vs_used.csv")
    r0 = _repeat0_scores(folds[folds["variant"] != "none"])
    r0 = _place_on_study1(r0, s1, "score_r0", "s1")
    default_of = {}
    for group, gv in variants.groupby("knob_group"):
        mask = _default_mask(gv, group)
        if mask.sum() == 1:
            default_of[group] = gv.loc[mask, "variant"].iloc[0]
    r0["is_default"] = r0["variant"] == r0["knob_group"].map(default_of)
    base = (r0[r0["is_default"]][["knob_group", "model", "key", "s1_within", "s1_global", "score_r0"]]
            .rename(columns={"s1_within": "default_s1_within", "s1_global": "default_s1_global",
                             "score_r0": "default_score_r0"}))
    cells = r0.merge(base, on=["knob_group", "model", "key"], how="inner")
    cells["gain_native"] = native_gain(cells["score_r0"], cells["default_score_r0"], cells["direction"])
    cells["gain_s1_within"] = cells["s1_within"] - cells["default_s1_within"]
    cells["gain_s1_global"] = cells["s1_global"] - cells["default_s1_global"]
    cells = cells.merge(effects[["variant", "model", "key", "delta"]], on=["variant", "model", "key"], how="left")
    cells["model_family"] = cells["model"].map(family_of).fillna("Unknown")
    cells["domain"] = cells["dataset"].map(domain_of)
    # Split flag: Study 2 cell's per-fold training sizes vs the signature most of Study 1's
    # recipes have for this (model, target) -- see default_vs_study1.csv for the exact check.
    sigs = _study1_split_signatures(s1_cells)
    modal = (sigs[sigs["s1_split_sig"] != ""].groupby(["model", "key"])["s1_split_sig"]
             .agg(lambda x: x.value_counts().index[0]).rename("s1_modal_split_sig").reset_index())
    cells = cells.merge(modal, on=["model", "key"], how="left")
    cells["split_matches_study1"] = np.where(
        (cells["split_sig"] == "") | cells["s1_modal_split_sig"].isna(), np.nan,
        (cells["split_sig"] == cells["s1_modal_split_sig"]).astype(float))
    in_s1 = cells["s1_within"].notna()
    print(f"Study 1 scale: {int(in_s1.sum())} of {len(cells)} repeat-0 cells fall on Study 1 "
          f"(model, target) pools ({cells.loc[in_s1, 'key'].nunique()} targets); "
          f"outside Study 1's scope: {sorted(cells.loc[~in_s1, 'key'].unique())}")
    cells = cells[in_s1].reset_index(drop=True)
    print("Split match vs Study 1 (by knob group, share of cells):")
    print(cells.groupby("knob_group")["split_matches_study1"].mean().round(3).to_string())
    if args.split_matched_only:
        before = len(cells)
        # A variant and its default must both survive, or the gain is undefined: drop whole
        # (group, model, key) blocks containing any off-split cell.
        ok = cells.groupby(["knob_group", "model", "key"])["split_matches_study1"].transform(lambda x: (x == 1).all())
        cells = cells[ok].reset_index(drop=True)
        r0 = r0.merge(cells[["variant", "model", "key"]].drop_duplicates(), on=["variant", "model", "key"])
        print(f"--split-matched-only: kept {len(cells)} of {before} cells")
    cells.to_csv(out_dir / "kfold_param_ablation_study1_scale_cells.csv", index=False)

    best = _best_by_family(cells, variants, parameter_cols, s1, oracle, args.bootstrap)
    best.to_csv(out_dir / "kfold_param_ablation_best_by_family.csv", index=False)
    recipe_flips, model_flips = _study1_rank_flips(s1, r0[r0["s1_within"].notna()], best, cells)
    recipe_flips.to_csv(out_dir / "kfold_param_ablation_study1_rank_flips.csv", index=False)
    model_flips.to_csv(out_dir / "kfold_param_ablation_study1_model_order.csv", index=False)
    agree_cells, agree = _default_vs_study1(folds, r0, s1, s1_cells, variants)
    agree_cells.to_csv(out_dir / "kfold_param_ablation_default_vs_study1_cells.csv", index=False)
    agree.to_csv(out_dir / "kfold_param_ablation_default_vs_study1.csv", index=False)
    backup = Path(args.bagfold_backup_root)
    shift = _none_bagfold_shift(backup, s1, s1_cells, dataset_metadata) if backup.is_dir() else pd.DataFrame()
    if shift.empty:
        # The old 8-bag-fold results.pkl files are only on the cluster; without them the published
        # kfold_param_ablation_none_bagfold_shift.csv is kept rather than replaced by an empty file.
        print(f"Bag-fold shift skipped: no old none results under {backup}")
    else:
        shift.to_csv(out_dir / "kfold_param_ablation_none_bagfold_shift.csv", index=False)

    # ---- summary text ----
    lines = [
        "Study 2: were Study 1's fixed preprocessing parameters a reasonable "
        "choice, and would tuning them change Study 1's conclusions? No move/flat decision rule.",
        "PRIMARY: kfold_param_ablation_best_by_family.csv (best swept value per knob group x task "
        "type x family/model, gain over the default on Study 1's normalised scale, dataset-clustered "
        "CIs) and kfold_param_ablation_study1_rank_flips.csv (headline robustness: does the tuned "
        "recipe move among Study 1's 23 recipes / change the fixed-best). Audit only: verdict.csv, "
        "aggregates.csv, rank_flips.csv (old within-knob framing).",
        "Study 1 scale = variant score (repeat 0, folds 0-2) normalised against Study 1's fixed "
        "23-recipe pool for that model/target (within) or all Study 1 cells for that target "
        "(global); best=1, median=0, clipped to [0,1].",
        f"Outer CV repeats analysed (--repeats): {sorted(set(args.repeats))} -- applied to every "
        "fold result (variants and the none baseline) before aggregation, so the within-knob "
        "scale (effects/delta) uses the same repeats as the Study 1 scale"
        + (" (--skip-audit: aggregates/verdict/rank_flips/method_vs_none were NOT rewritten by "
           "this run; check their provenance before use)." if args.skip_audit
           else ", as do the audit outputs (aggregates/verdict/rank_flips/method_vs_none)."), ""]
    if not shift.empty:
        lines.append(
            "Bag-fold shift on shared none cells (repeat 0, old mostly-8 vs current 3 bag children, "
            f"{len(shift)} model x target cells): mean |delta| on Study 1 within-model scale "
            f"{shift['diff_s1_within'].abs().mean():.4f}, mean signed {shift['diff_s1_within'].mean():+.4f}, "
            f"median relative raw difference {shift['rel_diff'].median():.2e}.")
    if not agree.empty:
        lines.append(
            "Default variant vs its Study 1 recipe (repeat 0, same configuration): "
            f"cells identical (rtol 1e-6) {agree_cells['identical'].mean():.1%}; mean |delta| on Study 1 "
            f"within scale {agree_cells['abs_diff_s1_within'].mean():.4f} (see default_vs_study1.csv).")
    lines.append("")
    head = best[(best["aggregation_level"].isin(["overall", "family"])) & (best["aggregation_unit"] == "target")]
    for r in head.sort_values(["task_type", "knob_group", "aggregation_level"]).itertuples():
        lines.append(
            f"[{r.task_type}] {r.knob_group} ({r.aggregation_level}={r.model_family_or_model}): "
            f"default {r.default_value} -> best {r.best_value}; gain S1-within "
            f"{r.gain_s1_within:.3f} [{getattr(r, 'gain_s1_within_ci_lo', np.nan):.3f}, "
            f"{getattr(r, 'gain_s1_within_ci_hi', np.nan):.3f}], S1-global {r.gain_s1_global:.3f}, "
            f"knob {r.gain_knob:.3f}; Study 1 recipe-vs-none {getattr(r, 's1_recipe_vs_none_within', np.nan):.3f}, "
            f"fixed-best-vs-none {r.s1_fixed_best_vs_none_within:.3f}")
    if not recipe_flips.empty:
        lines.append("")
        for (sel, task), sub in recipe_flips.groupby(["selection", "task_type"]):
            lines.append(
                f"Rank flips [{sel}-best, {task}]: {len(sub)} (group, model) cases; recipe position "
                f"changed by tuning in {int((sub['position_change_tuned_vs_default'] != 0).sum())}, "
                f"fixed-best changed in {int(sub['fixed_best_changed_by_tuning'].sum())}, "
                f"median Spearman (23-recipe order, tuned vs default swap) "
                f"{sub['spearman_order_tuned_vs_default'].median():.3f}.")
    (out_dir / "kfold_param_ablation_summary.txt").write_text("\n".join(lines) + "\n")
    print("Wrote %d effects, %d best-by-family rows, %d Study-1 rank-flip rows to %s%s" %
          (len(effects), len(best), len(recipe_flips), out_dir,
           " (audit outputs skipped)" if args.skip_audit else ""))


if __name__ == "__main__":
    main()
