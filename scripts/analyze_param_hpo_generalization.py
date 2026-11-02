#!/usr/bin/env python
"""Study 8: does per-dataset preprocessing-parameter selection on a held-out validation
split actually generalize, or does it over-tune -- especially on small datasets?

Study 2 (scripts/analyze_kfold_param_ablation.py) asks whether RamanBench's FIXED
preprocessing defaults sit in a flat/robust region of the response surface. It never
actually performs per-dataset selection. This script asks the complementary, practical
question: if a user DID pick the empirically-best swept value per (dataset, target, model)
using validation data, would that selection generalize to a genuinely held-out test fold,
or would it just fit validation noise -- and does the answer depend on dataset size?

Design: nested nothing-wasted reuse of Study 2's own k-fold data, no new cluster compute.
Study 2 already fits every swept variant on the same repeated 3x3 (repeat, fold) grid per
(knob_group, model, dataset, target). For each cell with COMPLETE coverage (every variant
in the knob group present for the same (repeat, fold) pairs -- 3 with the default repeat-0-only
setting, 9 for the original groups with --repeats 0 1 2), and for each fold held out
in turn:
  - "validation" = the mean score per variant over the OTHER folds of the SAME repeat (2 of 3)
    -> pick the variant with the best validation score (the "HPO selection" a practitioner
    would make);
  - "test" = that selected variant's score on the held-out fold (never used for selection);
  - compare against the FIXED DEFAULT's score on the same held-out fold.
Held-out comparisons are averaged over the folds of each repeat, then over repeats, giving
one (HPO score, default score) pair per cell. Validation is restricted to the same repeat
because every repeat partitions the same samples: in a different repeat the held-out fold's
test samples are test samples again, so selecting on other repeats' folds (the pre-2026-10-21
"other 8 of 9" design, backed up in results/analysis/param_hpo_generalization_pre_leakfix_20261021)
let the selection see the evaluation samples.

Repeat 0 only (2026-10-21, user decision for all studies): by default (--repeats, default [0])
only the first outer CV repeat is used, so every cell is a single 3-fold CV run, matching Study 1:
validation = the other two folds of repeat 0, n_repeats_used = 1 and n_folds_used = 3 everywhere.
The first seven knob groups' repeats 1-2 exist on disk but are not used (pre-change outputs:
results/analysis/param_hpo_generalization_pre_rep0_20261021). With repeat 0 only, the held-out
means are on exactly the splits Study 1's pool was scored on, so delta_s1_* is a same-split
placement, not just a scale reference.

Reuses Study 2's own metric-policy/loading helpers (analyze_kfold_param_ablation) and
Study 1's dataset-clustered bootstrap aggregation code (analyze_param_ablation /
analyze_prep_effects) rather than re-implementing them.

Scoped to one knob group at a time (matching how Study 2 was actually swept), not joint
multi-knob HPO -- this keeps the study analysis-only with zero new cluster compute; a joint
version would need a real new combinatorial sweep.

`delta` is normalized RamanBench/TabRepo-style (analyze_prep_effects.py's _rank_and_norm):
per (knob_group, model, key), the best variant in that knob group's pool -> 1, the median ->
0, clipped to [0, 1], degenerate pool -> 0; the held-out-fold MEAN of each arm is normalised
(fixed 2026-10-21, see `delta_legacy_perfold`). `delta_s1_within`/`delta_s1_global` place the
same two held-out means on Study 1's normalised scale (analyze_kfold_param_ablation's Study 1
scale). This makes deltas comparable across datasets regardless of
each dataset's raw metric scale (RMSE units differ wildly across regression targets) --
`delta_raw`/`hpo_score`/`default_score` are kept alongside for transparency, but `delta` is
the headline, unit-free number.

Standalone:
    python scripts/analyze_param_hpo_generalization.py --results-root results
"""

from __future__ import annotations

import argparse
import binascii
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from analyze_kfold_param_ablation import (  # noqa: E402
    CANONICAL_FOLD_SCORES, DEFAULT_REPEATS, STUDY1_DIR, _check_n_classes, _filter_repeats,
    _iter_result_files, _load_fold_table, _load_one, _metric_policy_from_result, _native_score,
    _place_on_study1,
)
from analyze_param_ablation import _default_mask, _no_unique_default, _point, _variants  # noqa: E402
from analyze_prep_effects import _dataset_cluster_resample  # noqa: E402

N_EXPECTED_FOLDS = 3  # fallback only: repeat 0 x 3 splits (default --repeats [0]); 9 = 3x3 with all repeats
# crr/gcu/lvse were run at n_repeats=1 (3 folds; analyze_kfold_param_ablation.NEW_PROTOCOL_GROUPS).
# Their cells used to be skipped silently by the 9-fold requirement; since 2026-10-21 each group's
# expected fold count is its own design (the number of distinct repeat/fold pairs in the group),
# so they enter with 3-fold leave-one-out selection (validation = the other 2 folds) and are
# reported with n_folds_used = 3.

# Study 8's scope (fixed 2026-10-21): the ten primary knob groups Study 2 reports. The four
# *_isolated groups (airpls/arpls/derivative/wavelet without the SNV/baseline ride-along) were
# only run on one multiclass dataset (36 cells), are never described in the paper, and used to
# enter the multiclass headline silently; they are now opt-in via --include-isolated-groups
# (pre-fix outputs: results/analysis/param_hpo_generalization_pre_isolatedfix_20261021).
PRIMARY_KNOB_GROUPS = {"sg", "asls", "derivative", "airpls", "arpls", "emsc", "wavelet",
                       "crr", "gcu", "lvse"}


def _load_per_fold_scores(data_root: Path, variants: pd.DataFrame, dataset_metadata: dict,
                          repeats=DEFAULT_REPEATS) -> pd.DataFrame:
    """One row per (knob_group, variant, model, key, repeat, fold) -- the finer granularity
    Study 2's own _load_scores collapses away by averaging seeds immediately. Needed here
    because the nested selection must hold out one (repeat, fold) at a time."""
    rows = []
    for row in variants.to_dict("records"):
        variant = row["variant"]
        for model_key, pkl_path in _iter_result_files(data_root, variant):
            # Path layout: .../<dataset>__<target_idx>/<repeat>_<fold>/results.pkl
            if int(pkl_path.parent.name.split("_", 1)[0]) not in set(repeats):
                continue  # --repeats filter, applied before the pickle is even opened
            result = _load_one(pkl_path)
            name = result["task_metadata"]["name"]
            if "__" not in name:
                raise ValueError(f"Unexpected task name {name!r} in {pkl_path}")
            dataset = name.rsplit("__", 1)[0]
            subtype, metric, direction = _metric_policy_from_result(result["problem_type"])
            _check_n_classes(dataset, subtype, dataset_metadata)
            score = _native_score(metric, float(result["metric_error"]))
            # Path layout: .../<dataset>__<target_idx>/<repeat>_<fold>/results.pkl
            repeat_fold = pkl_path.parent.name
            rows.append({
                "knob_group": row["knob_group"], "variant": variant, "model": model_key,
                "key": name, "dataset": dataset, "repeat_fold": repeat_fold,
                "task_type": "regression" if subtype == "regression" else "classification",
                "classification_subtype": subtype, "metric": metric, "direction": direction,
                # oriented so higher is always better, matching Study 2's `delta` convention
                "oriented_score": direction * score,
            })
    return pd.DataFrame(rows)


def _simulate_selection(per_fold: pd.DataFrame, variants: pd.DataFrame) -> pd.DataFrame:
    """For each (knob_group, model, key) cell with complete, identical fold coverage across
    every variant in its knob group, run the leave-one-fold-out selection described in the
    module docstring. Returns one row per cell: hpo_score, default_score, delta (oriented,
    higher = better), n_folds_used, n_variants_available."""
    out_rows = []
    for knob_group, group_variants in variants.groupby("knob_group"):
        group_all = per_fold[per_fold["knob_group"] == knob_group]
        n_expected = int(group_all["repeat_fold"].nunique()) if not group_all.empty else N_EXPECTED_FOLDS
        mask = _default_mask(group_variants, knob_group)
        if mask.sum() != 1:
            _no_unique_default(knob_group, group_variants, mask)
            continue
        default_variant = group_variants.loc[mask, "variant"].iloc[0]
        group = per_fold[per_fold["knob_group"] == knob_group]
        if group.empty or default_variant not in set(group["variant"]):
            continue
        n_variants_total = group_variants["variant"].nunique()

        for (model, key), cell in group.groupby(["model", "key"]):
            variant_folds = cell.groupby("variant")["repeat_fold"].apply(set)
            if default_variant not in variant_folds.index:
                continue
            # Only compare selection against variants sharing the FULL fold set used for
            # scoring, so "validation" and "test" folds are always the same ones across variants
            # -- a partially-completed variant (e.g. tree ensembles mid-retry) would otherwise
            # bias which fold looks best purely from having fewer observations.
            common_folds = set.intersection(*variant_folds.values) if len(variant_folds) else set()
            if len(common_folds) < n_expected:
                continue  # incomplete coverage for this cell right now -- skip, don't guess
            usable_variants = [v for v, folds in variant_folds.items() if common_folds <= folds]
            if len(usable_variants) < 2:
                continue  # need at least the default + one alternative to "select" anything

            pivot = (cell[cell["variant"].isin(usable_variants) & cell["repeat_fold"].isin(common_folds)]
                     .pivot_table(index="repeat_fold", columns="variant", values="oriented_score"))
            pivot = pivot.dropna()  # only folds where every usable variant actually has a score
            if len(pivot) < n_expected or default_variant not in pivot.columns:
                continue

            # Fixed 2026-10-21 (selection leak): validation = the OTHER folds of the SAME repeat
            # only. Each repeat is a full partition of the samples, so with 3 repeats x 3 folds the
            # held-out fold's test samples are test samples in some fold of every other repeat;
            # the previous "other 8 of 9" validation therefore scored the selection on the very
            # samples it is evaluated on. Per-fold results are averaged within each repeat first,
            # then across repeats (equal weight per repeat). Single-repeat groups (crr/gcu/lvse)
            # are unchanged: validation was already the other 2 folds of their only repeat.
            repeat_of = pd.Series([str(rf).split("_", 1)[0] for rf in pivot.index], index=pivot.index)
            if (repeat_of.value_counts() < 2).any():
                continue  # a repeat with a single fold leaves nothing to select on
            hpo_scores, default_scores, selected_list = [], [], []
            hpo_by_repeat, default_by_repeat = [], []
            for _rep, rep_folds in repeat_of.groupby(repeat_of):
                rep_pivot = pivot.loc[rep_folds.index]
                rep_hpo, rep_default = [], []
                for held_out in rep_pivot.index:
                    val_mean = rep_pivot.drop(index=held_out).mean(axis=0)
                    selected = val_mean.idxmax()  # oriented_score: higher always better
                    selected_list.append(selected)
                    rep_hpo.append(pivot.loc[held_out, selected])
                    rep_default.append(pivot.loc[held_out, default_variant])
                hpo_scores.extend(rep_hpo)
                default_scores.extend(rep_default)
                hpo_by_repeat.append(float(np.mean(rep_hpo)))
                default_by_repeat.append(float(np.mean(rep_default)))
            hpo_mean = float(np.mean(hpo_by_repeat))
            default_mean = float(np.mean(default_by_repeat))

            # RamanBench/TabRepo-style normalization (analyze_prep_effects.py's _rank_and_norm):
            # best variant in the pool -> 1, median -> 0, clipped at 0. The pool is each
            # variant's own mean oriented_score across the common folds -- the same "one
            # score per (model, recipe, key)" pool analyze_prep_effects.py normalizes against
            # -- computed once per cell so the scale is stable across the leave-one-fold-out
            # loop, not re-derived per held-out fold (which would leak fold-specific noise into
            # the normalization scale itself).
            variant_pool = pivot[usable_variants].mean(axis=0)
            pool_med, pool_best = variant_pool.median(), variant_pool.max()
            pool_denom = pool_best - pool_med

            def _norm_legacy(raw: float) -> float:
                if pool_denom <= 1e-9:
                    return 1.0
                return max((raw - pool_med) / pool_denom, 0.0)

            def _norm(raw: float) -> float:
                # RamanBench convention (analyze_prep_effects._rank_and_norm): clipped to [0, 1],
                # degenerate pool -> 0.
                if pool_denom <= 1e-9:
                    return 0.0
                return min(max((raw - pool_med) / pool_denom, 0.0), 1.0)

            # Fixed 2026-10-21: the held-out MEAN is normalised (one value per arm, like every
            # other normalised score in this project), not each held-out fold. The legacy
            # per-fold version (kept as delta_legacy_perfold for audit) was unbounded above --
            # a single fold scored against a pool of 9-fold means lands far outside [0, 1]
            # (per-cell values up to ~3e7, deltas -67..+100 on the complete data) -- and scored a
            # degenerate pool as 1, so its pooled means were not on a normalised scale.
            hpo_legacy = [_norm_legacy(v) for v in hpo_scores]
            default_legacy = [_norm_legacy(v) for v in default_scores]
            hpo_norm = _norm(hpo_mean)
            default_norm = _norm(default_mean)

            meta = cell.iloc[0]
            out_rows.append({
                "knob_group": knob_group, "model": model, "key": key, "dataset": meta["dataset"],
                "task_type": meta["task_type"], "classification_subtype": meta["classification_subtype"],
                "metric": meta["metric"], "direction": float(meta["direction"]),
                "hpo_score": hpo_mean, "default_score": default_mean,
                "delta_raw": hpo_mean - default_mean,
                "hpo_score_norm": hpo_norm, "default_score_norm": default_norm,
                "delta": hpo_norm - default_norm,
                "delta_legacy_perfold": float(np.mean(hpo_legacy) - np.mean(default_legacy)),
                "selected_variants": ";".join(sorted(set(selected_list))),
                "frac_folds_selecting_default": float(np.mean([v == default_variant for v in selected_list])),
                "pool_median": float(pool_med), "pool_best": float(pool_best),
                "n_folds_used": len(pivot), "n_repeats_used": int(repeat_of.nunique()),
                "n_variants_available": len(usable_variants),
                "n_variants_total": n_variants_total,
            })
    return pd.DataFrame(out_rows)


def _size_bucket(n_samples: float, edges: tuple[float, float]) -> str:
    lo, hi = edges
    if n_samples < lo:
        return "small"
    if n_samples < hi:
        return "medium"
    return "large"


def _bootstrap_ci(frame: pd.DataFrame, aggregation_unit: str, n_boot: int, seed_key: str) -> tuple[float, float, float]:
    point = _point(frame, aggregation_unit)
    if n_boot <= 0 or frame.empty:
        return point, np.nan, np.nan
    seed = binascii.crc32(seed_key.encode())
    rng = np.random.default_rng(seed)
    draws = [_point(_dataset_cluster_resample(frame, rng), aggregation_unit) for _ in range(n_boot)]
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return point, float(lo), float(hi)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-root", default=str(REPO_ROOT / "results"))
    parser.add_argument("--data-root", default=None, help="Defaults to <results-root>/kfold/v1/data.")
    parser.add_argument("--config-dir", default=str(REPO_ROOT / "configs" / "param_ablation"))
    parser.add_argument("--variant-prefix", default="paramabl_")
    parser.add_argument("--dataset-metadata", default=str(REPO_ROOT / "configs" / "dataset_metadata.json"))
    # The swept variants only (not the method-alone groups), as for the published outputs.
    parser.add_argument("--fold-scores", nargs="*",
                        default=[str(CANONICAL_FOLD_SCORES)] if CANONICAL_FOLD_SCORES.is_file() else [],
                        help="Per-fold score CSV(s) from scripts/extract_kfold_fold_scores.py, used "
                             "instead of parsing local pickles (the complete tree is HTW-only).")
    parser.add_argument("--study1-dir", default=str(STUDY1_DIR),
                        help="Study 1 k-fold analysis output; within_cell_ranks.csv defines the Study 1 scale.")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--aggregation-unit", choices=["target", "dataset", "domain"], default="target",
                        help="Unit weighted equally in the aggregates (the bootstrap always resamples datasets)")
    parser.add_argument("--repeats", nargs="+", type=int, default=list(DEFAULT_REPEATS),
                        help="Outer CV repeats used for the nested selection (default: %(default)s, "
                             "repeat 0 only -- one 3-fold CV per cell, matching Study 1; user decision "
                             "2026-10-21). Filtered directly after loading.")
    parser.add_argument("--include-isolated-groups", action="store_true",
                        help="Also simulate selection for the *_isolated knob groups "
                             "(airpls/arpls/derivative/wavelet without the SNV/baseline ride-along; "
                             "one multiclass dataset only). Off by default: Study 8 is defined on "
                             "the ten primary knob groups (PRIMARY_KNOB_GROUPS).")
    args = parser.parse_args()

    results_root = Path(args.results_root)
    data_root = Path(args.data_root) if args.data_root else results_root / "kfold" / "v1" / "data"
    out_dir = Path(args.out_dir) if args.out_dir else results_root / "parameter_selection" / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.fold_scores and not data_root.is_dir():
        raise SystemExit(f"No such k-fold data root: {data_root}")

    variants = _variants(Path(args.config_dir), args.variant_prefix)
    if variants.empty:
        raise SystemExit(f"No parameter variants found in {args.config_dir}")
    if not args.include_isolated_groups:
        dropped = sorted(set(variants["knob_group"]) - PRIMARY_KNOB_GROUPS)
        variants = variants[variants["knob_group"].isin(PRIMARY_KNOB_GROUPS)].reset_index(drop=True)
        if dropped:
            print(f"Excluding non-primary knob groups (pass --include-isolated-groups to keep the "
                  f"*_isolated ones): {dropped}")
    dataset_metadata = json.loads(Path(args.dataset_metadata).read_text())

    if args.fold_scores:
        train_sizes: dict = {}
        folds = _load_fold_table(data_root, variants, dataset_metadata,
                                 [Path(p) for p in args.fold_scores], train_sizes=train_sizes)
        folds = _filter_repeats(folds, args.repeats)
        folds = folds[folds["variant"] != "none"]
        per_fold = folds.assign(repeat_fold=folds["repeat"].astype(str) + "_" + folds["fold"].astype(str),
                                oriented_score=folds["direction"] * folds["score"])[
            ["knob_group", "variant", "model", "key", "dataset", "repeat_fold", "task_type",
             "classification_subtype", "metric", "direction", "oriented_score"]]
    else:
        print(f"Scanning {data_root} for per-fold scores across {len(variants)} known variants ...")
        per_fold = _load_per_fold_scores(data_root, variants, dataset_metadata, args.repeats)
    if per_fold.empty:
        raise SystemExit(f"No k-fold result files found below {data_root} for any known variant")
    print(f"Loaded {len(per_fold)} individual repeat/fold scores.")

    cells = _simulate_selection(per_fold, variants)
    if cells.empty:
        raise SystemExit(
            "No (knob_group, model, dataset, target) cell yet has COMPLETE fold coverage "
            "(every repeat-fold of the selected --repeats) across every variant in its knob "
            "group. Check --repeats and the fold-score source.")
    print(f"Simulated nested selection for {len(cells)} (knob_group, model, target) cells; "
          f"held-out folds per cell: {cells['n_folds_used'].value_counts().to_dict()}.")

    # Study 1 scale (2026-10-21, same convention as analyze_kfold_param_ablation's Task A): the
    # held-out-fold MEAN native score of the HPO selection and of the default, each normalised
    # against Study 1's fixed 23-recipe pool for that (model, target) / every Study 1 cell for
    # that target. With the default --repeats [0] these means are over repeat 0's three folds,
    # the same splits Study 1's pool was scored on (with more repeats they would span repeats
    # Study 1 never ran and be a scale reference only). NaN outside Study 1's 100-target scope.
    s1 = pd.read_csv(Path(args.study1_dir) / "within_cell_ranks.csv")
    cells["hpo_native"] = cells["direction"] * cells["hpo_score"]
    cells["default_native"] = cells["direction"] * cells["default_score"]
    cells = _place_on_study1(cells, s1, "hpo_native", "hpo_s1")
    cells = _place_on_study1(cells, s1, "default_native", "default_s1")
    cells["delta_s1_within"] = cells["hpo_s1_within"] - cells["default_s1_within"]
    cells["delta_s1_global"] = cells["hpo_s1_global"] - cells["default_s1_global"]

    cells["n_samples"] = cells["dataset"].map(
        lambda d: dataset_metadata.get(d, {}).get("n_samples", np.nan))
    cells["domain"] = cells["dataset"].map(lambda d: dataset_metadata.get(d, {}).get("domain"))
    missing_n = cells["n_samples"].isna().sum()
    if missing_n:
        print(f"{missing_n} cell(s) missing n_samples metadata -- excluded from the size-bucket "
              f"analysis only, kept in the overall aggregate.")

    finite_n = cells["n_samples"].dropna()
    edges = (float(finite_n.quantile(1 / 3)), float(finite_n.quantile(2 / 3))) if len(finite_n) else (0.0, 0.0)
    cells["size_bucket"] = cells["n_samples"].map(
        lambda n: _size_bucket(n, edges) if pd.notna(n) else "unknown")

    cells.to_csv(out_dir / "param_hpo_generalization_cells.csv", index=False)

    # Overall + per-knob-group aggregate (mean over --aggregation-unit, targets by default, with a
    # dataset-clustered bootstrap CI), matching Study 2's
    # own CI methodology so the two studies' numbers are directly comparable in the paper.
    def s1_cols(frame: pd.DataFrame, seed_key: str) -> dict:
        out = {}
        for col in ("delta_s1_within", "delta_s1_global"):
            sub = frame.dropna(subset=[col]).assign(delta=lambda f, c=col: f[c])
            if sub.empty:
                out.update({f"mean_{col}": np.nan, f"{col}_ci_lo": np.nan, f"{col}_ci_hi": np.nan})
                continue
            p_, l_, h_ = _bootstrap_ci(sub, args.aggregation_unit, args.bootstrap, seed_key + "|" + col)
            out.update({f"mean_{col}": p_, f"{col}_ci_lo": l_, f"{col}_ci_hi": h_})
        out["n_cells_s1"] = int(frame["delta_s1_within"].notna().sum())
        out["frac_hpo_worse_s1_within"] = (float((frame["delta_s1_within"].dropna() < 0).mean())
                                           if out["n_cells_s1"] else np.nan)
        return out

    agg_rows = []
    # Strata never pooled: classification_subtype (binary/multiclass/regression), not task_type.
    scopes = [("overall", "ALL", cells)] + [("knob_group", g, sub) for g, sub in cells.groupby("knob_group")]
    for level, label, scoped in scopes:
        for task_type, tt_sub in scoped.groupby("classification_subtype"):
            point, lo, hi = _bootstrap_ci(tt_sub, args.aggregation_unit, args.bootstrap, f"{level}|{label}|{task_type}|overall")
            agg_rows.append({
                "scope": level, "knob_group": label if level == "knob_group" else "ALL",
                "task_type": task_type, "size_bucket": "ALL",
                "mean_delta": point, "ci_lo": lo, "ci_hi": hi,
                "n_cells": len(tt_sub), "n_datasets": tt_sub["dataset"].nunique(),
                "frac_hpo_worse_than_default": float((tt_sub["delta"] < 0).mean()) if len(tt_sub) else np.nan,
                **s1_cols(tt_sub, f"{level}|{label}|{task_type}|overall"),
            })
            # The central over-tuning question: does the HPO-vs-default gap shrink/invert for
            # small datasets? Same bootstrap CI methodology, sliced by size_bucket.
            for bucket, bucket_sub in tt_sub[tt_sub["size_bucket"] != "unknown"].groupby("size_bucket"):
                bpoint, blo, bhi = _bootstrap_ci(
                    bucket_sub, args.aggregation_unit, args.bootstrap, f"{level}|{label}|{task_type}|{bucket}")
                agg_rows.append({
                    "scope": level, "knob_group": label if level == "knob_group" else "ALL",
                    "task_type": task_type, "size_bucket": bucket,
                    "mean_delta": bpoint, "ci_lo": blo, "ci_hi": bhi,
                    "n_cells": len(bucket_sub), "n_datasets": bucket_sub["dataset"].nunique(),
                    "frac_hpo_worse_than_default": float((bucket_sub["delta"] < 0).mean()) if len(bucket_sub) else np.nan,
                    **s1_cols(bucket_sub, f"{level}|{label}|{task_type}|{bucket}"),
                })
    aggregates = pd.DataFrame(agg_rows)
    aggregates["repeats_used"] = ";".join(str(r) for r in sorted(set(args.repeats)))
    aggregates.to_csv(out_dir / "param_hpo_generalization_aggregates.csv", index=False)

    size_summary = (cells[cells["size_bucket"] != "unknown"]
                     .groupby("size_bucket")["n_samples"].agg(["min", "max", "count"]))
    header = (
        "Study 8: does per-dataset preprocessing-parameter selection on held-out folds "
        "generalize, or over-tune? Positive mean_delta = the nested HPO-style selection beat "
        "the fixed default on genuinely held-out folds; negative = it underperformed (the "
        "selection over-fit the folds used to pick it). size_bucket tertiles are computed "
        "over datasets with a completed cell, not the full corpus.\n"
        f"Outer CV repeats used (--repeats): {sorted(set(args.repeats))}; n_repeats_used per cell: "
        f"{cells['n_repeats_used'].value_counts().to_dict()}, n_folds_used per cell: "
        f"{cells['n_folds_used'].value_counts().to_dict()}.\n"
        f"Size buckets (n_samples): {size_summary.to_string()}\n")
    lines = [header]
    overall = aggregates[(aggregates["scope"] == "overall")]
    for _, r in overall.iterrows():
        lines.append(
            f"[{r['task_type']}, {r['size_bucket']}] mean delta (within-knob) {r['mean_delta']:.4f} "
            f"(95% CI [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}]), n_cells={r['n_cells']}, "
            f"frac worse than default={r['frac_hpo_worse_than_default']:.3f}; Study 1 scale: within "
            f"{r['mean_delta_s1_within']:.4f} [{r['delta_s1_within_ci_lo']:.4f}, {r['delta_s1_within_ci_hi']:.4f}], "
            f"global {r['mean_delta_s1_global']:.4f} [{r['delta_s1_global_ci_lo']:.4f}, "
            f"{r['delta_s1_global_ci_hi']:.4f}] (n={r['n_cells_s1']})")
    (out_dir / "param_hpo_generalization_summary.txt").write_text("\n".join(lines) + "\n")

    print(f"Wrote {len(cells)} cell comparisons and {len(aggregates)} aggregate rows to {out_dir}")


if __name__ == "__main__":
    main()
