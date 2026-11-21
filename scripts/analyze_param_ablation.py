#!/usr/bin/env python
"""Analyse the preprocessing-parameter calibration sweeps.

The unit of analysis is a (dataset target, model), after averaging repetitions.  All
deltas are oriented so that positive means an improvement over the current parameter
default.  Classification and regression are deliberately analysed separately.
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
from analyze_prep_effects import _dataset_cluster_resample, _rank_and_norm  # noqa: E402

TASKS = {
    "classification": "classification_metrics.csv",
    "regression": "regression_metrics.csv",
}

# Phase-1 defaults are part of the study protocol.  Phase-3 defaults are inferred from
# an explicitly named/default-marked config when possible, avoiding a second copy of the
# RamanBench defaults here.
KNOWN_GROUPS = {
    "sg": ({"prep_denoise_wl", "prep_denoise_po"},
           {"prep_denoise_wl": 9, "prep_denoise_po": 3}),
    "asls": ({"prep_bl_lam", "prep_bl_p"},
             {"prep_bl_lam": 1e5, "prep_bl_p": 0.01}),
    "derivative": ({"prep_deriv_order", "prep_deriv_wl", "prep_deriv_po"},
                   {"prep_deriv_order": 1, "prep_deriv_wl": 11, "prep_deriv_po": 2}),
    "airpls": ({"prep_airpls_lam"}, {"prep_airpls_lam": 1e5}),
    "arpls": ({"prep_arpls_lam"}, {"prep_arpls_lam": 1e5}),
    "emsc": ({"prep_emsc_poly_order"}, {"prep_emsc_poly_order": 4}),
    "wavelet": ({"prep_wavelet_level"}, {"prep_wavelet_level": 4}),
    # Three tunable
    # preprocessing methods had no swept knob group at all.
    "crr": ({"prep_crr_threshold", "prep_crr_kernel_size"},
            {"prep_crr_threshold": 6, "prep_crr_kernel_size": 3}),
    "gcu": ({"prep_gcu_rho"}, {"prep_gcu_rho": 16}),
    "lvse": ({"prep_lvse_n_regions", "prep_lvse_k_per_region"},
             {"prep_lvse_n_regions": 16, "prep_lvse_k_per_region": 4}),
    # The pooling recipes of the main grid (window/stride 5).
    "avgpool": ({"prep_avgpool_size"}, {"prep_avgpool_size": 5}),
    "decimate": ({"prep_decimate_step"}, {"prep_decimate_step": 5}),
    # Phase 4 (not fitted -- see manifest.json's
    # "todo_phase4_not_submitted"): isolated single-method counterparts of the four groups
    # above whose phase-3 sweep always rides along with SNV (wavelet also baseline
    # correction). Same default parameter values as their confounded counterparts -- only
    # the confound is removed, not the swept parameter's meaning.
    "airpls_isolated": ({"prep_airpls_lam"}, {"prep_airpls_lam": 1e5}),
    "arpls_isolated": ({"prep_arpls_lam"}, {"prep_arpls_lam": 1e5}),
    "derivative_isolated": ({"prep_deriv_order", "prep_deriv_wl", "prep_deriv_po"},
                            {"prep_deriv_order": 1, "prep_deriv_wl": 11, "prep_deriv_po": 2}),
    "wavelet_isolated": ({"prep_wavelet_level"}, {"prep_wavelet_level": 4}),
}


def _dataset_from_key(key: str, target_idx: object) -> str:
    suffix = "_%d" % int(target_idx)
    return key[:-len(suffix)] if key.endswith(suffix) else key.rsplit("_", 1)[0]


def _variants(config_dir: Path, prefix: str) -> pd.DataFrame:
    rows: list[dict] = []
    manifest_path = config_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    declared_groups = {v["name"]: v["group"] for v in manifest.get("variants", [])}
    for path in sorted(config_dir.glob("*.json")):
        cfg = json.loads(path.read_text())
        params = cfg.get("preprocessing_params", {})
        if not params:
            continue
        stem = Path(cfg.get("output_dir", "")).name or prefix + path.stem
        if not stem.startswith(prefix):
            continue
        keys = set(params)
        group = declared_groups.get(path.stem)
        # The method-alone configs (<group>_..._only.json) carry the same parameter keys as
        # their primary group, so they must be matched to the *_isolated groups only.
        # Otherwise each primary group gets two default variants and is skipped.
        isolated = path.stem.endswith("_only")
        group = group or next((name for name, (need, _) in KNOWN_GROUPS.items()
                               if need <= keys and name.endswith("_isolated") == isolated), None)
        if isolated and group in KNOWN_GROUPS and any(
                not np.isclose(float(params.get(k, np.nan)), v) for k, v in KNOWN_GROUPS[group][1].items()):
            # Only the default method-alone variant was fitted for Study 2. The
            # non-default *_only fits in the tree are leftovers of earlier runs with incomplete
            # coverage and are not analysed (docs/studies.md, parameter sweep).
            continue
        if group is None:
            # Phase 3 variants are generated as <group>_<parameter encoding>.  Keeping
            # every prep_* field makes this cleanly extensible to multi-knob groups.
            group = path.stem.split("_", 1)[0].lower()
        row = {"knob_group": group, "variant": stem[len(prefix):],
               "run_dir": stem, "config": str(path)}
        row.update(params)
        rows.append(row)
    return pd.DataFrame(rows)


def _default_mask(group: pd.DataFrame, knob_group: str) -> pd.Series:
    if knob_group in KNOWN_GROUPS:
        _, defaults = KNOWN_GROUPS[knob_group]
        mask = pd.Series(True, index=group.index)
        for key, value in defaults.items():
            mask &= np.isclose(pd.to_numeric(group[key], errors="coerce"), value)
        return mask
    text = group["variant"].str.lower()
    marked = text.str.contains(r"(^|_)default($|_)", regex=True)
    if marked.sum() == 1:
        return marked
    # A generator may attach an explicit boolean without affecting RamanBench loading.
    if "is_default" in group and group["is_default"].fillna(False).sum() == 1:
        return group["is_default"].fillna(False).astype(bool)
    return pd.Series(False, index=group.index)


def _no_unique_default(knob_group: str, group: pd.DataFrame, mask: pd.Series) -> None:
    """Abort for a protocol group (KNOWN_GROUPS) without exactly one default; skip others."""
    message = "[%s] could not identify exactly one default variant (found %d: %s)" % (
        knob_group, int(mask.sum()), ", ".join(group.loc[mask, "variant"]) or "none")
    if knob_group in KNOWN_GROUPS:
        raise SystemExit(message)
    print(message + "; skipped")


def _metric_policy(dataset: str, task: str, dataset_metadata: dict) -> tuple[str, str, float]:
    """Return (subtype, metric, direction) from authoritative class cardinality."""
    if task == "regression":
        return "regression", "rmse", -1.0
    n_classes = dataset_metadata.get(dataset, {}).get("n_classes")
    if n_classes is None:
        raise ValueError(f"n_classes missing from dataset metadata for {dataset!r}")
    if int(n_classes) == 2:
        return "binary", "roc_auc", 1.0
    if int(n_classes) > 2:
        return "multiclass", "log_loss", -1.0
    raise ValueError(f"invalid n_classes={n_classes!r} for classification dataset {dataset!r}")


def _load_scores(results_root: Path, variants: pd.DataFrame,
                 dataset_metadata: dict | None = None) -> pd.DataFrame:
    if dataset_metadata is None:
        dataset_metadata = json.loads((REPO_ROOT / "configs" / "dataset_metadata.json").read_text())
    frames = []
    parameter_cols = [c for c in variants if c.startswith("prep_")]
    for row in variants.to_dict("records"):
        for task, filename in TASKS.items():
            path = results_root / row["run_dir"] / "metrics" / filename
            if not path.is_file():
                continue
            data = pd.read_csv(path)
            if data.empty:
                continue
            if "target_idx" in data:
                data["dataset"] = [_dataset_from_key(k, i)
                                   for k, i in zip(data["key"], data["target_idx"])]
            else:
                data["dataset"] = data["key"].str.rsplit("_", n=1).str[0]
            policy = data["dataset"].map(lambda d: _metric_policy(d, task, dataset_metadata))
            data["classification_subtype"] = policy.map(lambda x: x[0])
            data["metric"] = policy.map(lambda x: x[1])
            data["direction"] = policy.map(lambda x: x[2])
            pieces = []
            for (subtype, metric, direction), metric_data in data.groupby(
                    ["classification_subtype", "metric", "direction"]):
                if metric not in metric_data:
                    raise ValueError(f"{metric} missing from {path}")
                metric_data = metric_data.dropna(subset=[metric, "model", "key"]).copy()
                metric_data = (metric_data.groupby(["model", "key", "dataset"], as_index=False)
                               .agg(score=(metric, "mean"), n_seeds=(metric, "count")))
                metric_data["classification_subtype"] = subtype
                metric_data["metric"] = metric
                metric_data["direction"] = direction
                pieces.append(metric_data)
            if not pieces:
                continue
            data = pd.concat(pieces, ignore_index=True)
            data["task_type"] = task
            data["knob_group"] = row["knob_group"]
            data["variant"] = row["variant"]
            for col in parameter_cols:
                data[col] = row.get(col, np.nan)
            frames.append(data)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _add_key_norm_score(scores: pd.DataFrame) -> pd.DataFrame:
    """Per key (dataset target), TabRepo/RamanBench-style best=1/median=0 normalized score
    (reuses analyze_prep_effects.py's _rank_and_norm), pooled across EVERY model and EVERY
    parameter variant/knob-group present in `scores` for that key -- not per model, and not
    per knob-group. Pooling per model would let a uniform shift that moves every model's raw
    score by the same amount cancel out (each model's own best/median pool would just shift
    with it); pooling across the whole key instead keeps that shift visible, while still
    controlling for wildly different raw-metric scales across datasets/targets (e.g. one
    dataset's RMSE living in the thousands next to another's living near 1) so deltas can be
    pooled across datasets at all. See docs/studies.md (Analysis conventions)'s parameter-calibration metric policy note
    and the synthetic_organic_pigments_raw EMSC-artifact discussion."""
    out = []
    for key, sub in scores.groupby("key"):
        higher_better = bool(sub["direction"].iloc[0] > 0)
        pool = sub["score"]
        norm = [_rank_and_norm(pool, value, higher_better)[1] for value in pool]
        out.append(sub.assign(norm_score=norm))
    return pd.concat(out, ignore_index=True) if out else scores.assign(norm_score=pd.Series(dtype=float))


def _effects(scores: pd.DataFrame, variants: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    parameter_cols = [c for c in variants if c.startswith("prep_")]
    scores = _add_key_norm_score(scores)
    pieces = []
    for group_name, group_variants in variants.groupby("knob_group"):
        mask = _default_mask(group_variants, group_name)
        if mask.sum() != 1:
            _no_unique_default(group_name, group_variants, mask)
            continue
        default_variant = group_variants.loc[mask, "variant"].iloc[0]
        group = scores[scores["knob_group"] == group_name].copy()
        base = (group[group["variant"] == default_variant]
                [["task_type", "classification_subtype", "metric", "model", "key", "score", "norm_score"]]
                .rename(columns={"score": "default_score", "norm_score": "default_norm_score"}))
        group = group.merge(base, on=["task_type", "classification_subtype", "metric", "model", "key"], how="left")
        # delta is the normalized-score difference (best=1/median=0 per key, pooled across all
        # models+variants for that key -- see _add_key_norm_score), NOT a raw-metric delta. Raw
        # score/default_score are kept alongside for audit/traceability only.
        group["delta"] = group["norm_score"] - group["default_norm_score"]
        group["is_default"] = group["variant"].eq(default_variant)
        pieces.append(group)
    columns = ["knob_group", "task_type", "classification_subtype", "metric", "variant", "model", "key", "dataset",
               "score", "default_score", "norm_score", "default_norm_score", "delta", "direction", "n_seeds",
               "is_default"] + parameter_cols
    if not pieces:
        return pd.DataFrame(columns=columns), parameter_cols
    return pd.concat(pieces, ignore_index=True).reindex(columns=columns), parameter_cols


def _point(frame: pd.DataFrame, aggregation_unit: str) -> float:
    """Average model/target effects after giving each requested corpus unit equal weight."""
    unit_col = {"target": "key", "dataset": "dataset", "domain": "domain"}[aggregation_unit]
    return float(frame.dropna(subset=[unit_col]).groupby(unit_col)["delta"].mean().mean())


def _aggregate(effects: pd.DataFrame, parameter_cols: list[str], n_boot: int) -> pd.DataFrame:
    rows = []
    scopes = [("overall", "", effects)]
    scopes += [("family", family, sub) for family, sub in effects.groupby("model_family")]
    for level, family, scoped in scopes:
        for aggregation_unit in ("target", "dataset", "domain"):
            for (group, task, subtype, metric, variant), frame in scoped.groupby(
                    ["knob_group", "task_type", "classification_subtype", "metric", "variant"]):
                frame = frame.dropna(subset=["delta"])
                if frame.empty:
                    continue
                draws = []
                if n_boot > 0:
                    seed = binascii.crc32((group + "|" + task + "|" + level + "|" + family
                                           + "|" + aggregation_unit + "|" + variant).encode())
                    rng = np.random.default_rng(seed)
                    for _ in range(n_boot):
                        draws.append(_point(_dataset_cluster_resample(frame, rng), aggregation_unit))
                lo, hi = (np.percentile(draws, [2.5, 97.5]) if draws else (np.nan, np.nan))
                row = {"knob_group": group, "task_type": task,
                       "classification_subtype": subtype, "metric": metric,
                       "aggregation_level": level, "aggregation_unit": aggregation_unit,
                       "model_family": family, "variant": variant,
                       "mean_delta": _point(frame, aggregation_unit),
                       "ci_lo": lo, "ci_hi": hi,
                       "n_domains": frame["domain"].nunique(),
                       "n_datasets": frame["dataset"].nunique(),
                       "n_targets": frame["key"].nunique(),
                       "n_models": frame["model"].nunique(),
                       "is_default": bool(frame["is_default"].all())}
                for col in parameter_cols:
                    vals = frame[col].dropna().unique() if col in frame else []
                    row[col] = vals[0] if len(vals) == 1 else np.nan
                rows.append(row)
    return pd.DataFrame(rows)


def _json_params(row: pd.Series, parameter_cols: list[str]) -> str:
    values = {}
    for col in parameter_cols:
        value = row.get(col)
        if pd.notna(value):
            values[col] = value.item() if isinstance(value, np.generic) else value
    return json.dumps(values,
                      sort_keys=True)


def _verdicts(aggregates: pd.DataFrame, parameter_cols: list[str]) -> pd.DataFrame:
    rows = []
    family_calls: dict[tuple[str, str, str, str, str], list[str]] = {}
    ordered = aggregates.sort_values(["aggregation_unit", "aggregation_level", "model_family"])
    for (group, task, subtype, metric, unit, level, family), sub in ordered.groupby(
            ["knob_group", "task_type", "classification_subtype", "metric", "aggregation_unit", "aggregation_level",
             "model_family"], dropna=False):
        best = sub.loc[sub["mean_delta"].idxmax()]
        default = sub[sub["is_default"]]
        if default.empty:
            continue
        # The default has delta zero.  If zero lies in the best variant's interval, the
        # response is statistically compatible with a flat region.
        flat = bool(best["ci_lo"] <= 0 <= best["ci_hi"]) if pd.notna(best["ci_lo"]) else False
        call = "flat" if flat else "move"
        if level == "family":
            family_calls.setdefault((group, task, subtype, metric, unit), []).append(call)
        rows.append({"knob_group": group, "task_type": task,
                     "classification_subtype": subtype, "metric": metric,
                     "aggregation_unit": unit, "aggregation_level": level,
                     "model_family": family,
                     "default_value": _json_params(default.iloc[0], parameter_cols),
                     "best_value": _json_params(best, parameter_cols),
                     "delta_at_best": best["mean_delta"], "ci_lo": best["ci_lo"],
                     "ci_hi": best["ci_hi"], "default_in_best_ci": flat,
                     "verdict": call})
    for row in rows:
        if row["aggregation_level"] != "overall":
            continue
        calls = family_calls.get(
            (row["knob_group"], row["task_type"], row["classification_subtype"],
             row["metric"], row["aggregation_unit"]), [])
        if calls and len(set(calls)) > 1:
            row["verdict"] = "family-dependent"
    return pd.DataFrame(rows)


def _none_scores(results_root: Path, run_dir: str) -> pd.DataFrame:
    run = results_root / run_dir
    frames = []
    metadata = json.loads((REPO_ROOT / "configs" / "dataset_metadata.json").read_text())
    for task, filename in TASKS.items():
        path = run / "metrics" / filename
        if not path.is_file():
            continue
        data = pd.read_csv(path).copy()
        if "target_idx" in data:
            data["dataset"] = [_dataset_from_key(k, i) for k, i in zip(data["key"], data["target_idx"])]
        else:
            data["dataset"] = data["key"].str.rsplit("_", n=1).str[0]
        policy = data["dataset"].map(lambda d: _metric_policy(d, task, metadata))
        data["classification_subtype"] = policy.map(lambda x: x[0])
        data["metric"] = policy.map(lambda x: x[1])
        for (subtype, metric), sub in data.groupby(["classification_subtype", "metric"]):
            sub = sub.dropna(subset=[metric]).groupby(["model", "key"], as_index=False).agg(none_score=(metric, "mean"))
            sub["task_type"], sub["classification_subtype"], sub["metric"] = task, subtype, metric
            frames.append(sub)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _rank_flips(scores: pd.DataFrame, none: pd.DataFrame) -> pd.DataFrame:
    columns = ["knob_group", "task_type", "classification_subtype", "metric", "model", "min_advantage_vs_none",
               "max_advantage_vs_none", "rank_flip", "n_variants", "n_targets", "status"]
    if none.empty:
        base = scores[["knob_group", "task_type", "classification_subtype", "metric", "model"]].drop_duplicates()
        for col in columns[5:-1]:
            base[col] = np.nan
        base["status"] = "unavailable: %snone metrics missing" % ""
        return base.reindex(columns=columns)
    merged = scores.merge(none, on=["task_type", "classification_subtype", "metric", "model", "key"], how="inner")
    merged["advantage"] = merged["direction"] * (merged["score"] - merged["none_score"])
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", default=str(REPO_ROOT / "results"))
    parser.add_argument("--variant-prefix", default="paramabl_")
    parser.add_argument("--config-dir", default=str(REPO_ROOT / "configs" / "param_ablation"))
    parser.add_argument("--model-metadata", default=str(
        REPO_ROOT / "configs" / "models" / "model_metadata.json"))
    parser.add_argument("--dataset-metadata", default=str(
        REPO_ROOT / "configs" / "dataset_metadata.json"))
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--none-run-dir", default="paramabl_none",
                        help="Result directory containing the augmentation-only reference "
                             "needed for rank flips (default: paramabl_none).")
    args = parser.parse_args()

    results_root = Path(args.results_root)
    out_dir = Path(args.out_dir) if args.out_dir else results_root / "analysis" / "param_ablation"
    out_dir.mkdir(parents=True, exist_ok=True)
    variants = _variants(Path(args.config_dir), args.variant_prefix)
    if variants.empty:
        raise SystemExit("No parameter variants found in %s" % args.config_dir)
    dataset_metadata = json.loads(Path(args.dataset_metadata).read_text())
    scores = _load_scores(results_root, variants, dataset_metadata)
    if scores.empty:
        raise SystemExit("No metrics found below %s/%s*" % (results_root, args.variant_prefix))
    effects, parameter_cols = _effects(scores, variants)
    if effects.empty:
        raise SystemExit("No groups had both a recognized default and metric data")
    metadata = json.loads(Path(args.model_metadata).read_text())
    effects["model_family"] = effects["model"].map(
        {model: info["family"] for model, info in metadata.items()}).fillna("Unknown")
    effects["domain"] = effects["dataset"].map(
        {dataset: info["domain"] for dataset, info in dataset_metadata.items()})
    missing_domains = effects.loc[effects["domain"].isna(), "dataset"].unique()
    if len(missing_domains):
        print("Domain metadata missing for %d datasets; those cells are omitted only from "
              "domain-weighted aggregates: %s" %
              (len(missing_domains), ", ".join(map(str, sorted(missing_domains)))))

    aggregates = _aggregate(effects, parameter_cols, args.bootstrap)
    verdicts = _verdicts(aggregates, parameter_cols)
    flips = _rank_flips(scores, _none_scores(results_root, args.none_run_dir))
    coverage = (effects.groupby(["knob_group", "task_type", "classification_subtype", "metric", "variant"], as_index=False)
                .agg(n_models=("model", "nunique"), n_targets=("key", "nunique"),
                     n_datasets=("dataset", "nunique"), n_cells=("delta", "count"),
                     min_seeds=("n_seeds", "min"), max_seeds=("n_seeds", "max")))

    effects.to_csv(out_dir / "param_ablation_effects.csv", index=False)
    aggregates.to_csv(out_dir / "param_ablation_aggregates.csv", index=False)
    verdicts.to_csv(out_dir / "param_ablation_verdict.csv", index=False)
    flips.to_csv(out_dir / "param_ablation_rank_flips.csv", index=False)
    coverage.to_csv(out_dir / "param_ablation_coverage.csv", index=False)

    paragraphs = []
    headline = verdicts[(verdicts["aggregation_level"] == "overall") &
                        (verdicts["aggregation_unit"] == "dataset")]
    for group, sub in headline.groupby("knob_group"):
        statements = ["%s (dataset-weighted): %s (best %s; improvement %.6g normalized pts, 95%% CI [%.6g, %.6g])" %
                      (f"{r.classification_subtype}/{r.metric}", r.verdict, r.best_value,
                       r.delta_at_best, r.ci_lo, r.ci_hi)
                      for r in sub.itertuples()]
        action = ("retain the current default" if all(sub["verdict"] == "flat") else
                  "do not move automatically; inspect family results and confirm on the full target set")
        paragraphs.append("%s. Recommended action: %s." % ("; ".join(statements), action))
    header = ("NOTE: 'improvement' is a per-key best=1/median=0 NORMALIZED score delta, pooled "
              "across every model and parameter variant for that key (see "
              "_add_key_norm_score) -- NOT raw RMSE/log-loss units. This keeps a uniform "
              "shift across models visible while making cross-dataset pooling meaningful; see "
              "effects.csv's score/default_score columns for the raw-metric audit trail.\n")
    (out_dir / "param_ablation_summary.txt").write_text(header + "\n" + "\n\n".join(paragraphs) + "\n")
    print("Wrote %d target/model effects, %d aggregates, and %d verdicts to %s" %
          (len(effects), len(aggregates), len(verdicts), out_dir))
    missing = effects["delta"].isna().sum()
    if missing:
        print("Partial results: %d rows lacked their matching default cell and were excluded from aggregates." % missing)


if __name__ == "__main__":
    main()
