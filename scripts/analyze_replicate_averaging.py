#!/usr/bin/env python
"""Study 3c-i: does averaging replicate spectra before modelling improve prediction?

Reads the cell CSV of ``scripts/extract_replicate_averaging_scores.py`` (extracted where the fits are) and
compares, per (model, recipe, target), the averaged arm with the raw arm on the SAME scored unit:
the raw model's out-of-fold predictions averaged within each replicate group. The averaged arm
scores one averaged spectrum per group, so comparing it with the raw arm's per-spectrum RMSE would
mix the effect of averaging spectra with the effect of scoring averages. That unit-mismatched
contrast is reported only as a secondary column.

Every measure is oriented so that positive = averaging the spectra before modelling helps:

  benefit_norm            norm(averaged) - norm(raw, predictions averaged per group). RamanBench
                          normalised score (best 1, median 0, clipped) within a (model, target)
                          pool of the 6 same-unit cells (3 recipes x 2 arms). Headline, per the
                          project's normalised-scores rule.
  benefit_log             log(rmse_raw_groupmean / rmse_averaged), the effect size; 0.1 is about
                          10% lower RMSE.
  benefit_log_vs_spectrum log(rmse_raw_spectrum / rmse_averaged), unit-mismatched, descriptive only
  pred_averaging_gain     log(rmse_raw_spectrum / rmse_raw_groupmean), what averaging the raw
                          model's predictions alone gains, descriptive

Aggregation: mean over models and targets within each dataset, then equal weight per dataset,
with a dataset-clustered 95% bootstrap CI. The 10 primary-tier datasets of
``configs/dataset_specific_ablation/replicate_averaging_snr_scaffold.json`` are the headline.
``ht_raman_bio_catalysis_axp`` (marginal tier: 84% singleton groups) is reported separately and
never pooled.

Grouping: the averaged arm of record (``results/replicate_averaging/averaged_fullmatrix/``)
averages replicate groups defined by the dataset's full target matrix, as designed. The
first averaged run (``averaged/``) grouped by the modelled target alone, which left
many real replicates un-averaged and averaged different samples on 4 ``bioprocess_substrates``
targets. It is kept for audit only; extract it with ``--grouping target`` if it is ever analysed.
Every cell still carries ``dose`` (spectra per averaged unit) and ``impure_share`` (0 for the
full-matrix arm). Sensitivity runs drop impure targets and collapsed cells, and
``quality_link.csv`` relates each dataset's benefit to its 3a quality proxy and to its dose.

Outputs in ``--out-dir``: cells.csv, summary.csv, by_dataset.csv, by_model_family.csv,
quality_link.csv, checks.json.

    python scripts/analyze_replicate_averaging.py \\
        --scores results/spectral_quality/replicate_averaging/scores.csv.gz \\
                 results/spectral_quality/replicate_averaging/scores_gpu.csv.gz
"""

from __future__ import annotations

import argparse
import binascii
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from analyze_prep_effects import _rank_and_norm  # noqa: E402

FRAMEWORK_TO_MODEL = {
    "PLS": "PLS", "PCR": "PCR", "Ridge": "RIDGE", "KNeighbors": "KNN", "SVM": "SVM",
    "RandomForest": "RF", "XGBoost": "XGB", "LightGBM": "GBM",
    "DeepCNN": "DEEPCNN", "ReZeroNet": "REZERONET", "RamanPFN": "RAMANPFN", "TA-TabPFN-3.5": "TABPFN-V3.5",
    "TA-TabICLv2": "TABICLV2", "TA-Kumo-Tabular": "KUMO-TABULAR",
}
MEASURES = ["benefit_norm", "benefit_log", "benefit_log_vs_spectrum", "pred_averaging_gain"]
EXPECTED_CELLS = 1554  # 37 targets x 14 models x 3 recipes: 8 CPU models (study3c_i_regression.txt / 3 folds) and
# the 6 GPU models (scores_gpu.csv.gz)
N_PERMUTATIONS = 10000


def load_cells(scores: list[Path], scaffold: dict, model_meta: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.concat([pd.read_csv(p) for p in scores], ignore_index=True)
    assert not raw.duplicated(["framework", "recipe", "key"]).any(), "a cell appears in two score files"
    bad = raw[raw["err"].notna()]
    cells = raw[raw["err"].isna()].copy()
    cells["model"] = cells["framework"].map(FRAMEWORK_TO_MODEL)
    if cells["model"].isna().any():
        raise ValueError(f"unknown frameworks {sorted(cells.loc[cells.model.isna(), 'framework'].unique())}")
    cells["model_family"] = cells["model"].map(lambda m: model_meta[m]["family"])
    cells["dataset"] = cells["key"].str.rsplit("__", n=1).str[0]
    tier = {d: "primary" for d in scaffold["primary_tier_datasets"]}
    tier.update({d: "marginal" for d in scaffold["marginal_tier_datasets"]})
    cells["tier"] = cells["dataset"].map(tier)
    if cells["tier"].isna().any():
        raise ValueError(f"datasets outside the scaffold tiers: {sorted(cells.loc[cells.tier.isna(), 'dataset'].unique())}")
    cells["dose"] = cells["n_spectra"] / cells["n_groups"]
    cells["impure_share"] = cells["n_rows_impure"] / cells["n_spectra"]
    cells["collapsed"] = cells["constant_raw"].astype(bool) | cells["constant_averaged"].astype(bool)
    return cells, bad


def add_measures(cells: pd.DataFrame) -> pd.DataFrame:
    cells = cells.copy()
    cells["benefit_log"] = np.log(cells["rmse_raw_groupmean"] / cells["rmse_averaged"])
    cells["benefit_log_vs_spectrum"] = np.log(cells["rmse_raw_spectrum"] / cells["rmse_averaged"])
    cells["pred_averaging_gain"] = np.log(cells["rmse_raw_spectrum"] / cells["rmse_raw_groupmean"])
    norm_avg, norm_raw = {}, {}
    for (_, _), sub in cells.groupby(["model", "key"]):
        pool = pd.concat([sub["rmse_raw_groupmean"], sub["rmse_averaged"]], ignore_index=True)
        for i, row in sub.iterrows():
            norm_raw[i] = _rank_and_norm(pool, row["rmse_raw_groupmean"], higher_better=False)[1]
            norm_avg[i] = _rank_and_norm(pool, row["rmse_averaged"], higher_better=False)[1]
    cells["norm_raw_groupmean"] = pd.Series(norm_raw)
    cells["norm_averaged"] = pd.Series(norm_avg)
    cells["benefit_norm"] = cells["norm_averaged"] - cells["norm_raw_groupmean"]
    return cells


def _aggregate(frame: pd.DataFrame, measure: str, n_boot: int, seed_key: str) -> dict:
    """Median over the (model, recipe, target) cells with a dataset-clustered bootstrap interval
    (the paper's summary); ``mean`` (of the per-dataset means, the summary
    before) stays for audit."""
    from sweep_best_median import weighted_median
    f = frame.dropna(subset=[measure])
    per_ds = f.groupby("dataset")[measure].mean()
    n = len(per_ds)
    out = {"median": float(f[measure].median()) if len(f) else np.nan, "ci_lo": np.nan, "ci_hi": np.nan,
           "mean": float(per_ds.mean()) if n else np.nan,
           "n_datasets": n, "n_targets": frame["key"].nunique(), "n_cells": int(frame[measure].notna().sum()),
           "share_cells_positive": float((frame[measure] > 0).mean()) if len(frame) else np.nan}
    if n >= 3 and n_boot:
        rng = np.random.default_rng(binascii.crc32(seed_key.encode()))
        idx, names = pd.factorize(f["dataset"])
        counts = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(n_boot)])
        draws = weighted_median(f[measure].to_numpy(), counts[:, idx])
        out["ci_lo"], out["ci_hi"] = (float(x) for x in np.percentile(draws, [2.5, 97.5]))
        out["verdict"] = ("averaging helps" if out["ci_lo"] > 0
                          else "averaging hurts" if out["ci_hi"] < 0 else "inconclusive")
    else:
        out["verdict"] = "descriptive (fewer than 3 datasets)"
    return out


def summary(cells: pd.DataFrame, n_boot: int, label: str) -> pd.DataFrame:
    rows = []
    for tier, tframe in cells.groupby("tier"):
        recipes = [("all", tframe)] + [(r, f) for r, f in tframe.groupby("recipe")]
        for recipe, frame in recipes:
            for measure in MEASURES:
                rows.append({"run": label, "tier": tier, "recipe": recipe, "measure": measure,
                             **_aggregate(frame, measure, n_boot, f"{label}|{tier}|{recipe}|{measure}")})
    return pd.DataFrame(rows)


def by_dataset(cells: pd.DataFrame, metadata: dict) -> pd.DataFrame:
    agg = {m: (m, "mean") for m in MEASURES}
    agg.update({f"{m}_median": (m, "median") for m in MEASURES})
    agg.update(dose=("dose", "mean"), impure_share=("impure_share", "mean"),
               n_targets=("key", "nunique"), collapsed_share=("collapsed", "mean"))
    out = cells.groupby(["tier", "dataset"]).agg(**agg).reset_index()
    out["quality_proxy_db"] = out["dataset"].map(lambda d: metadata.get(d, {}).get("spectral_quality_proxy_db"))
    out["n_samples"] = out["dataset"].map(lambda d: metadata.get(d, {}).get("n_samples"))
    return out


def by_model_family(cells: pd.DataFrame) -> pd.DataFrame:
    per_ds = (cells[cells["tier"].eq("primary")]
              .groupby(["model_family", "recipe", "dataset"])[["benefit_norm", "benefit_log"]].mean()
              .reset_index())
    return (per_ds.groupby(["model_family", "recipe"], as_index=False)
            .agg(benefit_norm=("benefit_norm", "mean"), benefit_log=("benefit_log", "mean"),
                 n_datasets=("dataset", "nunique")))


def by_model(cells: pd.DataFrame) -> pd.DataFrame:
    """Median of each measure over a model's primary-tier cells (recipes and targets)."""
    prim = cells[cells["tier"].eq("primary")]
    return prim.groupby("model", as_index=False).agg(**{m: (m, "median") for m in MEASURES},
                                                      n_cells=("key", "size"))


def quality_link(datasets: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation across the primary-tier datasets of each dataset's benefit with its 3a
    quality proxy and with its averaging dose, with a permutation p-value (descriptive: n = 10)."""
    prim = datasets[datasets["tier"].eq("primary")].dropna(subset=["quality_proxy_db"])
    rows = []
    for measure in ("benefit_norm", "benefit_log"):
        for covariate in ("quality_proxy_db", "dose"):
            x, y = prim[covariate].to_numpy(float), prim[measure].to_numpy(float)
            rho = float(spearmanr(x, y).statistic)
            rng = np.random.default_rng(binascii.crc32(f"{measure}|{covariate}".encode()))
            null = np.array([spearmanr(x, rng.permutation(y)).statistic for _ in range(N_PERMUTATIONS)])
            rows.append({"measure": measure, "covariate": covariate, "spearman_rho": rho,
                         "p_permutation": float((np.sum(np.abs(null) >= abs(rho) - 1e-12) + 1) / (N_PERMUTATIONS + 1)),
                         "n_datasets": len(prim),
                         "expected_sign_if_3a_holds": "negative" if covariate == "quality_proxy_db" else "positive"})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", required=True, nargs="+",
                    help="CSVs from extract_replicate_averaging_scores.py (CPU and GPU fits)")
    ap.add_argument("--scaffold", default=str(REPO_ROOT / "configs" / "dataset_specific_ablation"
                                              / "replicate_averaging_snr_scaffold.json"))
    ap.add_argument("--dataset-metadata", default=str(REPO_ROOT / "configs" / "dataset_metadata.json"))
    ap.add_argument("--model-metadata", default=str(REPO_ROOT / "configs" / "models" / "model_metadata.json"))
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="analyse even if cells are missing or failed (otherwise abort)")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "results" / "spectral_quality" / "replicate_averaging" / "analysis"))
    args = ap.parse_args()

    scaffold = json.loads(Path(args.scaffold).read_text())
    metadata = json.loads(Path(args.dataset_metadata).read_text())
    model_meta = json.loads(Path(args.model_metadata).read_text())
    cells, bad = load_cells([Path(p) for p in args.scores], scaffold, model_meta)
    complete = len(cells) == EXPECTED_CELLS and bad.empty
    if not complete and not args.allow_incomplete:
        sys.exit(f"{len(cells)}/{EXPECTED_CELLS} valid cells, {len(bad)} with errors "
                 f"(e.g. {bad['err'].head(3).tolist()}); rerun after the arrays finish or pass --allow-incomplete")
    cells = add_measures(cells)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    impure_keys = set(cells.loc[cells["n_rows_impure"] > 0, "key"])
    summ = pd.concat([
        summary(cells, args.bootstrap, "main"),
        summary(cells[~cells["key"].isin(impure_keys)], args.bootstrap, "exclude_impure_targets"),
        summary(cells[~cells["collapsed"]], args.bootstrap, "exclude_collapsed"),
    ], ignore_index=True)
    datasets = by_dataset(cells, metadata)
    tables = {"cells": cells, "summary": summ, "by_dataset": datasets,
              "by_model_family": by_model_family(cells), "by_model": by_model(cells),
              "quality_link": quality_link(datasets)}
    for name, table in tables.items():
        table.to_csv(out_dir / f"{name}.csv", index=False)

    checks = {
        "complete": {"status": "pass" if complete else "fail", "valid_cells": len(cells),
                     "expected_cells": EXPECTED_CELLS, "cells_with_errors": len(bad),
                     "error_examples": bad["err"].head(5).tolist()},
        "impure_targets": sorted(impure_keys),
        "collapsed_cells": int(cells["collapsed"].sum()),
        "dose_range": [float(cells["dose"].min()), float(cells["dose"].max())],
    }
    (out_dir / "checks.json").write_text(json.dumps(checks, indent=1))
    head = summ[(summ["run"] == "main") & (summ["tier"] == "primary") & (summ["recipe"] == "all")]
    print(head[["measure", "mean", "ci_lo", "ci_hi", "verdict"]].round(4).to_string(index=False))
    print(f"wrote {out_dir} ({len(cells)} cells; complete={complete})")


if __name__ == "__main__":
    main()
