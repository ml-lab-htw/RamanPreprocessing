#!/usr/bin/env python3
"""Spectral-quality slopes of the benchmark on the native benefit, from an existing analysis.

``analyze_prep_effects_kfold.py`` now passes ``higher_better`` to
``analyze_prep_effects._conditional_quality_effects``, so a full rerun writes these slopes in the
native metric (benefit = minus the log RMSE ratio against ``none``, or the balanced-accuracy
difference). This script recomputes the same three files from ``within_cell_ranks.csv`` of an
existing run without refitting the rest of the analysis:
  spectral_quality_effects.csv, spectral_quality_dataset_benefits.csv, spectral_quality_tertiles.csv

    python scripts/native_quality_slopes.py --analysis-dir results/main_grid/analysis
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import analyze_prep_effects as ape  # noqa: E402
from analyze_prep_effects_kfold import STRATA, _model_families  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis-dir", type=Path, required=True)
    ap.add_argument("--dataset-metadata", type=Path, default=REPO_ROOT / "configs" / "dataset_metadata.json")
    ap.add_argument("--model-metadata", type=Path, default=REPO_ROOT / "configs" / "models" / "model_metadata.json")
    ap.add_argument("--bootstrap", type=int, default=1000)
    a = ap.parse_args()
    cells = pd.read_csv(a.analysis_dir / "within_cell_ranks.csv")
    meta = ape._load_dataset_meta(a.dataset_metadata)[["dataset", "spectral_quality_proxy_db"]]
    families = _model_families(a.model_metadata, sorted(cells["model"].unique()))
    quality, datasets = [], []
    for task, _metric, higher_better in STRATA:
        long = cells[cells["task_type"] == task].merge(meta, on="dataset", how="left")
        if long.empty:
            continue
        q, d = ape._conditional_quality_effects(long, task, families, a.bootstrap, higher_better)
        quality.append(q.assign(analysis_scope="full_grid"))
        datasets.append(d.assign(analysis_scope="full_grid"))
        n_ex = int(((q["quality_beta_ci_low"] > 0) | (q["quality_beta_ci_high"] < 0)).sum())
        print(f"[{task}] {len(q)} slopes, {n_ex} with intervals excluding zero", flush=True)
    quality_all, datasets_all = pd.concat(quality, ignore_index=True), pd.concat(datasets, ignore_index=True)
    quality_all.to_csv(a.analysis_dir / "spectral_quality_effects.csv", index=False)
    datasets_all.to_csv(a.analysis_dir / "spectral_quality_dataset_benefits.csv", index=False)
    (datasets_all
     .groupby(["task_type", "domain", "model_family", "recipe", "spectral_quality_tertile"], observed=True)
     .agg(mean_benefit_vs_none=("benefit_vs_none", "mean"), median_benefit_vs_none=("benefit_vs_none", "median"),
          n_datasets=("dataset", "nunique"), mean_models_per_dataset=("n_models", "mean"))
     .reset_index()
     .to_csv(a.analysis_dir / "spectral_quality_tertiles.csv", index=False))
    print(f"-> {a.analysis_dir}/spectral_quality_*.csv", flush=True)


if __name__ == "__main__":
    main()
