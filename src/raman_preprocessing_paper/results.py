"""Paths, loaders and formatting helpers for the published analysis outputs.

The notebooks in ``notebooks/`` read every number and figure from the CSVs listed in
``ANALYSIS_DIRS`` and ``FOLD_SCORES``, named after the paper's sections; nothing is refitted.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS = REPO_ROOT / "results"
CONFIGS = REPO_ROOT / "configs"

# Folder names follow the paper (Methods, Results and the ESI); every folder holds the per-fold
# scores it was computed from (``fold_scores.csv.gz``) and its analysis outputs.
ANALYSIS_DIRS = {
    # Main grid: subject-grouped folds (the paper's primary results)
    "main_grid": RESULTS / "main_grid" / "analysis",
    "main_grid_exclude_collapsed": RESULTS / "main_grid" / "analysis_exclude_collapsed",
    "native_effects": RESULTS / "main_grid" / "native_effects",
    "sers_sensitivity": RESULTS / "main_grid" / "sers_sensitivity",
    "provider_preprocessed_sensitivity": RESULTS / "main_grid" / "provider_preprocessed_sensitivity",
    # Design checks of the main grid (ESI)
    "per_spectrum_split": RESULTS / "design_checks" / "per_spectrum_split" / "analysis",
    "tuned_models": RESULTS / "design_checks" / "tuned_models" / "analysis",
    "physical_units": RESULTS / "design_checks" / "physical_units" / "analysis",
    "airpls_reference_trees": RESULTS / "design_checks" / "airpls_reference_trees" / "analysis",
    # Robustness checks
    "parameter_sweep": RESULTS / "parameter_sweep" / "analysis",
    "parameter_sweep_split_matched": RESULTS / "parameter_sweep" / "split_matched",
    "airpls_check": RESULTS / "parameter_sweep" / "airpls_check",
    "parameter_selection": RESULTS / "parameter_selection" / "analysis",
    "tiny_datasets": RESULTS / "tiny_datasets" / "analysis",
    "tiny_datasets_repeats": RESULTS / "tiny_datasets" / "repeat_variance",
    "replicate_averaging": RESULTS / "spectral_quality" / "replicate_averaging" / "analysis",
    "cross_instrument_averaging": RESULTS / "spectral_quality" / "cross_instrument_averaging" / "analysis",
    "region_and_family_checks": RESULTS / "region_and_family_checks" / "analysis",
    "microgel_region": RESULTS / "region_and_family_checks" / "microgel_region" / "analysis",
    "compute": RESULTS / "compute",
}

# Per-fold scores behind each part of the paper (one row per outer test fold of every fit).
FOLD_SCORES = {
    "main_grid": RESULTS / "main_grid" / "fold_scores.csv.gz",
    "per_spectrum_split": RESULTS / "design_checks" / "per_spectrum_split" / "fold_scores.csv.gz",
    "tuned_models": RESULTS / "design_checks" / "tuned_models" / "arm_fold_scores.csv.gz",
    "physical_units": RESULTS / "design_checks" / "physical_units" / "arm_fold_scores.csv.gz",
    "airpls_reference_trees": RESULTS / "design_checks" / "airpls_reference_trees" / "fold_scores.csv.gz",
    "parameter_sweep": RESULTS / "parameter_sweep" / "fold_scores.csv.gz",
    "parameter_sweep_method_alone": RESULTS / "parameter_sweep" / "method_alone_fold_scores.csv.gz",
    "tiny_datasets": RESULTS / "tiny_datasets" / "fold_scores.csv.gz",
    "tiny_datasets_repeats_1_to_9": RESULTS / "tiny_datasets" / "fold_scores_repeats_1_to_9.csv.gz",
    "replicate_averaging": RESULTS / "spectral_quality" / "replicate_averaging" / "scores.csv.gz",
    "cross_instrument_averaging": RESULTS / "spectral_quality" / "cross_instrument_averaging" / "scores.csv.gz",
    "region_and_family_checks": RESULTS / "region_and_family_checks" / "fold_scores.csv.gz",
}

STRATA = ["regression", "classification"]


def load(part: str, name: str, **kwargs) -> pd.DataFrame:
    """Read ``<analysis dir of part>/<name>.csv``."""
    return pd.read_csv(ANALYSIS_DIRS[part] / f"{name}.csv", **kwargs)


def fold_scores(part: str, **kwargs) -> pd.DataFrame:
    """Per-fold scores of every fit behind ``part`` (see ``FOLD_SCORES``)."""
    return pd.read_csv(FOLD_SCORES[part], low_memory=False, **kwargs)


def figure(part: str, name: str) -> Path:
    """Path of a figure written by the part's plot script."""
    return ANALYSIS_DIRS[part] / "figures" / f"{name}.png"


def model_names() -> dict[str, str]:
    """Model key -> label used in the paper (mathtext ``$k$NN`` rendered as ``kNN``)."""
    names = json.loads((CONFIGS / "model_display_names.json").read_text())
    return {k: v.replace("$k$", "k") for k, v in names.items() if not k.startswith("_")}


def model_families() -> dict[str, str]:
    meta = json.loads((CONFIGS / "models" / "model_metadata.json").read_text())
    return {k: v["family"] for k, v in meta.items() if isinstance(v, dict) and "family" in v}


def ci(mean: float, lo: float, hi: float, digits: int = 2) -> str:
    """Format ``mean (lo--hi)`` the way the paper reports intervals."""
    if pd.isna(lo) or pd.isna(hi):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ({lo:.{digits}f} to {hi:.{digits}f})"
