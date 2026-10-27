"""Paths, loaders and formatting helpers for the published analysis outputs.

The notebooks in ``notebooks/`` read every number and figure from the CSVs listed in
``ANALYSIS_DIRS``; nothing is refitted.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS = REPO_ROOT / "results"
CONFIGS = REPO_ROOT / "configs"

ANALYSIS_DIRS = {
    "study1": RESULTS / "kfold" / "v1" / "analysis" / "study1",
    "study1_exclude_collapsed": RESULTS / "kfold" / "v1" / "analysis" / "study1_exclude_collapsed",
    "study1_sers": RESULTS / "kfold" / "v1" / "analysis" / "study1_sers_sensitivity",
    "study2": RESULTS / "analysis" / "kfold_param_ablation",
    "study2_split_matched": RESULTS / "analysis" / "kfold_param_ablation_split_matched",
    "study2_isolated": RESULTS / "analysis" / "kfold_param_ablation_isolated31",
    "study8": RESULTS / "analysis" / "param_hpo_generalization",
    "airpls_check": RESULTS / "analysis" / "airpls_correction_check",
    "study3c_i": RESULTS / "replicate_averaging" / "analysis_fullmatrix",
    "study3c_ii": RESULTS / "cross_instrument_averaging" / "analysis",
    "study4a": RESULTS / "analysis" / "microgel_fp",
    "study5": RESULTS / "kfold" / "study5" / "analysis" / "main",
    "study9": RESULTS / "kfold" / "study9" / "analysis",
    "study9_repeats": RESULTS / "kfold" / "study9" / "analysis_repeat_variance",
    "compute": RESULTS / "analysis",
}

STRATA = ["regression", "multiclass", "binary"]


def load(study: str, name: str, **kwargs) -> pd.DataFrame:
    """Read ``<analysis dir of study>/<name>.csv``."""
    return pd.read_csv(ANALYSIS_DIRS[study] / f"{name}.csv", **kwargs)


def figure(study: str, name: str) -> Path:
    """Path of a figure written by the study's plot script."""
    return ANALYSIS_DIRS[study] / "figures" / f"{name}.png"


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
