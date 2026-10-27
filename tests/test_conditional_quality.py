import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from scripts import analyze_prep_effects
from scripts.generate_prep_configs import (
    PRIMARY_ANALYSIS_EXCLUSIONS,
    PRIMARY_ANALYSIS_RECIPES,
    RECIPES,
)


def test_domain_adjusted_quality_slope_recovers_known_effect() -> None:
    quality = np.array([20, 30, 40, 50, 60, 70], dtype=float)
    domains = np.array(["A", "A", "A", "B", "B", "B"])
    domain_offset = np.where(domains == "B", 0.7, 0.0)
    frame = pd.DataFrame({
        "spectral_quality_proxy_db": quality,
        "domain": domains,
        "benefit_vs_none": 0.2 * (quality / 10.0) + domain_offset,
    })

    assert np.isclose(analyze_prep_effects._quality_slope(frame), 0.2)


def test_cluster_bootstrap_stays_identifiable_when_domains_are_omitted() -> None:
    frame = pd.DataFrame({
        "dataset": [f"d{i}" for i in range(12)],
        "spectral_quality_proxy_db": [20, 30, 40, 50, 60, 70, 25, 35, 45, 55, 65, 75],
        "domain": ["A"] * 6 + ["B"] * 6,
    })
    frame["benefit_vs_none"] = (
        0.15 * frame["spectral_quality_proxy_db"] / 10
        + frame["domain"].map({"A": 0.0, "B": 0.8})
    )

    low, high = analyze_prep_effects._bootstrap_quality_slope(frame, 200, seed=3)

    assert np.isclose(low, 0.15)
    assert np.isclose(high, 0.15)


def test_cluster_bootstrap_withholds_interval_for_tiny_pilot() -> None:
    frame = pd.DataFrame({
        "dataset": [f"d{i}" for i in range(7)],
        "spectral_quality_proxy_db": np.arange(7),
        "domain": ["A"] * 7,
        "benefit_vs_none": np.arange(7),
    })

    low, high = analyze_prep_effects._bootstrap_quality_slope(frame, 100, seed=2)

    assert np.isnan(low) and np.isnan(high)


def test_model_family_metadata_exactly_covers_curated_grid() -> None:
    models = json.loads((REPO_ROOT / "configs/models/curated_all.json").read_text())
    families = analyze_prep_effects._load_model_families(
        REPO_ROOT / "configs/models/model_metadata.json", models
    )

    assert set(families) == set(models)
    assert set(families.values()) == {
        "Chemometric",
        "Kernel methods",
        "Tree ensembles",
        "Deep learning",
        "Tabular foundation",
    }


def test_preprocessing_display_names_exactly_cover_recipe_grid() -> None:
    display_names = json.loads(
        (REPO_ROOT / "configs/preprocessing_display_names.json").read_text()
    )

    assert set(display_names) == set(RECIPES)


def test_fractional_crop_is_retained_but_excluded_from_primary_analysis() -> None:
    recipe = "crop_fp_sg_bc_vecnorm"
    assert recipe in RECIPES
    assert recipe in PRIMARY_ANALYSIS_EXCLUSIONS
    assert recipe not in PRIMARY_ANALYSIS_RECIPES
    assert set(PRIMARY_ANALYSIS_RECIPES) == set(RECIPES) - set(PRIMARY_ANALYSIS_EXCLUSIONS)
    assert analyze_prep_effects.RECIPE_NAMES == list(PRIMARY_ANALYSIS_RECIPES)

