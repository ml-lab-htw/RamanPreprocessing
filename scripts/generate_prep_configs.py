#!/usr/bin/env python3
"""Generate preprocessing-ablation config JSONs.

Standalone script: run directly, no orchestrator needed (config generation isn't a plotting
step, so it doesn't belong in ``PlotPipeline``).

    python scripts/generate_prep_configs.py

Writes one JSON config per recipe into ``configs/preprocessing_ablation_dl/``, following the
schema RamanBench's ``run_benchmark.py`` / ``config.py::load_config`` consumes. Recipe
definitions are the single source of truth below (``RECIPES``) — do not hand-edit the generated
JSON files; change ``RECIPES`` and regenerate.

Subsampling: ``configs/dataset_metadata.json`` is used to derive a compute-guard ``subsample``
block (max 10,000 samples / 2,000 features, matching raman_bench_paper's own OOM-guard values) for
every (dataset, target) key whose raw dataset exceeds either cap -- computed fresh from this
repo's own metadata, not copied from raman_bench_paper's hand-picked list (that list was tuned for
a different model roster and isn't necessarily the right cut for this study's grid).

Deliberately NOT reproduced: raman_bench_paper's ``exclude_targets``/``exclude_keys`` (skipping
specific degenerate/unlearnable targets before running at all). That list was hand-curated against
raman_bench_paper's own model roster and reasoning we haven't independently re-verified for this
study's different model grid (RamanPFN/TFMs/curated DL architectures) -- silently reusing it risks
dropping data that might behave differently under this grid. Instead this repo detects degenerate
runs post-hoc at Phase 4 aggregation (the DUMMY-baseline exact-match check documented in
docs/studies.md (Models) for the SANet/RamanTransformer collapse risk) rather than
pre-excluding at generation time -- costs more compute, buys an honest, data-driven exclusion
record instead of an inherited one.
"""

import argparse
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs" / "preprocessing_ablation_dl"
DATASET_METADATA_PATH = REPO_ROOT / "configs" / "dataset_metadata.json"

# Compute-guard thresholds, matching raman_bench_paper's own OOM-guard values
# (predictions.py::_maybe_subsample defaults to max_samples=10_000 if unset).
SUBSAMPLE_MAX_SAMPLES = 10_000
SUBSAMPLE_MAX_FEATURES = 2_000


def _derive_subsample_keys():
    """Every (dataset, target) key whose raw dataset exceeds the compute-guard caps.

    Derived fresh from configs/dataset_metadata.json (this repo's own 77-dataset stats), not
    copied from raman_bench_paper's hand-picked list -- see module docstring.
    """
    with open(DATASET_METADATA_PATH) as f:
        meta = json.load(f)
    keys = []
    for dataset_id, stats in sorted(meta.items()):
        if stats["n_samples"] > SUBSAMPLE_MAX_SAMPLES or stats["n_features"] > SUBSAMPLE_MAX_FEATURES:
            n_targets = stats.get("n_targets", 1)
            keys.extend(f"{dataset_id}_{t}" for t in range(n_targets))
    return keys

# ---------------------------------------------------------------------------
# Recipe definitions — single source of truth.
# ---------------------------------------------------------------------------
# Each recipe is a dict of:
#   "preprocessing": flat step_key -> bool (RamanBench's config.py preprocessing field)
#   "preprocessing_params": optional param_name -> value overrides (config-level, Task 1)
#
# "augmentation" is held True in every recipe (matching the raman_bench_paper reference grid's
# _comment_augmentation: augmentation is the v1_default setting for the DL models this grid
# targets, and the ablation is meant to vary only the conditioning steps, not silently disable
# augmentation for every arm except "all").
_AUG = {"augmentation": True}

RECIPES = {
    # --- reference grid, copied from raman_bench_paper/configs/preprocessing_ablation_dl/ ---
    "none": {"preprocessing": {**_AUG}},
    "sg": {"preprocessing": {**_AUG, "denoising": True}},
    "bc": {"preprocessing": {**_AUG, "baseline_correction": True}},
    "snv": {"preprocessing": {**_AUG, "snv": True}},
    "msc": {"preprocessing": {**_AUG, "msc": True}},
    "stdscale": {"preprocessing": {**_AUG, "standard_scaling": True}},
    "bc_sg": {"preprocessing": {**_AUG, "baseline_correction": True, "denoising": True}},
    "bc_snv": {"preprocessing": {**_AUG, "baseline_correction": True, "snv": True}},
    "bc_sg_snv": {
        "preprocessing": {**_AUG, "baseline_correction": True, "denoising": True, "snv": True}
    },
    "bc_sg_msc": {
        "preprocessing": {**_AUG, "baseline_correction": True, "denoising": True, "msc": True}
    },
    "all": {
        "preprocessing": {
            **_AUG,
            "cosmic_ray_removal": True,
            "baseline_correction": True,
            "denoising": True,
            "msc": True,
            "snv": True,
            "standard_scaling": True,
        }
    },
    # --- new recipes from the literature-search shortlist (the paper #4) ---
    "airpls_snv": {"preprocessing": {**_AUG, "airpls": True, "snv": True}},
    "arpls_snv": {"preprocessing": {**_AUG, "arpls": True, "snv": True}},
    "emsc": {"preprocessing": {**_AUG, "emsc": True}},
    "sg_rubberband_snv": {
        "preprocessing": {**_AUG, "denoising": True, "rubberband": True, "snv": True}
    },
    "wavelet_bc_snv": {
        "preprocessing": {**_AUG, "wavelet_denoise": True, "baseline_correction": True, "snv": True}
    },
    "sg_d1_snv": {"preprocessing": {**_AUG, "derivative": True, "snv": True}},
    "sg_d2_snv": {
        "preprocessing": {**_AUG, "derivative": True, "snv": True},
        # Only field distinguishing this from sg_d1_snv: overrides the derivative step's
        # default order (1) to 2. Requires Task 1's preprocessing_params mechanism.
        "preprocessing_params": {"prep_deriv_order": 2, "prep_deriv_wl": 15},
    },
    "crop_fp_sg_bc_vecnorm": {
        "preprocessing": {
            **_AUG,
            "crop": True,
            "denoising": True,
            "baseline_correction": True,
            "vecnorm": True,
        }
    },
    "gcu_lvse": {"preprocessing": {**_AUG, "gcu": True, "lvse": True}},
    # --- standalone single-step recipes added 2026-09-22 (docs/studies.md (Study 1)) ---
    # cosmic_ray_removal was previously only ever bundled inside "all"; never tested in isolation.
    "crr_snv": {"preprocessing": {**_AUG, "cosmic_ray_removal": True, "snv": True}},
    # gcu_lvse's two components split out so each step's individual effect is attributable
    # (gcu_lvse itself is kept, unchanged, as an addition not a replacement).
    "gcu": {"preprocessing": {**_AUG, "gcu": True}},
    "lvse": {"preprocessing": {**_AUG, "lvse": True}},
    "prep_ensemble": {
        "preprocessing": {**_AUG},
        "preprocessing_params": {
            "prep_ensemble_enabled": True,
            "prep_ensemble_blocks": [
                {"snv": True},
                {"emsc": True},
                {"airpls": True, "snv": True},
                {"snv": False},  # raw block (all steps off) -- the ensemble's "no-op" arm
            ],
        },
    },
}

# Exclude crop_fp_sg_bc_vecnorm from primary analysis (uses fractional indices, not physical intervals)
PRIMARY_ANALYSIS_EXCLUSIONS = ["crop_fp_sg_bc_vecnorm"]
PRIMARY_ANALYSIS_RECIPES = {k: v for k, v in RECIPES.items() if k not in PRIMARY_ANALYSIS_EXCLUSIONS}

_BASE_CONFIG = {
    # Study 1's *active* scope: a fixed 100-target/42-dataset subset as of 2026-09-25
    # (docs/studies.md (Study 1)'s addendum; see also
    # configs/datasets/study1_100target_manifest.json for the selection rationale --
    # GPU-capacity bound + RamanBench PR #56's trivial/not-learnable exclusions),
    # narrower than the full study universe (regression_all/classification_all.json,
    # curated_all.json, 21 models x 77 datasets), which remain the source-of-truth
    # definitions used elsewhere (README model-grid counts, paper \numModels, Study 4/5,
    # dataset audits). The earlier 64-dataset/134-target *_study1_active.json scope is
    # superseded, not deleted. This scope trims the model roster to 15 (see
    # ../models/study1_active.json for the full rationale pointer) -- revisit once the
    # small-N study is scoped and the TabICLv2 PR lands.
    "datasets_regression": "../datasets/regression_study1_100target.json",
    "datasets_classification": "../datasets/classification_study1_100target.json",
    "test_size": 0.2,
    "n_repetitions": 3,
    "cache_dir": ".cache/raman_preprocessing",
    "models": "../models/study1_active.json",
    "autogluon_time_limit": 14400,
    "autogluon_presets": "extreme_quality",
    "optimize": False,
    "ensemble": False,
    "min_samples_per_class": 9,
    "group_regression_splits": True,
    # Explicit, not relying on RamanBenchmark's own default (also True) -- made
    # explicit 2026-08-27 after a dataset-cache-stampede incident (see
    # docs/reproduction.md) where a cold, concurrent load of acid_species/
    # microgel_size targets silently fell back past the mirror to the original RWTH
    # host (a raman_data bug, not a mirror-config gap -- see that doc section for the
    # full root cause) -- stating this here removes any doubt about intent regardless.
    "use_mirror": True,
    "mirror_repo": "HTW-KI-Werkstatt/RamanBench",
}

# Pilot: seed 0 only, a 16-dataset subset spanning all 7 (domain, task_type) combinations
# present in dataset_metadata.json (size-diverse within each: smallest/median/largest),
# excluding datasets flagged degenerate/collapse-risk in docs/studies.md (Models)
# (diabetes_skin_*, microplastics_weathered). Purpose: sanity-check real per-run timing and
# failure rates before committing to the full ~2,660-compute-hour, 159,705-run grid.
PILOT_OVERRIDES = {
    "datasets_regression": "../datasets/regression_pilot.json",
    "datasets_classification": "../datasets/classification_pilot.json",
    "n_repetitions": 1,
}


def build_config(recipe_name, recipe, subsample_keys, pilot):
    cfg = dict(_BASE_CONFIG)
    if pilot:
        cfg.update(PILOT_OVERRIDES)
    prefix = "pilot_prep" if pilot else "prep"
    cfg["output_dir"] = f"results/{prefix}_{recipe_name}"
    cfg["preprocessing"] = recipe["preprocessing"]
    if "preprocessing_params" in recipe:
        cfg["preprocessing_params"] = recipe["preprocessing_params"]
    if subsample_keys:
        cfg["subsample"] = {
            "max_samples": SUBSAMPLE_MAX_SAMPLES,
            "max_features": SUBSAMPLE_MAX_FEATURES,
            "combinations": {"*": subsample_keys},
        }
    return cfg


def _generate(pilot, out_dir, subsample_keys):
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, recipe in RECIPES.items():
        cfg = build_config(name, recipe, subsample_keys, pilot=pilot)
        out_path = out_dir / f"{name}.json"
        out_path.write_text(json.dumps(cfg, indent=4) + "\n")
        print(f"wrote {out_path.relative_to(REPO_ROOT)}")


def main():
    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    subsample_keys = _derive_subsample_keys()
    print(f"{len(subsample_keys)} (dataset, target) keys exceed the compute-guard caps "
          f"(>{SUBSAMPLE_MAX_SAMPLES} samples or >{SUBSAMPLE_MAX_FEATURES} features) -- "
          f"subsample block applied to all of them for every model.\n")

    _generate(pilot=False, out_dir=CONFIG_DIR, subsample_keys=subsample_keys)
    print(f"\n{len(RECIPES)} full-grid recipe configs generated in {CONFIG_DIR.relative_to(REPO_ROOT)}/.")

    pilot_dir = REPO_ROOT / "configs" / "preprocessing_ablation_dl_pilot"
    _generate(pilot=True, out_dir=pilot_dir, subsample_keys=subsample_keys)
    print(f"{len(RECIPES)} pilot recipe configs generated in {pilot_dir.relative_to(REPO_ROOT)}/.")


if __name__ == "__main__":
    main()
