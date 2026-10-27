#!/usr/bin/env python3
"""Generate configs + jobspec for the microgel fingerprint-region study.

The study measures fingerprint-region effects across 20 recipes and 9 CPU models.
Arm A: recipes on raw global + fingerprint (preprocessing × fingerprint).
Arm B: none recipe on all provider-preprocessed variants (baseline).
Arm C (deferred): all recipes on all provider-preprocessed variants.

Standalone:
    python scripts/generate_microgel_fingerprint_study_configs.py --jobspec out.txt
    python scripts/generate_microgel_fingerprint_study_configs.py --jobspec out.txt --arms A C --seeds 0 1 2

Writes: configs/microgel_fp_study/<recipe>.json (one per recipe)
        <jobspec> with lines: configs/microgel_fp_study/<recipe>.json <model> <seeds> <key>
"""

import argparse
import json
from pathlib import Path
from typing import Optional, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs" / "microgel_fp_study"
DATASET_METADATA_PATH = REPO_ROOT / "configs" / "dataset_metadata.json"


def load_recipes_and_base_config():
    """Load PRIMARY_ANALYSIS_RECIPES and _BASE_CONFIG from generate_prep_configs.py."""
    import sys
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from generate_prep_configs import PRIMARY_ANALYSIS_RECIPES, RECIPES, _BASE_CONFIG
    return PRIMARY_ANALYSIS_RECIPES, RECIPES, _BASE_CONFIG


def build_microgel_config(recipe_name, recipe, base_config):
    """Build one config for the microgel fingerprint study."""
    cfg = dict(base_config)
    cfg["datasets_regression"] = "../datasets/microgel_fp_regression.json"
    cfg["datasets_classification"] = "../datasets/microgel_fp_classification.json"
    cfg["output_dir"] = f"results/microgel_fp_{recipe_name}"
    cfg["preprocessing"] = recipe["preprocessing"]
    if "preprocessing_params" in recipe:
        cfg["preprocessing_params"] = recipe["preprocessing_params"]
    # Microgel is tiny (235 samples) — no subsample block needed
    # Shorter time limit: the models fit fast here
    cfg["autogluon_time_limit"] = 3600
    # More seeds — microgel is a single target, so this tightens CIs
    cfg["n_repetitions"] = 5
    return cfg


def target_keys_by_arm():
    """Return the target keys for each arm."""
    with open(DATASET_METADATA_PATH) as f:
        meta = json.load(f)

    # The benchmark runner takes a *target key*, not a dataset ID.  These
    # microgel variants each have one regression target, hence the ``_0``.
    # Omitting this suffix silently creates a no-op job (the runner reports an
    # unknown dataset key and exits successfully), so validate it here rather
    # than relying on Slurm exit status.
    raw_keys = ["microgel_size_raw_global_0", "microgel_size_raw_fingerprint_0"]

    # Non-raw variants: the provider's preprocessing
    non_raw = [
        k for k in meta.keys()
        if k.startswith("microgel_size_") and not k.endswith("_synthesis")
        and "raw" not in k
    ]

    # Arm B: none recipe × all provider-preprocessed
    provider_keys = [f"{dataset_id}_0" for dataset_id in sorted(non_raw)]

    # Arm C: recipes on provider-preprocessed (not doing, but structure it)
    # (C has the same provider_keys as B, just applies more recipes)

    return {
        "A": raw_keys,
        "B": provider_keys,
        "C": provider_keys,  # placeholder for future use
    }


def generate_configs():
    """Generate the 20 recipe configs."""
    recipes, all_recipes, base_config = load_recipes_and_base_config()

    CONFIG_DIR.mkdir(parents=True, exist_ok=True)

    count = 0
    for recipe_name in recipes:
        recipe = all_recipes[recipe_name]
        cfg = build_microgel_config(recipe_name, recipe, base_config)
        out_path = CONFIG_DIR / f"{recipe_name}.json"
        out_path.write_text(json.dumps(cfg, indent=4) + "\n")
        print(f"wrote {out_path.relative_to(REPO_ROOT)}")
        count += 1

    print(f"\n{count} microgel fingerprint-study configs written to {CONFIG_DIR.relative_to(REPO_ROOT)}/")


def write_jobspec(jobspec_path, arms, seeds):
    """Write a jobspec file with the specified arms and seeds."""
    recipes, _, _ = load_recipes_and_base_config()
    arm_keys = target_keys_by_arm()

    # Verify arms
    invalid = [a for a in arms if a not in arm_keys]
    if invalid:
        raise ValueError(f"Invalid arms: {invalid}. Choose from {list(arm_keys.keys())}")

    # PCALDA is classification-only; every target in this study is regression.
    # Do not emit no-op jobs, because Slurm will mark them successful.
    all_models = ["PLS", "PCR", "RIDGE", "KNN", "SVM", "RF", "GBM", "XGB"]

    seed_csv = ",".join(seeds)
    lines = []

    # Arm A: recipes on raw (raw_global, raw_fingerprint)
    if "A" in arms:
        for recipe in recipes:
            for key in arm_keys["A"]:
                lines.append(f"configs/microgel_fp_study/{recipe}.json PLS {seed_csv} {key}\n")
                # Emit all models, not just PLS (PLS first for determinism)
                for model in all_models[1:]:
                    lines.append(f"configs/microgel_fp_study/{recipe}.json {model} {seed_csv} {key}\n")

    # Arm B: none recipe on provider-preprocessed (baseline)
    if "B" in arms:
        recipe = "none"
        for key in arm_keys["B"]:
            lines.append(f"configs/microgel_fp_study/{recipe}.json PLS {seed_csv} {key}\n")
            for model in all_models[1:]:
                lines.append(f"configs/microgel_fp_study/{recipe}.json {model} {seed_csv} {key}\n")

    # Arm C: all recipes on provider-preprocessed (deferred)
    if "C" in arms:
        for recipe in recipes:
            if recipe == "none":
                continue  # Avoid duplicating B
            for key in arm_keys["C"]:
                lines.append(f"configs/microgel_fp_study/{recipe}.json PLS {seed_csv} {key}\n")
                for model in all_models[1:]:
                    lines.append(f"configs/microgel_fp_study/{recipe}.json {model} {seed_csv} {key}\n")

    jobspec_path.parent.mkdir(parents=True, exist_ok=True)
    jobspec_path.write_text("".join(lines))
    try:
        rel_path = jobspec_path.relative_to(REPO_ROOT)
    except ValueError:
        # Absolute path; use as-is
        rel_path = jobspec_path
    print(f"\nwrote jobspec: {rel_path} ({len(lines)} tasks)")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--jobspec", type=Path, help="write jobspec after generating configs")
    parser.add_argument("--arms", nargs="+", choices=("A", "B", "C"), default=("A", "B"),
                        help="which arms to include in the jobspec (A=recipes×raw, B=none×provider-prep, C=recipes×provider-prep)")
    parser.add_argument("--seeds", nargs="+", default=["0", "1", "2", "3", "4"],
                        help="seed indices (default 0-4)")
    args = parser.parse_args()

    generate_configs()

    if args.jobspec:
        write_jobspec(args.jobspec, list(args.arms), args.seeds)


if __name__ == "__main__":
    main()
