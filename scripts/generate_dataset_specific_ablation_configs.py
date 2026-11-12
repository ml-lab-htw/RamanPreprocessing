#!/usr/bin/env python3
"""Generate the CPU-only dataset-specific natural-experiment suite.

This is the runnable, within-dataset portion of the evidence catalogue in
docs/studies.md (Study 5).  It deliberately does not claim
cross-instrument, cross-patient, cross-laboratory, or matched-sample transfer:
those require identifiers that the standard RamanBench target interface does
not currently expose.

Generation never submits jobs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from generate_prep_configs import (  # noqa: E402
    PRIMARY_ANALYSIS_RECIPES,
    RECIPES,
    SUBSAMPLE_MAX_FEATURES,
    SUBSAMPLE_MAX_SAMPLES,
    _BASE_CONFIG,
    _derive_subsample_keys,
)

CONFIG_DIR = REPO_ROOT / "configs" / "dataset_specific_ablation"
DATASET_DIR = REPO_ROOT / "configs" / "datasets"
METADATA_PATH = REPO_ROOT / "configs" / "dataset_metadata.json"
MODEL_PATH = REPO_ROOT / "configs" / "models" / "cpu_only.json"
MANIFEST_PATH = CONFIG_DIR / "manifest.json"
TARGET_PATH = DATASET_DIR / "dataset_specific_ablation_targets.json"
REGRESSION_PATH = DATASET_DIR / "dataset_specific_ablation_regression.json"
CLASSIFICATION_PATH = DATASET_DIR / "dataset_specific_ablation_classification.json"


# These families can be evaluated safely as ordinary within-dataset preprocessing
# comparisons with the current RamanBench interface.  ``comparison_level`` states
# the strongest relationship supported *without* additional sample identifiers.
FAMILIES: dict[str, dict] = {
    "bioprocess_instruments": {
        "datasets": [
            "bioprocess_analytes_anton_532",
            "bioprocess_analytes_anton_785",
            "bioprocess_analytes_kaiser",
            "bioprocess_analytes_metrohm",
            "bioprocess_analytes_mettler_toledo",
            "bioprocess_analytes_tec5",
            "bioprocess_analytes_timegate",
            "bioprocess_analytes_tornado",
        ],
        "comparison_level": "related_instrument_domains",
        "later_requirement": "verify shared physical-solution IDs before paired or transfer claims",
    },
    "adenine_sers_substrates": {
        "datasets": [
            "adenine_colloidal_gold",
            "adenine_colloidal_silver",
            "adenine_solid_gold",
            "adenine_solid_silver",
        ],
        "comparison_level": "substrate_cells_unpaired",
        "later_requirement": "laboratory and physical-sample IDs for interlaboratory generalization",
    },
    "cancer_cell_functionalizations": {
        "datasets": ["cancer_cell_(cooh)2", "cancer_cell_cooh", "cancer_cell_nh2"],
        "comparison_level": "functionalization_domains_unpaired",
        "later_requirement": "conditioned-media IDs for synchronized splits and multi-view fusion",
    },
    "ecoli_instrument_matrix": {
        "datasets": [
            "kaiser_ecoli_fermentation",
            "kaiser_ecoli_fermentation_supernatant",
            "tg_ecoli_fermentation",
            "tg_ecoli_fermentation_supernatant",
        ],
        "comparison_level": "instrument_by_matrix_domains",
        "later_requirement": "shared sampling-time IDs for paired 2x2 analysis",
    },
    "ecoli_metabolite_variants": {
        "datasets": ["ecoli_metabolites", "ecoli_metabolites_dig4bio"],
        "comparison_level": "related_dataset_variants",
        "later_requirement": "audit variant provenance and shared sample identities",
    },
    "acid_titrations": {
        "datasets": [
            "acetic_acid_species",
            "citric_acid_species",
            "formic_acid_species",
            "itaconic_acid_species",
            "levulinic_acid_species",
            "succinic_acid_species",
        ],
        "comparison_level": "related_chemical_systems",
        "later_requirement": "retain target/dataset as the inferential unit; do not pseudo-replicate acids",
    },
    "sugar_snr": {
        "datasets": ["sugar_mixtures_high_snr", "sugar_mixtures_low_snr"],
        "comparison_level": "acquisition_domains_unbalanced",
        "later_requirement": "mixture/well IDs and replicate balancing for a controlled SNR claim",
    },
    "hair_dyes_source_pipeline": {
        "datasets": ["hair_dyes_sers"],
        "comparison_level": "within_dataset",
        "later_requirement": "commercial-product IDs for unseen-product generalization",
    },
    "mlrod_field_conditions": {
        "datasets": ["mlrod"],
        "comparison_level": "within_dataset",
        "later_requirement": "dust, orientation, and specimen metadata for condition-stratified effects",
    },
    "head_neck_multiview": {
        "datasets": ["head_neck_cancer"],
        "comparison_level": "within_dataset",
        "later_requirement": "patient, biofluid, and native/dried identifiers for multiview analysis",
    },
    "medical_sers_serum": {
        "datasets": ["serum_alzheimer_disease", "serum_prostate_cancer"],
        "comparison_level": "related_disease_datasets",
        "later_requirement": "raw nanoparticle background/reference spectra for subtraction ablation",
    },
}


# Families left out of the family check; analyze_study5_kfold.drop_excluded_families drops their folds.
EXCLUDED_FAMILIES = {
    "families": ["ecoli_instrument_matrix", "cancer_cell_functionalizations", "head_neck_multiview"],
    "reason": 'Their datasets are removed from the benchmark as provider-preprocessed, so they are left out of the family check too.',
}

# Catalogue candidates that cannot enter this checkout's runnable suite yet.
BLOCKED_CANDIDATES = {
    "gasoline_instrument_pair": {
        "reason": "same-sample benchtop/handheld datasets are absent from current dataset metadata",
        "needed": ["both datasets", "sample IDs", "axis-alignment protocol"],
    },
    "diabetes_anatomical_sites": {
        "reason": "standard interface does not expose participant IDs; random rows would leak subjects",
        "datasets": [
            "diabetes_skin_ear_lobe",
            "diabetes_skin_inner_arm",
            "diabetes_skin_thumbnail",
            "diabetes_skin_vein",
        ],
        "needed": ["participant IDs", "synchronized participant-level splits"],
    },
    "unverified_source_regions": {
        "reason": "no exact source-defined input interval is available for the remaining datasets",
        "needed": ["exact source bounds", "stated scientific purpose", "axis coverage audit"],
    },
    "source_background_subtraction": {
        "reason": "raw background/reference spectra are not represented by the standard target interface",
        "needed": ["reference spectra", "fold-safe subtraction implementation"],
    },
    "cross_dataset_transfer_and_fusion": {
        "reason": "standard benchmark runner trains and tests within one target dataset",
        "needed": ["group-aware split API", "aligned sample IDs", "transfer/fusion runner"],
    },
}


# Exact source intervals and their deterministic resolution on the cached RamanBench axes.
# Bounds are inclusive in physical units. The transforms accept half-open fractional-index
# intervals, hence ``end_index_exclusive``. These are dataset-specific axis resolutions, not
# generic fingerprint-region guesses.
VERIFIED_REGIONS = {
    "sugar_input_400_1800": {
        "purpose": "model_input_region",
        "datasets": ["sugar_mixtures_high_snr", "sugar_mixtures_low_snr"],
        "requested_cm1": [400.0, 1800.0],
        "n_features": 2000,
        "start_index": 74,
        "end_index_exclusive": 591,
        "resolved_cm1": [403.1953, 1799.8973],
        "start_frac": 0.037,
        "end_frac": 0.2955,
        "selection_rule": "retain measured channels with Raman shift >=400 and <=1800 cm^-1",
    },
    "lange_msc_fit_1500_2000": {
        "purpose": "msc_coefficient_fit_region_full_spectrum_output",
        "datasets": ["bioprocess_substrates"],
        "requested_cm1": [1500.0, 2000.0],
        "n_features": 1870,
        "start_index": 544,
        "end_index_exclusive": 835,
        "resolved_cm1": [1501.32, 1999.94],
        "start_frac": 0.2909090909090909,
        "end_frac": 0.446524064171123,
        "selection_rule": "fit MSC coefficients on measured channels >=1500 and <=2000 cm^-1; correct the full spectrum",
    },
}


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=4) + "\n")


def _validate_and_flatten(metadata: dict[str, dict]) -> tuple[list[str], list[dict]]:
    missing = sorted(
        dataset
        for family in FAMILIES.values()
        for dataset in family["datasets"]
        if dataset not in metadata
    )
    if missing:
        raise ValueError(f"Dataset-specific suite references missing metadata keys: {missing}")

    datasets: list[str] = []
    rows: list[dict] = []
    seen: set[str] = set()
    for family_name, family in FAMILIES.items():
        for dataset in family["datasets"]:
            if dataset in seen:
                raise ValueError(f"Dataset {dataset!r} appears in more than one family")
            seen.add(dataset)
            datasets.append(dataset)
            stats = metadata[dataset]
            rows.append({
                "family": family_name,
                "dataset_id": dataset,
                "task_type": stats["task_type"],
                "n_samples": stats["n_samples"],
                "n_features": stats["n_features"],
                "n_targets": stats["n_targets"],
                "comparison_level": family["comparison_level"],
            })
    return datasets, rows


def generate() -> dict:
    metadata = json.loads(METADATA_PATH.read_text())
    datasets, selection_table = _validate_and_flatten(metadata)
    generic_targets = [
        f"{dataset}_{i}" for dataset in datasets for i in range(metadata[dataset]["n_targets"])
    ]
    auxiliary_datasets = ["bioprocess_substrates"]
    missing_auxiliary = sorted(set(auxiliary_datasets) - set(metadata))
    if missing_auxiliary:
        raise ValueError(f"Verified-region datasets missing from metadata: {missing_auxiliary}")
    all_datasets = datasets + auxiliary_datasets
    targets = [
        f"{dataset}_{i}"
        for dataset in all_datasets
        for i in range(metadata[dataset]["n_targets"])
    ]
    regression = [d for d in all_datasets if metadata[d]["task_type"] == "Regression"]
    classification = [d for d in datasets if metadata[d]["task_type"] == "Classification"]
    subsample_keys = sorted(set(_derive_subsample_keys()) & set(targets))

    _write_json(TARGET_PATH, targets)
    _write_json(REGRESSION_PATH, regression)
    _write_json(CLASSIFICATION_PATH, classification)

    manifest_variants = []

    def write_variant(name: str, preprocessing: dict, params: dict | None, output_dir: str) -> None:
        cfg = dict(_BASE_CONFIG)
        cfg.update({
            "datasets_regression": "../datasets/dataset_specific_ablation_regression.json",
            "datasets_classification": "../datasets/dataset_specific_ablation_classification.json",
            "models": "../models/cpu_only.json",
            "output_dir": output_dir,
            "autogluon_time_limit": 3600,
            "n_repetitions": 3,
            "preprocessing": preprocessing,
        })
        if params:
            cfg["preprocessing_params"] = params
        if subsample_keys:
            cfg["subsample"] = {
                "max_samples": SUBSAMPLE_MAX_SAMPLES,
                "max_features": SUBSAMPLE_MAX_FEATURES,
                "combinations": {"*": subsample_keys},
            }
        _write_json(CONFIG_DIR / f"{name}.json", cfg)

    for name, recipe in PRIMARY_ANALYSIS_RECIPES.items():
        write_variant(name, recipe["preprocessing"], recipe.get("preprocessing_params"),
                      f"results/dsabl_{name}")
        manifest_variants.append({
            "name": name,
            "group": "fixed_recipe",
            "phase": 1,
            "target_keys": generic_targets,
        })

    sugar_region = VERIFIED_REGIONS["sugar_input_400_1800"]
    sugar_keys = [
        f"{dataset}_{i}"
        for dataset in sugar_region["datasets"]
        for i in range(metadata[dataset]["n_targets"])
    ]
    for recipe_name, recipe in PRIMARY_ANALYSIS_RECIPES.items():
        base_params = dict(recipe.get("preprocessing_params", {}))
        global_name = f"sugar_global__{recipe_name}"
        write_variant(global_name, recipe["preprocessing"], base_params,
                      f"results/dsregion_{global_name}")
        manifest_variants.append({
            "name": global_name,
            "group": "sugar_global_vs_400_1800",
            "phase": 2,
            "region_arm": "global",
            "base_recipe": recipe_name,
            "target_keys": sugar_keys,
        })

        region_name = f"sugar_400_1800__{recipe_name}"
        region_preprocessing = dict(recipe["preprocessing"])
        region_preprocessing["crop"] = True
        region_params = dict(base_params)
        region_params.update({
            "prep_crop_start_frac": sugar_region["start_frac"],
            "prep_crop_end_frac": sugar_region["end_frac"],
        })
        write_variant(region_name, region_preprocessing, region_params,
                      f"results/dsregion_{region_name}")
        manifest_variants.append({
            "name": region_name,
            "group": "sugar_global_vs_400_1800",
            "phase": 2,
            "region_arm": "400_1800",
            "base_recipe": recipe_name,
            "target_keys": sugar_keys,
        })

    lange_region = VERIFIED_REGIONS["lange_msc_fit_1500_2000"]
    lange_keys = [
        f"bioprocess_substrates_{i}"
        for i in range(metadata["bioprocess_substrates"]["n_targets"])
    ]
    lange_variants = [
        ("lange_none", {"augmentation": True}, {}, "none"),
        ("lange_msc_full", {"augmentation": True, "msc": True}, {}, "msc_full"),
        ("lange_msc_1500_2000", {"augmentation": True, "msc": True}, {
            "prep_msc_start_frac": lange_region["start_frac"],
            "prep_msc_end_frac": lange_region["end_frac"],
        }, "msc_1500_2000"),
        ("lange_bc_sg_msc_full", {
            "augmentation": True, "baseline_correction": True, "denoising": True, "msc": True,
        }, {}, "bc_sg_msc_full"),
        ("lange_bc_sg_msc_1500_2000", {
            "augmentation": True, "baseline_correction": True, "denoising": True, "msc": True,
        }, {
            "prep_msc_start_frac": lange_region["start_frac"],
            "prep_msc_end_frac": lange_region["end_frac"],
        }, "bc_sg_msc_1500_2000"),
    ]
    for name, preprocessing, params, arm in lange_variants:
        write_variant(name, preprocessing, params, f"results/dsregion_{name}")
        manifest_variants.append({
            "name": name,
            "group": "lange_msc_fit_region",
            "phase": 2,
            "region_arm": arm,
            "target_keys": lange_keys,
        })

    manifest = {
        "status": "configured_not_submitted",
        "scope": "CPU-only within-dataset preprocessing effects on evidence-selected families",
        "models_file": str(MODEL_PATH.relative_to(REPO_ROOT)),
        "metric_policy": {
            "binary_classification": {"metric": "roc_auc", "higher_is_better": True},
            "multiclass_classification": {"metric": "log_loss", "higher_is_better": False},
            "regression": {"metric": "rmse", "higher_is_better": False},
            "pool_metric_strata": False,
        },
        "n_datasets": len(all_datasets),
        "n_generic_datasets": len(datasets),
        "n_targets": len(targets),
        "n_generic_targets": len(generic_targets),
        "n_variants": len(manifest_variants),
        "n_primary_recipes": len(PRIMARY_ANALYSIS_RECIPES),
        "selection_table": selection_table,
        "families": FAMILIES,
        "excluded_families": EXCLUDED_FAMILIES,
        "blocked_candidates": BLOCKED_CANDIDATES,
        "verified_regions": VERIFIED_REGIONS,
        "variants": manifest_variants,
    }
    _write_json(MANIFEST_PATH, manifest)
    return manifest


def write_jobspec(path: Path, seeds: str) -> int:
    manifest = json.loads(MANIFEST_PATH.read_text())
    models = json.loads(MODEL_PATH.read_text())
    targets = json.loads(TARGET_PATH.read_text())
    metadata = json.loads(METADATA_PATH.read_text())
    lines = []
    for variant in manifest["variants"]:
        for model in models:
            for key in variant.get("target_keys", targets):
                dataset = key.rsplit("_", 1)[0]
                if model == "PCALDA" and metadata[dataset]["task_type"] != "Classification":
                    continue
                lines.append(
                    f"configs/dataset_specific_ablation/{variant['name']}.json "
                    f"{model} {seeds} {key}\n"
                )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines))
    return len(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobspec", type=Path, help="optional audit jobspec; does not submit")
    parser.add_argument("--seeds", default="0,1,2")
    args = parser.parse_args()
    manifest = generate()
    print(
        f"wrote {manifest['n_variants']} configs for {manifest['n_datasets']} datasets / "
        f"{manifest['n_targets']} target keys in the union scope"
    )
    if args.jobspec:
        count = write_jobspec(args.jobspec, args.seeds)
        print(f"wrote {args.jobspec}: {count} CPU task cells")


if __name__ == "__main__":
    main()
