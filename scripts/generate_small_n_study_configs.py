#!/usr/bin/env python3
"""Generate Study 9's binding manifest: tiny-dataset (n_samples < 30) preprocessing behavior.

Study 9 asks whether preprocessing behaves consistently once held-out folds are genuinely
tiny -- the size regime docs/studies.md (Study 1) routed out of Study 1's active scope
and Study 8 (`scripts/analyze_param_hpo_generalization.py`) already showed carries sharply
elevated per-dataset preprocessing-HPO over-tuning/variance risk. See
docs/studies.md (Study 9) for the full design rationale (repeat/fold count, the
Study 5 dual-membership/no-double-compute argument, and the diabetes_skin_* within-dataset
splitting-safety check).

This script is config-only: it writes `configs/small_n_study/manifest.json` and never submits
jobs. It does **not** duplicate recipe JSON files -- Study 9 points `run_experiment.py
--recipe-config` directly at Study 1's already-generated
`configs/preprocessing_ablation_dl/<recipe>.json` files (the exact schema Pipeline B's
`--recipe-config` consumes, per docs/studies.md section 6.1), so regenerating
Study 1's recipes automatically keeps Study 9 in sync with no separate file set to maintain.

The manifest schema matches `configs/param_ablation/manifest.json` (`selection_table` +
`variants`, both consumed unmodified by `scripts/build_kfold_jobspecs_param_ablation.py` --
Study 9 reuses that exact jobspec builder, no new one needed, pointed at this manifest, the
`configs/preprocessing_ablation_dl` recipe dir, and `configs/models/cpu_only.json`):

    python scripts/build_kfold_jobspecs_param_ablation.py \\
        --manifest configs/small_n_study/manifest.json \\
        --recipe-dir configs/preprocessing_ablation_dl \\
        --models configs/models/cpu_only.json \\
        --n-repeats 10 --n-splits 3 \\
        --out cluster/jobspecs/small_n_study/jobspec.txt

Usage
-----
    python scripts/generate_small_n_study_configs.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from generate_prep_configs import PRIMARY_ANALYSIS_RECIPES  # noqa: E402

CONFIG_DIR = REPO_ROOT / "configs" / "small_n_study"
DATASET_LIST_PATH = REPO_ROOT / "configs" / "datasets" / "small_n_study.json"
METADATA_PATH = REPO_ROOT / "configs" / "dataset_metadata.json"
MANIFEST_PATH = CONFIG_DIR / "manifest.json"

RECIPE_DIR = "configs/preprocessing_ablation_dl"
MODELS_FILE = "configs/models/cpu_only.json"

# n_splits=3 matches RamanBench/TabArena's fixed convention (never dataset-size-adaptive --
# raman_bench.splitting.DEFAULT_N_SPLITS). n_repeats=10 is RamanBench's own
# raman_bench.splitting.get_n_repeats() adaptive default for n_instances < 2,500 (every Study 9
# dataset qualifies, n_samples 12-24) -- deliberately NOT overridden to Study 2's uniform 3, since
# Study 2's override existed only to keep tractable a grid that also spanned up to n=130,061;
# Study 9's whole universe is homogeneously tiny, so the adaptive default applies cleanly with no
# heterogeneous-size tractability trade-off. See docs/studies.md (Study 9).
N_SPLITS = 3
N_REPEATS = 10
# Fitted repeats (above) != analysed repeats: since 2026-10-21 every study is analysed on
# repeat 0 only. Written into the manifest so a future Study 9 reader takes it from config.
ANALYSIS_REPEATS = (0,)
ANALYSIS_REPEATS_NOTE = (
    "Fitted with n_repeats=10, but analysed on repeat 0 only (one 3-fold CV run, like every other st"
    "udy; user decision 2026-10-21). Any Study 9 reader must default to these repeats (--repeats, de"
    "fault [0]) and filter fold results to them before aggregating; repeats 1-9 are kept on disk for"
    " an explicit sensitivity analysis only."
)

# Six datasets also in Study 5's dataset-specific-ablation manifest (families "acid_titrations"
# and "kaiser_time_gated_ecoli" per configs/dataset_specific_ablation/manifest.json). Repeats 0-2
# for these six, under the same recipe/model/dataset/target/n_splits, are the same Pipeline B
# cache cells Study 5's own kfold migration (docs/studies.md) targets -- Study 9 only
# needs to submit repeats 3-9 fresh for these six once Study 5's Phase 1/2 coverage lands, and all
# 10 repeats fresh for the other seven. See docs/studies.md (Study 9), "Study 5 overlap".
SHARED_WITH_STUDY5 = {
    "formic_acid_species",
    "itaconic_acid_species",
    "tg_ecoli_fermentation",
    "tg_ecoli_fermentation_supernatant",
    "kaiser_ecoli_fermentation",
    "kaiser_ecoli_fermentation_supernatant",
}


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=4) + "\n")


def build_selection_table(metadata: dict) -> list[dict]:
    dataset_list = json.loads(DATASET_LIST_PATH.read_text())
    table = []
    for entry in dataset_list["datasets"]:
        dataset_id = entry["dataset_id"]
        meta = metadata[dataset_id]
        table.append(
            {
                "dataset_id": dataset_id,
                "n_samples": meta["n_samples"],
                "n_features": meta["n_features"],
                "n_targets": meta["n_targets"],
                "task_type": meta["task_type"],
                "domain": meta["domain"],
                "n_classes": meta.get("n_classes"),
                "shared_with_study5": dataset_id in SHARED_WITH_STUDY5,
            }
        )
    return table


def build_variants() -> list[dict]:
    return [
        {"name": name, "phase": 1, "group": "primary"}
        for name in PRIMARY_ANALYSIS_RECIPES
    ]


def generate() -> dict:
    metadata = json.loads(METADATA_PATH.read_text())
    selection_table = build_selection_table(metadata)
    variants = build_variants()
    n_targets = sum(row["n_targets"] for row in selection_table)
    n_shared_targets = sum(
        row["n_targets"] for row in selection_table if row["shared_with_study5"]
    )
    manifest = {
        "status": "completed: fitted with ten repeats of three folds; repeat 0 is analysed",
        "scientific_question": (
            "Does preprocessing behave consistently once held-out folds are genuinely tiny "
            "(n_samples 12-24), and does the Study 8 over-tuning/variance signature persist "
            "under repeated k-fold rather than a single holdout split?"
        ),
        "pipeline": "B",
        "n_splits": N_SPLITS,
        "n_repeats": N_REPEATS,
        "n_fits_per_cell": N_SPLITS * N_REPEATS,
        "analysis_repeats": list(ANALYSIS_REPEATS),
        "analysis_repeats_note": ANALYSIS_REPEATS_NOTE,
        "recipe_dir": RECIPE_DIR,
        "models_file": MODELS_FILE,
        "n_primary_recipes": len(PRIMARY_ANALYSIS_RECIPES),
        "n_datasets": len(selection_table),
        "n_targets": n_targets,
        "n_datasets_shared_with_study5": sum(
            1 for row in selection_table if row["shared_with_study5"]
        ),
        "n_targets_shared_with_study5": n_shared_targets,
        "metric_policy": {
            "binary_classification": {
                "condition": "n_classes == 2",
                "metric": "roc_auc",
                "higher_is_better": True,
            },
            "multiclass_classification": {
                "condition": "n_classes > 2",
                "metric": "log_loss",
                "higher_is_better": False,
            },
            "regression": {
                "condition": "task_type == Regression",
                "metric": "rmse",
                "higher_is_better": False,
            },
            "subtype_source": "configs/dataset_metadata.json:n_classes",
            "pool_metric_strata": False,
        },
        "selection_table": selection_table,
        "variants": variants,
        "study5_overlap_note": (
            "6 of 13 datasets are also in configs/dataset_specific_ablation/manifest.json's "
            "scope (families acid_titrations, kaiser_time_gated_ecoli). Do not resubmit repeats "
            "0-2 for those 6 once Study 5's Pipeline B coverage (docs/studies.md) "
            "reaches them for a given (recipe, model, target) -- only repeats 3-9 are net-new. "
            "PCA-LDA never applies to these 6 (all regression), so no model-scope conflict."
        ),
        "diabetes_within_dataset_safety_note": (
            "diabetes_skin_* datasets are blocked from Study 5's cross-site family comparison "
            "(configs/dataset_specific_ablation/manifest.json BLOCKED_CANDIDATES -- "
            "'diabetes_anatomical_sites', reason: no participant IDs, cross-site pooling would "
            "leak subjects). That blocker is about pooling/comparing across the 4 site datasets. "
            "Each individual diabetes_skin_<site> dataset already has n_samples == n_participants "
            "(20; scans averaged per person per site, per docs/studies.md, Study 5), "
            "so an ordinary within-dataset split does not leak subjects. Study 9 "
            "runs each site dataset independently (same treatment Study 1's full corpus already "
            "gives them) and does not perform any cross-site comparison, so this blocker does "
            "not apply here."
        ),
    }
    _write_json(MANIFEST_PATH, manifest)
    return manifest


def main() -> None:
    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    manifest = generate()
    print(
        f"wrote manifest for {manifest['n_datasets']} datasets / {manifest['n_targets']} targets, "
        f"{manifest['n_primary_recipes']} recipes, n_splits={manifest['n_splits']}, "
        f"n_repeats={manifest['n_repeats']}"
    )


if __name__ == "__main__":
    main()
