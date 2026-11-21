#!/usr/bin/env python3
"""Generate configs (and optionally a jobspec) for parameter calibration.

The default invocation writes the stratified dataset subset, model list, and all
Phase-1/Phase-3 parameter variants::

    python scripts/generate_param_ablation_configs.py

Jobspec generation is kept config-driven and is used by the submission wrapper::

    python scripts/generate_param_ablation_configs.py --jobspec out.txt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from generate_prep_configs import (
    SUBSAMPLE_MAX_FEATURES,
    SUBSAMPLE_MAX_SAMPLES,
    _derive_subsample_keys,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs" / "param_ablation"
DATASET_DIR = REPO_ROOT / "configs" / "datasets"
MODEL_PATH = REPO_ROOT / "configs" / "models" / "cpu_only.json"
METADATA_PATH = REPO_ROOT / "configs" / "dataset_metadata.json"
MANIFEST_PATH = CONFIG_DIR / "manifest.json"
TARGET_PATH = DATASET_DIR / "param_ablation_subset.json"
REGRESSION_PATH = DATASET_DIR / "param_ablation_regression.json"
CLASSIFICATION_PATH = DATASET_DIR / "param_ablation_classification.json"

CPU_MODELS = ["PLS", "PCR", "RIDGE", "KNN", "PCALDA", "SVM", "RF", "GBM", "XGB"]
EXCLUDED_DATASETS = {
    "diabetes_skin_ear_lobe",
    "diabetes_skin_inner_arm",
    "diabetes_skin_thumbnail",
    "diabetes_skin_vein",
    "microplastics_weathered",
}
# Metadata entries added after the subset was drawn (add_dataset_metadata.py, for the benchmark and
# its small-data ablation). They are left out of the candidate pool so that the per-cell
# smallest/median/largest picks, and with them the fitted subset, stay as drawn.
ADDED_AFTER_SELECTION = {
    "ait_glucose_blood_sers",
    "chlorinated_samples",
    "cspp_serum_metabolites",
    "locust_phase_hemolymph",
}

BASE_CONFIG = {
    "datasets_regression": "../datasets/param_ablation_regression.json",
    "datasets_classification": "../datasets/param_ablation_classification.json",
    "test_size": 0.2,
    "n_repetitions": 3,
    "cache_dir": ".cache/raman_preprocessing",
    "models": "../models/cpu_only.json",
    "autogluon_time_limit": 3600,
    "autogluon_presets": "extreme_quality",
    "optimize": False,
    "ensemble": False,
    "min_samples_per_class": 9,
    "group_regression_splits": True,
    "use_mirror": True,
    "mirror_repo": "HTW-KI-Werkstatt/RamanBench",
}


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=4) + "\n")


def select_subset(metadata: dict[str, dict]) -> tuple[list[str], list[dict]]:
    """Select smallest/median/largest dataset per present domain/task cell."""
    selected: list[str] = []
    table: list[dict] = []
    cells = sorted({(v["domain"], v["task_type"]) for k, v in metadata.items() if k not in ADDED_AFTER_SELECTION})
    for domain, task_type in cells:
        candidates = sorted(
            (
                (name, stats)
                for name, stats in metadata.items()
                if stats["domain"] == domain
                and stats["task_type"] == task_type
                and name not in EXCLUDED_DATASETS
                and name not in ADDED_AFTER_SELECTION
            ),
            key=lambda item: (item[1]["n_samples"], item[0]),
        )
        if not candidates:
            continue
        positions = [("smallest", 0), ("median", len(candidates) // 2), ("largest", -1)]
        seen: set[str] = set()
        for stratum, index in positions:
            dataset_id, stats = candidates[index]
            if dataset_id in seen:
                continue
            seen.add(dataset_id)
            selected.append(dataset_id)
            table.append(
                {
                    "domain": domain,
                    "task_type": task_type,
                    "stratum": stratum,
                    "dataset_id": dataset_id,
                    "n_samples": stats["n_samples"],
                    "n_features": stats["n_features"],
                    "n_targets": stats["n_targets"],
                }
            )
    return selected, table


def variants() -> list[dict]:
    # Matched augmentation-only control needed by the rank-flip check. It is
    # submitted with Phase 1 but is not itself a parameter-sweep group.
    out: list[dict] = [{
        "name": "none",
        "group": "reference",
        "phase": 1,
        "preprocessing": {"augmentation": True},
        "params": {},
    }]
    for wl in (5, 7, 9, 11, 15, 21, 25):
        for po in (2, 3, 4):
            if po < wl:
                out.append({"name": f"sg_wl{wl:02d}_po{po}", "group": "sg", "phase": 1,
                            "preprocessing": {"augmentation": True, "denoising": True},
                            "params": {"prep_denoise_wl": wl, "prep_denoise_po": po}})
    for exponent in range(3, 9):
        for p_code, p_value in (("001", .001), ("005", .005), ("010", .01), ("050", .05)):
            out.append({"name": f"asls_lam{exponent:02d}_p{p_code}", "group": "asls", "phase": 1,
                        "preprocessing": {"augmentation": True, "baseline_correction": True},
                        "params": {"prep_bl_lam": 10.0 ** exponent, "prep_bl_p": p_value}})

    # Phase 3 deliberately spans every categorical value in RamanBench's HPO spaces.
    for order in (1, 2):
        for wl in (9, 11, 15, 21):
            for po in (2, 3):
                if po < wl:
                    out.append({"name": f"deriv_o{order}_wl{wl:02d}_po{po}", "group": "derivative",
                                "phase": 3, "preprocessing": {"augmentation": True, "derivative": True,
                                                                 "snv": True},
                                "params": {"prep_deriv_order": order, "prep_deriv_wl": wl,
                                           "prep_deriv_po": po}})
    for exponent in range(2, 7):
        out.append({"name": f"airpls_lam{exponent:02d}", "group": "airpls", "phase": 3,
                    "preprocessing": {"augmentation": True, "airpls": True, "snv": True},
                    "params": {"prep_airpls_lam": 10.0 ** exponent}})
    for exponent in range(2, 9):
        out.append({"name": f"arpls_lam{exponent:02d}", "group": "arpls", "phase": 3,
                    "preprocessing": {"augmentation": True, "arpls": True, "snv": True},
                    "params": {"prep_arpls_lam": 10.0 ** exponent}})
    for order in (2, 4, 6):
        out.append({"name": f"emsc_po{order}", "group": "emsc", "phase": 3,
                    "preprocessing": {"augmentation": True, "emsc": True},
                    "params": {"prep_emsc_poly_order": order}})
    for level in (3, 4, 5):
        out.append({"name": f"wavelet_lvl{level}", "group": "wavelet", "phase": 3,
                    "preprocessing": {"augmentation": True, "wavelet_denoise": True,
                                      "baseline_correction": True, "snv": True},
                    "params": {"prep_wavelet_level": level}})

    # three tunable preprocessing
    # methods had no swept knob group at all. Both search_params for crr/lvse are first-class
    # (not a primary param plus a secondary tolerance like airPLS's max_iter/tol), so both are
    # swept as a full cross product, matching how sg/asls/derivative were originally built.
    for threshold in (4, 6, 8, 10):
        for kernel_size in (2, 3, 5):
            out.append({"name": f"crr_thresh{threshold:02d}_k{kernel_size}", "group": "crr",
                        "phase": 3, "preprocessing": {"augmentation": True,
                                                         "cosmic_ray_removal": True, "snv": True},
                        "params": {"prep_crr_threshold": threshold,
                                   "prep_crr_kernel_size": kernel_size}})
    for rho in (8, 16, 32, 64):
        out.append({"name": f"gcu_rho{rho:02d}", "group": "gcu", "phase": 3,
                    "preprocessing": {"augmentation": True, "gcu": True},
                    "params": {"prep_gcu_rho": rho}})
    for n_regions in (8, 16, 24, 32):
        for k_per_region in (2, 4, 6, 8):
            out.append({"name": f"lvse_n{n_regions:02d}_k{k_per_region}", "group": "lvse",
                        "phase": 3, "preprocessing": {"augmentation": True, "lvse": True},
                        "params": {"prep_lvse_n_regions": n_regions,
                                   "prep_lvse_k_per_region": k_per_region}})
    # The window of the two pooling recipes of the main grid (average pooling
    # and decimation, default 5 channels), swept on both sides of the default. Lange et al. (2026,
    # Measurement 258, 118884) tune the decimation stride between 1 and 30; 20 already spans
    # 77 cm^-1 on the coarsest axis of the benchmark (3.86 cm^-1 spacing).
    for q in (2, 3, 5, 10, 20):
        out.append({"name": f"avgpool_q{q:02d}", "group": "avgpool", "phase": 3,
                    "preprocessing": {"augmentation": True, "avgpool": True},
                    "params": {"prep_avgpool_size": q}})
        out.append({"name": f"decimate_q{q:02d}", "group": "decimate", "phase": 3,
                    "preprocessing": {"augmentation": True, "decimate": True},
                    "params": {"prep_decimate_step": q}})
    return out


def generate() -> None:
    metadata = json.loads(METADATA_PATH.read_text())
    datasets, selection_table = select_subset(metadata)
    target_keys = [f"{name}_{i}" for name in datasets for i in range(metadata[name]["n_targets"])]
    regression = [name for name in datasets if metadata[name]["task_type"] == "Regression"]
    classification = [name for name in datasets if metadata[name]["task_type"] == "Classification"]
    _write_json(MODEL_PATH, CPU_MODELS)
    # This requested audit artifact is a target-key list; the two task-specific files are the
    # dataset-id lists consumed by RamanBench and prevent cross-task misclassification.
    _write_json(TARGET_PATH, target_keys)
    _write_json(REGRESSION_PATH, regression)
    _write_json(CLASSIFICATION_PATH, classification)

    eligible_subsample = sorted(set(_derive_subsample_keys()) & set(target_keys))
    manifest_variants = []
    for variant in variants():
        cfg = dict(BASE_CONFIG)
        cfg.update({
            "output_dir": f"results/paramabl_{variant['name']}",
            "preprocessing": variant["preprocessing"],
            "preprocessing_params": variant["params"],
        })
        if eligible_subsample:
            cfg["subsample"] = {"max_samples": SUBSAMPLE_MAX_SAMPLES,
                                "max_features": SUBSAMPLE_MAX_FEATURES,
                                "combinations": {"*": eligible_subsample}}
        _write_json(CONFIG_DIR / f"{variant['name']}.json", cfg)
        manifest_variants.append({k: variant[k] for k in ("name", "group", "phase")})
    _write_json(MANIFEST_PATH, {
        "selection_rule": "smallest, median (upper middle), and largest non-excluded dataset per (domain, task_type); all targets",
        "excluded_datasets": sorted(EXCLUDED_DATASETS),
        "metric_policy": {
            "binary_classification": {"condition": "n_classes == 2", "metric": "roc_auc", "higher_is_better": True},
            "multiclass_classification": {"condition": "n_classes > 2", "metric": "log_loss", "higher_is_better": False},
            "regression": {"condition": "task_type == Regression", "metric": "rmse", "higher_is_better": False},
            "subtype_source": "configs/dataset_metadata.json:n_classes",
            "pool_metric_strata": False,
        },
        "classification_subtype_counts": {
            "binary_targets": sum(
                metadata[name]["n_targets"] for name in classification
                if metadata[name].get("n_classes") == 2
            ),
            "multiclass_targets": sum(
                metadata[name]["n_targets"] for name in classification
                if metadata[name].get("n_classes", 0) > 2
            ),
        },
        "selection_table": selection_table,
        "n_datasets": len(datasets),
        "n_targets": len(target_keys),
        "variants": manifest_variants,
    })
    print(f"wrote {len(manifest_variants)} configs ({sum(v['phase'] == 1 for v in manifest_variants)} Phase 1, "
          f"{sum(v['phase'] == 3 for v in manifest_variants)} Phase 3); {len(datasets)} datasets, "
          f"{len(target_keys)} targets")


def write_jobspec(path: Path, phases: set[int], seeds: str) -> None:
    manifest = json.loads(MANIFEST_PATH.read_text())
    models = json.loads(MODEL_PATH.read_text())
    targets = json.loads(TARGET_PATH.read_text())
    metadata = json.loads(METADATA_PATH.read_text())
    task_by_dataset = {name: stats["task_type"] for name, stats in metadata.items()}
    variants_in_scope = [v["name"] for v in manifest["variants"] if v["phase"] in phases]
    lines = []
    for variant in variants_in_scope:
        for model in models:
            for key in targets:
                dataset_id = key.rsplit("_", 1)[0]
                if model == "PCALDA" and task_by_dataset[dataset_id] != "Classification":
                    continue
                lines.append(f"configs/param_ablation/{variant}.json {model} {seeds} {key}\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines))
    print(f"wrote {path}: {len(lines)} tasks")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobspec", type=Path, help="write jobspec after generating configs")
    parser.add_argument("--phases", type=int, nargs="+", choices=(1, 3), default=(1, 3))
    parser.add_argument("--seeds", default="0,1,2")
    args = parser.parse_args()
    generate()
    if args.jobspec:
        write_jobspec(args.jobspec, set(args.phases), args.seeds)


if __name__ == "__main__":
    main()
