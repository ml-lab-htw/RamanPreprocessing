#!/usr/bin/env python
"""Build Study 1's Pipeline B (k-fold) SLURM array jobspec(s).

Direct structural port of ``build_kfold_jobspecs_param_ablation.py`` (Study 2's own port of
``build_kfold_jobspecs.py``), adapted to Study 1's own scope inputs instead of Study 2's
manifest: Study 1 has no ``selection_table``/``variants`` structure, just flat dataset-scope
JSON lists and ``PRIMARY_ANALYSIS_RECIPES``.

One line per ``(recipe_config_path, dataset, target_idx, model, repeat, fold)`` -- same 6-field
contract ``cluster/run_kfold_experiment_batched.sbatch`` / ``cluster/run_kfold_experiment_gpu.sbatch``
expect, matching RamanBench's own ``run_experiment.py`` job-identity contract ("one process = one
(model, dataset, target, repeat, fold, config-index) experiment").

Dataset/target scope: ``configs/datasets/{classification,regression}_bench_v1.json`` (+ the
``.targets.json`` sidecar; 39 datasets, 104 targets, the benchmark built by
``scripts/build_benchmark_funnel.py``), ``task_type``/``n_targets`` from ``configs/dataset_metadata.json``.
Recipe scope: ``scripts/generate_prep_configs.py::PRIMARY_ANALYSIS_RECIPES`` (23 recipes), each
read from ``configs/preprocessing_ablation_dl/<recipe>.json`` -- ``run_experiment.py``'s
``_load_recipe_config`` only reads the top-level ``preprocessing``/``preprocessing_params`` keys
from these files, ignoring everything else, so no new recipe-config format is needed.
Model scope: ``configs/models/study1_active.json`` (15 models, post TABPFN-V3.5/KUMO-TABULAR
swap), split into CPU/GPU tiers since Study 1, unlike Study 2, mixes CPU chemometric/tree models
with GPU/DL/foundation models that must run on a different sbatch worker.

Usage
-----
    python scripts/build_kfold_jobspecs_study1.py \\
        --out-cpu cluster/jobspecs/study1_v1_cpu.txt \\
        --out-gpu cluster/jobspecs/study1_v1_gpu.txt

    # Scoped smoke test (one dataset, two recipes, four models):
    python scripts/build_kfold_jobspecs_study1.py \\
        --dataset head_neck_cancer --recipe none --recipe sg \\
        --model PLS --model TABPFN-V3.5 --model KUMO-TABULAR --model DEEPCNN \\
        --out-cpu /tmp/study1_smoke_cpu.txt --out-gpu /tmp/study1_smoke_gpu.txt
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from generate_prep_configs import PRIMARY_ANALYSIS_RECIPES  # noqa: E402

CPU_MODELS = {"PLS", "PCR", "RIDGE", "KNN", "PCALDA", "SVM", "RF", "GBM", "XGB"}
GPU_MODELS = {"DEEPCNN", "REZERONET", "TABICLV2", "RAMANPFN", "TABPFN-V3.5", "KUMO-TABULAR"}
CLASSIFICATION_ONLY_MODELS = {"PCALDA"}

DEFAULT_DATASET_LISTS = [
    "configs/datasets/classification_bench_v1.json",
    "configs/datasets/regression_bench_v1.json",
]


def load_json(path: str) -> dict | list:
    with open(path) as f:
        return json.load(f)


def dataset_targets(dataset_list_paths: list[str], dataset_metadata: dict,
                     dataset_filter: str | None) -> list[tuple[str, int, str]]:
    """[(dataset_name, target_idx, task_type), ...].

    A list ``<name>.json`` may have a sidecar ``<name>.targets.json`` whose ``targets`` maps a
    dataset to the target indices it keeps (the swap of the fuel MON targets); datasets
    without an entry keep every target."""
    out = []
    for path in dataset_list_paths:
        sidecar = Path(path).with_suffix(".targets.json")
        restrict = load_json(str(sidecar))["targets"] if sidecar.exists() else {}
        datasets = load_json(path)
        unknown = sorted(set(restrict) - set(datasets))
        if unknown:
            raise KeyError(f"{sidecar} restricts datasets not in {path}: {unknown}")
        for dataset_name in datasets:
            if dataset_filter is not None and dataset_name != dataset_filter:
                continue
            meta = dataset_metadata.get(dataset_name)
            if meta is None:
                raise KeyError(f"dataset {dataset_name!r} not in dataset_metadata.json")
            task_type = meta["task_type"]
            keep = restrict.get(dataset_name, range(meta["n_targets"]))
            if not set(keep) <= set(range(meta["n_targets"])):
                raise ValueError(f"{dataset_name}: target indices {keep} outside 0..{meta['n_targets'] - 1}")
            for target_idx in keep:
                out.append((dataset_name, target_idx, task_type))
    return out


def build_rows(
    models: list[str],
    dataset_metadata: dict,
    *,
    dataset_list_paths: list[str],
    recipe_dir: str,
    recipes: list[str],
    n_repeats: int,
    n_splits: int,
    dataset_filter: str | None,
    model_filter: list[str] | None,
    recipe_filter: list[str] | None,
) -> tuple[list[tuple], list[tuple]]:
    """Returns (cpu_rows, gpu_rows), each a list of
    (recipe_config_path, dataset, target_idx, model, repeat, fold)."""
    targets = dataset_targets(dataset_list_paths, dataset_metadata, dataset_filter)

    recipes_in_scope = recipe_filter if recipe_filter else recipes
    recipe_paths = {}
    for recipe in recipes_in_scope:
        recipe_config_path = os.path.join(recipe_dir, f"{recipe}.json")
        if not os.path.exists(recipe_config_path):
            raise FileNotFoundError(f"recipe {recipe!r} has no config at {recipe_config_path!r}")
        recipe_paths[recipe] = recipe_config_path

    models_in_scope = model_filter if model_filter else models
    for model in models_in_scope:
        if model not in CPU_MODELS and model not in GPU_MODELS:
            raise ValueError(
                f"model {model!r} is in study1_active.json but not in either CPU_MODELS or "
                f"GPU_MODELS in this script -- keep this script's tier sets in sync with the "
                f"roster before regenerating jobspecs."
            )

    cpu_rows, gpu_rows = [], []
    for recipe, recipe_config_path in recipe_paths.items():
        for dataset_name, target_idx, task_type in targets:
            for model in models_in_scope:
                if model in CLASSIFICATION_ONLY_MODELS and task_type != "Classification":
                    continue
                for repeat in range(n_repeats):
                    for fold in range(n_splits):
                        row = (recipe_config_path, dataset_name, target_idx, model, repeat, fold)
                        (cpu_rows if model in CPU_MODELS else gpu_rows).append(row)
    return cpu_rows, gpu_rows


def write_jobspec(rows: list[tuple], out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        for recipe_config_path, dataset_name, target_idx, model, repeat, fold in rows:
            f.write(f"{recipe_config_path} {dataset_name} {target_idx} {model} {repeat} {fold}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-lists", nargs="+", default=DEFAULT_DATASET_LISTS)
    parser.add_argument("--dataset-metadata", default="configs/dataset_metadata.json")
    parser.add_argument("--models", default="configs/models/study1_active.json")
    parser.add_argument("--recipe-dir", default="configs/preprocessing_ablation_dl")
    parser.add_argument(
        "--recipe", dest="recipe_filter", action="append", default=None,
        help="Restrict to these recipe name(s) (default: all PRIMARY_ANALYSIS_RECIPES). Repeatable.",
    )
    parser.add_argument("--n-repeats", type=int, default=1,
                         help="Study 1's chosen depth (not Study 2's n_repeats=3 default).")
    parser.add_argument("--n-splits", type=int, default=3)
    parser.add_argument("--dataset", dest="dataset_filter", default=None,
                         help="Restrict to one dataset name (scoped test).")
    parser.add_argument(
        "--model", dest="model_filter", action="append", default=None,
        help="Restrict to these model key(s) (default: every model in --models). Repeatable.",
    )
    parser.add_argument("--out-cpu", required=True)
    parser.add_argument("--out-gpu", required=True)
    args = parser.parse_args()

    models = load_json(args.models)
    dataset_metadata = load_json(args.dataset_metadata)

    cpu_rows, gpu_rows = build_rows(
        models,
        dataset_metadata,
        dataset_list_paths=args.dataset_lists,
        recipe_dir=args.recipe_dir,
        recipes=list(PRIMARY_ANALYSIS_RECIPES),
        n_repeats=args.n_repeats,
        n_splits=args.n_splits,
        dataset_filter=args.dataset_filter,
        model_filter=args.model_filter,
        recipe_filter=args.recipe_filter,
    )

    write_jobspec(cpu_rows, args.out_cpu)
    write_jobspec(gpu_rows, args.out_gpu)

    n_models = len(args.model_filter) if args.model_filter else len(models)
    n_recipes = len(args.recipe_filter) if args.recipe_filter else len(PRIMARY_ANALYSIS_RECIPES)
    print(f"{args.out_cpu}: {len(cpu_rows)} CPU rows")
    print(f"{args.out_gpu}: {len(gpu_rows)} GPU rows")
    print(f"(scope: {n_models} models x {n_recipes} recipes x n_repeats={args.n_repeats} x "
          f"n_splits={args.n_splits} -- expected full-scope total at 9 CPU + 6 GPU models x 23 "
          f"recipes x 100 targets x (1 repeat x 3 folds) = 62,100 CPU / 41,400 GPU raw slots, "
          f"minus PCALDA's classification-only exclusion shrinking the CPU side)")


if __name__ == "__main__":
    main()
