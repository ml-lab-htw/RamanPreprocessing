#!/usr/bin/env python
"""Build a Pipeline B (k-fold) SLURM array jobspec from the dataset-specific
ablation manifest (``configs/dataset_specific_ablation/manifest.json``).

One line per ``(recipe/variant, dataset, target_idx, model, repeat, fold)`` --
matching ``RamanBench/scripts/run_experiment.py``'s own job-identity contract
("one process = one (model, dataset, target, repeat, fold, config-index)
experiment"). This is intentionally the finest granularity Pipeline B
supports; we do not pack multiple repeat/fold combinations into one process
(see docs/studies.md and RamanBench's run_experiment.py
docstring for why a fresh process per fit is the chosen design for this
pipeline).

Config-driven, not hardcoded: recipe scope comes from the manifest, model
scope from a models file (e.g. ``configs/models/fast_cpu.json``), dataset
metadata (task_type, for PCA-LDA's classification-only restriction) from
``configs/dataset_metadata.json``.

Jobspec line format (space-separated, 6 fields)::

    <recipe_config_path> <dataset_name> <target_idx> <model> <repeat> <fold>

``recipe_config_path`` is a path (relative to this repo's root by default)
to one of ``configs/dataset_specific_ablation/<variant>.json`` -- the exact
file ``run_experiment.py --recipe-config`` expects (same schema Pipeline A
uses: top-level ``preprocessing``/``preprocessing_params`` keys only).

Usage
-----
    python scripts/build_kfold_jobspecs.py \\
        --manifest configs/dataset_specific_ablation/manifest.json \\
        --models configs/models/fast_cpu.json \\
        --phases 1 \\
        --n-repeats 3 --n-splits 3 \\
        --out cluster/jobspecs/kfold_phase1_ablations_fast/jobspec.txt

    # Scope to one dataset/model/recipe for a scoped smoke test:
    python scripts/build_kfold_jobspecs.py \\
        --manifest configs/dataset_specific_ablation/manifest.json \\
        --models configs/models/fast_cpu.json \\
        --variant snv --dataset head_neck_cancer --model PLS \\
        --out /tmp/kfold_scoped_test_jobspec.txt
"""
from __future__ import annotations

import argparse
import json
import os

CLASSIFICATION_ONLY_MODELS = {"PCALDA"}


def load_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def build_rows(
    manifest: dict,
    models: list[str],
    dataset_metadata: dict,
    *,
    phases: set[int] | None,
    n_repeats: int,
    n_splits: int,
    recipe_dir: str,
    variant_filter: str | None = None,
    dataset_filter: str | None = None,
    model_filter: str | None = None,
) -> list[tuple[str, str, int, str, int, int]]:
    rows = []
    for variant in manifest["variants"]:
        name = variant["name"]
        if phases is not None and variant["phase"] not in phases:
            continue
        if variant_filter is not None and name != variant_filter:
            continue
        recipe_config_path = os.path.join(recipe_dir, f"{name}.json")
        if not os.path.exists(recipe_config_path):
            raise FileNotFoundError(
                f"variant {name!r} has no recipe config at {recipe_config_path!r}"
            )
        for target_key in variant["target_keys"]:
            dataset_name, target_idx_str = target_key.rsplit("_", 1)
            if not target_idx_str.isdigit():
                raise ValueError(f"cannot parse target_idx from target_key {target_key!r}")
            if dataset_filter is not None and dataset_name != dataset_filter:
                continue
            target_idx = int(target_idx_str)
            meta = dataset_metadata.get(dataset_name)
            if meta is None:
                raise KeyError(f"dataset {dataset_name!r} (from {target_key!r}) not in dataset_metadata.json")
            task_type = meta["task_type"]
            for model in models:
                if model_filter is not None and model != model_filter:
                    continue
                if model in CLASSIFICATION_ONLY_MODELS and task_type != "Classification":
                    continue
                for repeat in range(n_repeats):
                    for fold in range(n_splits):
                        rows.append(
                            (recipe_config_path, dataset_name, target_idx, model, repeat, fold)
                        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", default="configs/dataset_specific_ablation/manifest.json")
    parser.add_argument("--dataset-metadata", default="configs/dataset_metadata.json")
    parser.add_argument("--models", required=True, help="Path to a JSON list of model keys")
    parser.add_argument("--recipe-dir", default="configs/dataset_specific_ablation")
    parser.add_argument(
        "--phases", default=None,
        help="Comma-separated manifest 'phase' values to include (default: all phases present)",
    )
    parser.add_argument("--n-repeats", type=int, default=3)
    parser.add_argument("--n-splits", type=int, default=3)
    parser.add_argument("--variant", default=None, help="Restrict to one variant name (scoped test)")
    parser.add_argument("--dataset", default=None, help="Restrict to one dataset name (scoped test)")
    parser.add_argument("--model", default=None, help="Restrict to one model key (scoped test)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    manifest = load_json(args.manifest)
    models = load_json(args.models)
    dataset_metadata = load_json(args.dataset_metadata)
    phases = {int(p) for p in args.phases.split(",")} if args.phases else None

    rows = build_rows(
        manifest,
        models,
        dataset_metadata,
        phases=phases,
        n_repeats=args.n_repeats,
        n_splits=args.n_splits,
        recipe_dir=args.recipe_dir,
        variant_filter=args.variant,
        dataset_filter=args.dataset,
        model_filter=args.model,
    )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        for recipe_config_path, dataset_name, target_idx, model, repeat, fold in rows:
            f.write(f"{recipe_config_path} {dataset_name} {target_idx} {model} {repeat} {fold}\n")

    print(f"wrote {len(rows)} task rows to {args.out}")


if __name__ == "__main__":
    main()
