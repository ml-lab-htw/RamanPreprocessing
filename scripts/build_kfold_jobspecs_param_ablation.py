#!/usr/bin/env python
"""Build a Pipeline B (k-fold) SLURM array jobspec from the parameter-calibration
ablation manifest (``configs/param_ablation/manifest.json``, Study 2).

Direct port of ``scripts/build_kfold_jobspecs.py`` (Study 5, dataset-specific
ablations) to Study 2's manifest schema. One line per ``(variant, dataset,
target_idx, model, repeat, fold)`` -- matching ``RamanBench/scripts/
run_experiment.py``'s own job-identity contract ("one process = one (model,
dataset, target, repeat, fold, config-index) experiment"). This is
intentionally the finest granularity Pipeline B supports; we do not pack
multiple repeat/fold combinations into one process (see
docs/studies.md and RamanBench's run_experiment.py docstring for
why a fresh process per fit is the chosen design for this pipeline).

Config-driven, not hardcoded: variant scope comes from the manifest, model
scope from a models file (e.g. ``configs/models/cpu_only.json``), dataset
scope from the manifest's own ``selection_table`` (16 datasets, 31 targets --
unlike Study 5's per-variant ``target_keys``, every Study 2 variant applies
uniformly to the *same* full dataset/target scope; the manifest records this
once at the top level, not per variant), task_type (for PCA-LDA's
classification-only restriction) from ``configs/dataset_metadata.json``.

Why dataset scope comes from ``selection_table``, not ``target_keys``: Study
2's manifest variants (``configs/param_ablation/manifest.json::variants``)
only carry ``name``/``group``/``phase`` -- no per-variant ``target_keys``,
because every variant (each a parameter-sweep point, e.g. an SG window/
poly-order combination or an ASLS lambda/asymmetry combination) is evaluated
against the identical 16-dataset/31-target selection used to answer "which
parameter value is best," not a dataset-specific subset. ``selection_table``
entries give ``dataset_id`` and ``n_targets``; target indices are
``range(n_targets)`` (0-indexed, matching every other target-key convention
in this repo, e.g. ``<dataset>_<target_idx>``).

Jobspec line format (space-separated, 6 fields)::

    <recipe_config_path> <dataset_name> <target_idx> <model> <repeat> <fold>

``recipe_config_path`` is a path (relative to this repo's root by default)
to one of ``configs/param_ablation/<variant>.json`` -- the exact file
``run_experiment.py --recipe-config`` expects (same schema Pipeline A uses:
top-level ``preprocessing``/``preprocessing_params`` keys only). These
per-variant configs already exist on disk (generated alongside the manifest
for Pipeline A's own parameter-calibration runs); this script does not
generate them, only reads them.

Usage
-----
    python scripts/build_kfold_jobspecs_param_ablation.py \\
        --manifest configs/param_ablation/manifest.json \\
        --models configs/models/cpu_only.json \\
        --n-repeats 3 --n-splits 3 \\
        --out cluster/jobspecs/kfold_param_ablation/jobspec.txt

    # Scope to one dataset/model/variant for a scoped smoke test:
    python scripts/build_kfold_jobspecs_param_ablation.py \\
        --manifest configs/param_ablation/manifest.json \\
        --models configs/models/cpu_only.json \\
        --variant sg_wl05_po2 --dataset head_neck_cancer --model PLS \\
        --out /tmp/kfold_param_ablation_scoped_test_jobspec.txt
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
    n_repeats: int,
    n_splits: int,
    recipe_dir: str,
    phases: set[int] | None = None,
    group_filter: str | None = None,
    variant_filter: str | None = None,
    dataset_filter: str | None = None,
    model_filter: str | None = None,
) -> list[tuple[str, str, int, str, int, int]]:
    rows = []
    # Every variant shares the same dataset/target scope (selection_table),
    # unlike Study 5's per-variant target_keys -- compute it once.
    dataset_targets: list[tuple[str, int]] = []
    for entry in manifest["selection_table"]:
        dataset_name = entry["dataset_id"]
        if dataset_filter is not None and dataset_name != dataset_filter:
            continue
        n_targets = entry["n_targets"]
        for target_idx in range(n_targets):
            dataset_targets.append((dataset_name, target_idx))

    for variant in manifest["variants"]:
        name = variant["name"]
        if phases is not None and variant["phase"] not in phases:
            continue
        if group_filter is not None and variant["group"] != group_filter:
            continue
        if variant_filter is not None and name != variant_filter:
            continue
        recipe_config_path = os.path.join(recipe_dir, f"{name}.json")
        if not os.path.exists(recipe_config_path):
            raise FileNotFoundError(
                f"variant {name!r} has no recipe config at {recipe_config_path!r}"
            )
        for dataset_name, target_idx in dataset_targets:
            meta = dataset_metadata.get(dataset_name)
            if meta is None:
                raise KeyError(f"dataset {dataset_name!r} not in dataset_metadata.json")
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
    parser.add_argument("--manifest", default="configs/param_ablation/manifest.json")
    parser.add_argument("--dataset-metadata", default="configs/dataset_metadata.json")
    parser.add_argument("--models", required=True, help="Path to a JSON list of model keys")
    parser.add_argument("--recipe-dir", default="configs/param_ablation")
    parser.add_argument(
        "--phases", default=None,
        help="Comma-separated manifest 'phase' values to include (default: all phases present)",
    )
    parser.add_argument("--n-repeats", type=int, default=3)
    parser.add_argument("--n-splits", type=int, default=3)
    parser.add_argument("--group", default=None, help="Restrict to one variant group (scoped test)")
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
        n_repeats=args.n_repeats,
        n_splits=args.n_splits,
        recipe_dir=args.recipe_dir,
        phases=phases,
        group_filter=args.group,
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
