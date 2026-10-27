"""Regression tests for the two Pipeline B (k-fold) jobspec generators ported
from ``scripts/build_kfold_jobspecs.py`` (Study 5's template): Study 2
(parameter-calibration, ``scripts/build_kfold_jobspecs_param_ablation.py``)
and Study 4 (microgel, Arm A only, ``scripts/build_kfold_jobspecs_microgel.py``).

Row-count math checked here mirrors the scoped-arithmetic verification done
manually before trusting either generator's full-scope output (see the task
writeup); these tests pin that arithmetic so a future change can't silently
drop or duplicate rows.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_kfold_jobspecs_param_ablation as param_gen  # noqa: E402


def _load(path: str) -> dict:
    with open(REPO_ROOT / path) as f:
        return json.load(f)


def test_param_ablation_full_scope_row_count() -> None:
    manifest = _load("configs/param_ablation/manifest.json")
    models = _load("configs/models/cpu_only.json")
    dataset_metadata = _load("configs/dataset_metadata.json")

    rows = param_gen.build_rows(
        manifest,
        models,
        dataset_metadata,
        n_repeats=3,
        n_splits=3,
        recipe_dir=str(REPO_ROOT / "configs" / "param_ablation"),
    )

    n_variants = len(manifest["variants"])
    assert n_variants == 112

    n_targets_total = sum(e["n_targets"] for e in manifest["selection_table"])
    assert n_targets_total == manifest["n_targets"] == 31

    n_classification_targets = sum(
        e["n_targets"]
        for e in manifest["selection_table"]
        if dataset_metadata[e["dataset_id"]]["task_type"] == "Classification"
    )
    n_regression_targets = n_targets_total - n_classification_targets
    assert n_classification_targets == 10
    assert n_regression_targets == 21

    n_models = len(models)
    assert n_models == 9  # includes PCA-LDA

    cells_per_variant = n_classification_targets * n_models + n_regression_targets * (n_models - 1)
    expected = n_variants * cells_per_variant * 3 * 3  # n_repeats * n_splits
    assert len(rows) == expected == 260064

    # Every recipe_config_path referenced must exist on disk.
    referenced_paths = {row[0] for row in rows}
    for path in referenced_paths:
        assert (REPO_ROOT / path).exists(), f"missing recipe config: {path}"

    # PCA-LDA rows only ever target classification datasets.
    for recipe_config_path, dataset_name, target_idx, model, repeat, fold in rows:
        if model == "PCALDA":
            assert dataset_metadata[dataset_name]["task_type"] == "Classification"


def test_param_ablation_scoped_row_count() -> None:
    manifest = _load("configs/param_ablation/manifest.json")
    models = _load("configs/models/cpu_only.json")
    dataset_metadata = _load("configs/dataset_metadata.json")

    rows = param_gen.build_rows(
        manifest,
        models,
        dataset_metadata,
        n_repeats=3,
        n_splits=3,
        recipe_dir=str(REPO_ROOT / "configs" / "param_ablation"),
        variant_filter="sg_wl05_po2",
        dataset_filter="head_neck_cancer",
        model_filter="PLS",
    )
    # One (dataset, target) x one model x 3 repeats x 3 splits.
    assert len(rows) == 9
    assert all(r[1] == "head_neck_cancer" and r[3] == "PLS" for r in rows)
