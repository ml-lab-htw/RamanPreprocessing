"""Configs, scope files and jobspecs agree with each other and with the published grid."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from generate_prep_configs import PRIMARY_ANALYSIS_RECIPES
from ramanprep import results as R

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


def _json(rel: str):
    return json.loads((CONFIGS / rel).read_text())


@pytest.fixture(scope="module")
def metadata() -> dict:
    return _json("dataset_metadata.json")


@pytest.fixture(scope="module")
def study1_cells():
    return R.load("main_grid", "within_cell_ranks", usecols=["model", "recipe", "key", "dataset", "task_type"])


# --- recipes ------------------------------------------------------------------------------------

def test_26_primary_recipes_each_with_a_config():
    assert len(PRIMARY_ANALYSIS_RECIPES) == len(set(PRIMARY_ANALYSIS_RECIPES)) == 26
    assert "none" in PRIMARY_ANALYSIS_RECIPES
    assert "crop_fp_sg_bc_vecnorm" not in PRIMARY_ANALYSIS_RECIPES  # deferred crop control
    for recipe in PRIMARY_ANALYSIS_RECIPES:
        cfg = _json(f"preprocessing_ablation_dl/{recipe}.json")
        assert isinstance(cfg["preprocessing"], dict), recipe
        steps = {k for k, v in cfg["preprocessing"].items() if v is True} - {"augmentation"}
        # prep_ensemble defines its blocks in preprocessing_params, which Pipeline B also reads.
        ensemble = cfg.get("preprocessing_params", {}).get("prep_ensemble_enabled", False)
        assert recipe == "none" or steps or ensemble, f"{recipe} has no preprocessing step"
    none = _json("preprocessing_ablation_dl/none.json")
    assert set(none["preprocessing"]) <= {"augmentation"} and not none.get("preprocessing_params")


def test_recipe_configs_reference_existing_dataset_lists():
    for path in sorted((CONFIGS / "preprocessing_ablation_dl").glob("*.json")):
        cfg = json.loads(path.read_text())
        for key in ("datasets_regression", "datasets_classification"):
            assert (path.parent / cfg[key]).resolve().exists(), f"{path.name}: {cfg[key]} missing"


def test_recipe_configs_carry_no_machine_specific_paths():
    for path in sorted(CONFIGS.rglob("*.json")):
        text = path.read_text()
        assert "/Users/" not in text and "/home/" not in text, path


# --- Study 1 scope ------------------------------------------------------------------------------

def test_benchmark_dataset_lists_match_metadata(metadata):
    regression = _json("datasets/regression_bench_v1.json")
    classification = _json("datasets/classification_bench_v1.json")
    assert (len(regression), len(classification)) == (26, 12)
    assert len(set(regression) | set(classification)) == 38
    assert all(metadata[d]["task_type"] == "Regression" for d in regression)
    assert all(metadata[d]["task_type"] == "Classification" for d in classification)
    assert all(metadata[d]["n_samples"] >= 50 for d in regression + classification)
    # The sidecar drops the octane number (22 labelled spectra) of the two gasoline datasets.
    targets = _json("datasets/regression_bench_v1.targets.json")["targets"]
    assert set(targets) == {"fuel_benchtop", "fuel_handheld"}
    assert all(1 not in t and len(t) == 11 for t in targets.values())


def test_published_study1_grid_matches_the_configured_scope(study1_cells, metadata):
    # the benchmark with the small-data targets (regression_bench_merged.json, merge_small_data_targets.py)
    regression = set(_json("datasets/regression_bench_merged.json"))
    classification = set(_json("datasets/classification_bench_v1.json"))
    roster = _json("models/study1_active.json")

    assert set(study1_cells["dataset"]) == regression | classification
    assert study1_cells["key"].nunique() == 118
    assert set(study1_cells["model"]) == set(roster) and len(roster) == 15
    assert set(study1_cells["recipe"]) == set(PRIMARY_ANALYSIS_RECIPES)

    # Classification is one stratum scored by balanced accuracy; the fit's own metric (ROC AUC for
    # binary, log loss for multiclass targets) is kept as native_metric.
    folds = R.fold_scores("main_grid", usecols=["dataset", "task_type", "metric", "native_metric"])
    assert set(folds["task_type"]) == set(study1_cells["task_type"]) == {"regression", "classification"}
    first = folds.drop_duplicates("dataset").set_index("dataset")
    for dataset, row in first.iterrows():
        n_classes = metadata[dataset]["n_classes"]
        if dataset in regression:
            assert (row["task_type"], row["metric"]) == ("regression", "rmse"), dataset
        else:
            assert (row["task_type"], row["metric"]) == ("classification", "balanced_accuracy"), dataset
            assert row["native_metric"] == ("roc_auc" if n_classes == 2 else "log_loss"), dataset


def test_pcalda_is_classification_only(study1_cells):
    assert set(study1_cells.loc[study1_cells["model"] == "PCALDA", "task_type"]) == {"classification"}


def test_every_model_has_a_family_and_a_display_name():
    roster = _json("models/study1_active.json")
    families = R.model_families()
    import analyze_prep_effects_kfold as apk
    families.update(apk.EXTRA_MODEL_FAMILIES)
    assert set(roster) <= set(families)
    assert set(roster) <= set(R.model_names())
    assert set(_json("models/cpu_only.json")) <= set(roster)
    assert len(_json("models/cpu_only.json")) == 9


def test_metadata_task_types_are_consistent(metadata):
    for name, meta in metadata.items():
        assert meta["task_type"] in ("Regression", "Classification"), name
        if meta["task_type"] == "Classification":
            assert meta["n_classes"] and meta["n_classes"] >= 2, name
        else:
            assert meta["n_classes"] is None, name
    pigments = metadata["synthetic_organic_pigments_raw"]
    assert pigments["task_type"] == "Classification" and pigments["n_classes"] == 5


# --- auxiliary studies --------------------------------------------------------------------------

def test_study2_scope(metadata):
    manifest = _json("param_ablation/manifest.json")
    datasets = {e["dataset_id"] for e in manifest["selection_table"]}
    assert len(datasets) == manifest["n_datasets"] == 16
    assert sum(e["n_targets"] for e in manifest["selection_table"]) == manifest["n_targets"] == 31
    assert datasets <= set(metadata)
    assert not datasets & set(manifest["excluded_datasets"])


def test_small_data_scope_is_part_of_the_benchmark(metadata, study1_cells):
    manifest = _json("small_n_study/manifest_bench_v1.json")
    keys = {f"{e['dataset_id']}__{i}" for e in manifest["selection_table"]
            for i in e.get("targets", range(e["n_targets"]))}
    assert (len({e["dataset_id"] for e in manifest["selection_table"]}), len(keys)) == (10, 15)
    assert (manifest["n_datasets"], manifest["n_targets"]) == (10, 15)
    assert keys <= set(study1_cells["key"])
    # Below 50 spectra, except the octane number of the two gasoline datasets (22 labelled spectra).
    assert all(metadata[e["dataset_id"]]["n_samples"] < 50 for e in manifest["selection_table"]
               if not e["dataset_id"].startswith("fuel_"))
    assert manifest["analysis_repeats"] == [0]


def test_study5_jobspec_is_well_formed(metadata):
    lines = (ROOT / "cluster/jobspecs/study5_v2/study5_v2_rep0_full_scope.txt").read_text().splitlines()
    assert len(lines) == 53952
    cpu = set(_json("models/cpu_only.json"))
    configs_seen = set()
    for line in lines:
        config, dataset, target_idx, model, repeat, fold = line.split()
        assert dataset in metadata and int(target_idx) < metadata[dataset]["n_targets"]
        assert model in cpu
        assert repeat == "0" and fold in {"0", "1", "2"}
        if model == "PCALDA":
            assert metadata[dataset]["task_type"] == "Classification"
        configs_seen.add(config)
    for config in configs_seen:
        assert (ROOT / config).exists(), config
