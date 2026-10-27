from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import generate_dataset_specific_ablation_configs as generator  # noqa: E402


def test_family_datasets_exist_and_are_unique() -> None:
    metadata = json.loads(generator.METADATA_PATH.read_text())
    datasets, rows = generator._validate_and_flatten(metadata)
    assert len(datasets) == len(set(datasets)) == len(rows)
    assert set(datasets) <= set(metadata)
    assert "sugar_mixtures_high_snr" in datasets
    assert "sugar_mixtures_low_snr" in datasets


def test_unsafe_or_unavailable_studies_are_blocked() -> None:
    runnable = {d for family in generator.FAMILIES.values() for d in family["datasets"]}
    assert "gasoline_instrument_pair" in generator.BLOCKED_CANDIDATES
    assert "diabetes_anatomical_sites" in generator.BLOCKED_CANDIDATES
    assert not any(dataset.startswith("diabetes_skin_") for dataset in runnable)
    assert "unverified_source_regions" in generator.BLOCKED_CANDIDATES


def test_generated_suite_uses_cpu_models_and_metric_policy(tmp_path: Path) -> None:
    manifest = generator.generate()
    # Recipe count is intentionally read from PRIMARY_ANALYSIS_RECIPES, not hardcoded: it grew
    # 20 -> 23 on 2026-09-22 (crr_snv, gcu, lvse added to align with Study 1's recipe grid; see
    # docs/studies.md (Study 1)).
    assert manifest["n_primary_recipes"] == len(generator.PRIMARY_ANALYSIS_RECIPES)
    assert manifest["n_variants"] == 3 * len(generator.PRIMARY_ANALYSIS_RECIPES) + 5
    assert manifest["metric_policy"]["binary_classification"]["metric"] == "roc_auc"
    assert manifest["metric_policy"]["multiclass_classification"]["metric"] == "log_loss"
    assert manifest["metric_policy"]["regression"]["metric"] == "rmse"
    config = json.loads((generator.CONFIG_DIR / "none.json").read_text())
    assert config["models"] == "../models/cpu_only.json"
    assert config["output_dir"] == "results/dsabl_none"

    jobspec = tmp_path / "audit.txt"
    count = generator.write_jobspec(jobspec, "0,1,2")
    lines = jobspec.read_text().splitlines()
    assert count == len(lines) > 0
    assert all(line.split()[2] == "0,1,2" for line in lines)


def test_verified_regions_store_source_and_resolved_bounds() -> None:
    sugar = generator.VERIFIED_REGIONS["sugar_input_400_1800"]
    assert sugar["requested_cm1"] == [400.0, 1800.0]
    assert sugar["start_index"] == 74
    assert sugar["end_index_exclusive"] == 591
    assert sugar["resolved_cm1"] == [403.1953, 1799.8973]

    lange = generator.VERIFIED_REGIONS["lange_msc_fit_1500_2000"]
    assert lange["purpose"] == "msc_coefficient_fit_region_full_spectrum_output"
    assert lange["start_index"] == 544
    assert lange["end_index_exclusive"] == 835


def test_region_variants_have_only_eligible_target_keys() -> None:
    manifest = generator.generate()
    for variant in manifest["variants"]:
        keys = variant["target_keys"]
        if variant["group"] == "sugar_global_vs_400_1800":
            assert all(key.startswith("sugar_mixtures_") for key in keys)
        if variant["group"] == "lange_msc_fit_region":
            assert all(key.startswith("bioprocess_substrates_") for key in keys)


def test_pcalda_jobs_are_classification_only(tmp_path: Path) -> None:
    generator.generate()
    jobspec = tmp_path / "audit.txt"
    generator.write_jobspec(jobspec, "0,1,2")
    metadata = json.loads(generator.METADATA_PATH.read_text())
    for line in jobspec.read_text().splitlines():
        _config, model, _seeds, key = line.split()
        if model == "PCALDA":
            assert metadata[key.rsplit("_", 1)[0]]["task_type"] == "Classification"
