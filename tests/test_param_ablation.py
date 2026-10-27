from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import generate_param_ablation_configs as generator  # noqa: E402


def test_variant_grid_and_defaults() -> None:
    variants = generator.variants()
    names = {variant["name"] for variant in variants}
    phase1 = [variant for variant in variants if variant["phase"] == 1]
    phase3 = [variant for variant in variants if variant["phase"] == 3]

    assert len(variants) == len(names) == 112
    assert len(phase1) == 46  # 45 sweep cells plus the matched none control
    assert len(phase3) == 66
    assert "none" in names
    assert "sg_wl09_po3" in names
    assert "asls_lam05_p010" in names


def test_subset_is_stratified_and_exclusions_are_absent() -> None:
    metadata = json.loads(generator.METADATA_PATH.read_text())
    datasets, table = generator.select_subset(metadata)

    assert len(datasets) == 16
    assert sum(metadata[name]["n_targets"] for name in datasets) == 31
    assert generator.EXCLUDED_DATASETS.isdisjoint(datasets)
    assert {(row["domain"], row["task_type"]) for row in table} == {
        (stats["domain"], stats["task_type"]) for stats in metadata.values()
    }


def test_manifest_records_metric_policy_and_binary_coverage() -> None:
    generator.generate()
    manifest = json.loads(generator.MANIFEST_PATH.read_text())
    assert manifest["metric_policy"]["binary_classification"]["metric"] == "roc_auc"
    assert manifest["metric_policy"]["multiclass_classification"]["metric"] == "log_loss"
    assert manifest["metric_policy"]["regression"]["metric"] == "rmse"
    assert manifest["metric_policy"]["pool_metric_strata"] is False
    assert manifest["classification_subtype_counts"] == {
        "binary_targets": 0,
        "multiclass_targets": 10,
    }


def test_jobspec_omits_pcalda_regression(tmp_path: Path) -> None:
    generator.generate()
    path = tmp_path / "phase1.txt"
    generator.write_jobspec(path, {1}, "0,1,2")
    metadata = json.loads(generator.METADATA_PATH.read_text())
    lines = path.read_text().splitlines()

    assert len(lines) == 11868
    for line in lines:
        _, model, seeds, key = line.split()
        assert seeds == "0,1,2"
        if model == "PCALDA":
            dataset = key.rsplit("_", 1)[0]
            assert metadata[dataset]["task_type"] == "Classification"
