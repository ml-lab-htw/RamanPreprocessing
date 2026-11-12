"""Small-data ablation scope (analyze_small_n_study.py):
the manifest's per-target selection table is exactly results/benchmark_funnel/tiny.json."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def test_manifest_matches_the_funnel_tiny_step():
    m = json.loads((ROOT / "configs/small_n_study/manifest_bench_v1.json").read_text())
    tiny = json.loads((ROOT / "results/benchmark_funnel/tiny.json").read_text())
    assert not tiny["classification"]
    assert {e["dataset_id"]: e["targets"] for e in m["selection_table"]} == \
        {d: sorted(i) for d, i in tiny["regression"].items()}
    assert (m["n_datasets"], m["n_targets"]) == (10, 15)


def test_expected_cells_honour_the_target_list():
    from analyze_small_n_study import _expected_cells

    md = json.loads((ROOT / "configs/dataset_metadata.json").read_text())
    m = {"n_splits": 3, "selection_table": [
        {"dataset_id": "fuel_benchtop", "n_targets": 12, "targets": [1]},
        {"dataset_id": "acetic_acid_species", "n_targets": 2}]}
    cells = _expected_cells(m, ["PLS", "PCALDA"], md, [0])
    assert set(cells["key"]) == {"fuel_benchtop__1", "acetic_acid_species__0", "acetic_acid_species__1"}
    assert len(cells) == 3 * 23 * 3  # PCA-LDA is classification-only
