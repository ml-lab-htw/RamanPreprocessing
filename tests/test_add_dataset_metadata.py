"""scripts/add_dataset_metadata.py reproduces an existing entry of configs/dataset_metadata.json."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from add_dataset_metadata import entry  # noqa: E402

QUALITY = {"spectral_quality_n_spectra", "spectral_quality_n_total", "spectral_quality_proxy_db",
           "spectral_quality_proxy_iqr_db"}


def test_entry_matches_existing_metadata():
    """Every descriptive field equal; the quality proxy within 0.5 dB (the old values were computed
    on the Pipeline-A split cache, which for some datasets held only a subset of the spectra)."""
    old = json.loads((ROOT / "configs/dataset_metadata.json").read_text())["cancer_cell_cooh"]
    new = entry("cancer_cell_cooh")
    assert set(new) == set(old)
    assert {k: new[k] for k in new if k not in QUALITY} == {k: old[k] for k in old if k not in QUALITY}
    assert abs(new["spectral_quality_proxy_db"] - old["spectral_quality_proxy_db"]) < 0.5
