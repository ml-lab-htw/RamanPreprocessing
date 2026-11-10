"""Provider-preprocessed datasets: config consistency and the ESI table (scripts/provider_preprocessed_sensitivity_study1.py)."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from provider_preprocessed_sensitivity_study1 import latex_table  # noqa: E402

PROVIDER = json.loads((ROOT / "configs/datasets/provider_preprocessing.json").read_text())


def test_provider_config_matches_sample_series():
    series = json.loads((ROOT / "configs/datasets/sample_series.json").read_text())
    assert set(PROVIDER["datasets"]) == set(series["source_processed"])
    assert not set(PROVIDER["datasets"]) & set(PROVIDER["tiny_datasets"])


def test_every_dataset_names_steps_and_a_repeated_single_step_recipe():
    for d, v in PROVIDER["datasets"].items():
        assert v["steps"] and v["source"], d
        assert v["repeated_by"] and set(v["repeated_by"]) <= {"bc", "sg", "bc_sg", "snv"}, d
    # SNV is repeated exactly where the provider applied SNV
    assert [d for d, v in PROVIDER["datasets"].items() if "snv" in v["repeated_by"]] == \
        [d for d, v in PROVIDER["datasets"].items() if "SNV" in v["steps"]]


def test_snv_is_idempotent():
    """The ESI argument: SNV on SNV-normalised spectra, or on min-max-normalised ones, changes nothing."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5, 200)).cumsum(axis=1) + 10

    def snv(a):
        return (a - a.mean(1, keepdims=True)) / a.std(1, keepdims=True)

    mm = (x - x.min(1, keepdims=True)) / (x.max(1, keepdims=True) - x.min(1, keepdims=True))
    assert np.allclose(snv(snv(x)), snv(x))
    assert np.allclose(snv(mm), snv(x))


def test_latex_table_rows_units_and_escaping():
    R = pd.DataFrame([
        {"task_type": "regression", "dataset": "microgel_size_snv_lf_global", "provider_steps": "linear-fit baseline, SNV",
         "recipe": "bc", "median_change": 2.22},
        {"task_type": "regression", "dataset": "microgel_size_snv_lf_global", "provider_steps": "linear-fit baseline, SNV",
         "recipe": "snv", "median_change": -0.004},
        {"task_type": "classification", "dataset": "bacteria_identification",
         "provider_steps": "fifth-order polynomial baseline, crop to 382-1792 cm^-1", "recipe": "bc", "median_change": -5.34},
    ])
    t = latex_table(R)
    assert t.startswith("\\begin{tabularx}") and t.rstrip().endswith("\\end{tabularx}")
    assert "\\texttt{microgel\\_size\\_snv\\_lf\\_global}" in t
    assert "\\texttt{bc} +2.2\\%; \\texttt{snv} 0.0\\%" in t
    assert "\\texttt{bc} $-$5.3~pp" in t
    assert "382--1792 cm$^{-1}$" in t and "\\acrshort{snv}" in t
