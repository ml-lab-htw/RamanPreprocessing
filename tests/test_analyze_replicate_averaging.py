"""Orientation and aggregation of ``scripts/analyze_replicate_averaging.py`` (Study 3c-i)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import analyze_replicate_averaging as ra  # noqa: E402


def _cells(rmse_avg: float, rmse_groupmean: float = 1.0, rmse_spectrum: float = 1.2) -> pd.DataFrame:
    rows = []
    for recipe, scale in (("none", 1.0), ("emsc", 1.1), ("prep_ensemble", 1.2)):
        rows.append({"model": "PLS", "key": "d__0", "dataset": "d", "recipe": recipe,
                     "rmse_raw_spectrum": rmse_spectrum * scale,
                     "rmse_raw_groupmean": rmse_groupmean * scale,
                     "rmse_averaged": rmse_avg * scale})
    return pd.DataFrame(rows)


def test_positive_means_averaging_helps():
    better = ra.add_measures(_cells(rmse_avg=0.8))
    assert (better["benefit_log"] > 0).all()
    assert better["benefit_log"].iloc[0] == pytest.approx(np.log(1.0 / 0.8))
    assert (better["benefit_norm"] >= 0).all() and better["benefit_norm"].max() > 0
    worse = ra.add_measures(_cells(rmse_avg=1.3))
    assert (worse["benefit_log"] < 0).all()
    assert (worse["benefit_norm"] <= 0).all() and worse["benefit_norm"].min() < 0


def test_prediction_averaging_gain_is_separate_from_spectral_averaging():
    # Averaging spectra matches averaging predictions exactly: no same-unit benefit, but the
    # unit-mismatched contrast still shows the gain from scoring group means.
    cells = ra.add_measures(_cells(rmse_avg=1.0, rmse_groupmean=1.0, rmse_spectrum=1.2))
    assert cells["benefit_log"].abs().max() == pytest.approx(0.0)
    assert cells["benefit_log_vs_spectrum"].iloc[0] == pytest.approx(np.log(1.2))
    assert cells["pred_averaging_gain"].iloc[0] == pytest.approx(np.log(1.2))


def test_equal_weight_per_dataset_and_verdict():
    frame = pd.DataFrame({
        "dataset": ["A", "A", "A", "B", "C", "D"],
        "key": ["A__0", "A__1", "A__2", "B__0", "C__0", "D__0"],
        "benefit_log": [0.0, 0.0, 0.0, 0.3, 0.3, 0.2],
    })
    out = ra._aggregate(frame, "benefit_log", n_boot=500, seed_key="t")
    assert out["mean"] == pytest.approx((0.0 + 0.3 + 0.3 + 0.2) / 4)
    assert out["n_datasets"] == 4
    assert out["verdict"] in {"averaging helps", "inconclusive"}
    two = ra._aggregate(frame[frame["dataset"].isin(["B", "C"])], "benefit_log", n_boot=500, seed_key="t")
    assert two["verdict"].startswith("descriptive")
