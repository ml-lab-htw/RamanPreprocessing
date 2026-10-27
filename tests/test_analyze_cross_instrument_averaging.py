"""Orientation and aggregation of ``scripts/analyze_cross_instrument_averaging.py`` (Study 3c-ii)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import analyze_cross_instrument_averaging as xa  # noqa: E402

META = {"PLS": {"family": "Chemometric"}, "RF": {"family": "Tree ensembles"}}


def _scores(factor: float, predavg: float = 1.0, models=("PLS", "RF"), targets=(0, 1, 2)) -> pd.DataFrame:
    """rmse_sample of the N-arm = factor ** log2(N) (factor < 1: averaging spectra helps)."""
    fw = {"PLS": "PLS", "RF": "RandomForest"}
    rows = []
    for model in models:
        for t in targets:
            for recipe, scale in (("none", 1.0), ("snv", 1.1)):
                for n in xa.CORE_N:
                    s = scale * factor ** np.log2(n)
                    row = {"framework": fw[model], "recipe": recipe, "arm": f"xinstr_core_n{n}",
                           "tier": "core", "n_instruments": n, "target_idx": t,
                           "n_rows": xa.ARM_ROWS[f"xinstr_core_n{n}"], "rmse_rows": s * 1.2 if n < 8 else s,
                           "rmse_sample": s, "constant": False, "fold_map": f"core{t}", "err": None}
                    if n == 1:
                        row.update({f"rmse_predavg_{m}": scale * 1.2 * predavg for m in (2, 4)},
                                   rmse_predavg_8=scale)
                    rows.append(row)
                for n in (1, 2):
                    s = scale * factor ** (n - 1)
                    rows.append({"framework": fw[model], "recipe": recipe, "arm": f"xinstr_pair_n{n}",
                                 "tier": "pair", "n_instruments": n, "target_idx": t,
                                 "n_rows": xa.ARM_ROWS[f"xinstr_pair_n{n}"], "rmse_rows": s,
                                 "rmse_sample": s, "constant": False, "fold_map": f"pair{t}", "err": None,
                                 **({"rmse_predavg_2": s} if n == 1 else {})})
    return pd.DataFrame(rows)


def _measures(scores: pd.DataFrame) -> pd.DataFrame:
    cells = scores.assign(model=scores["framework"].map(xa.FRAMEWORK_TO_MODEL))
    cells["model_family"] = cells["model"].map(lambda m: META[m]["family"])
    return xa.add_measures(xa.wide(cells))


def test_dose_response_is_positive_when_averaging_helps():
    w = _measures(_scores(factor=0.9))
    for n in (2, 4, 8):
        assert w[f"dose_{n}"].iloc[0] == pytest.approx(-np.log(0.9) * np.log2(n))
    assert w["dose_slope"].iloc[0] == pytest.approx(-np.log(0.9))
    assert (w["benefit_norm_8"] > 0).all()
    assert w["pair_dose"].iloc[0] == pytest.approx(-np.log(0.9))
    worse = _measures(_scores(factor=1.1))
    assert (worse["dose_8"] < 0).all() and (worse["dose_slope"] < 0).all()
    assert (worse["benefit_norm_8"] < 0).all()


def test_spectra_vs_predictions_contrast():
    # The N = 1 model's averaged predictions score 1.2 per group, the N-arm 1.2 * 0.9^log2(N)
    # per row: averaging spectra is better by the dose factor.
    w = _measures(_scores(factor=0.9, predavg=1.0))
    assert w["spec_vs_pred_2"].iloc[0] == pytest.approx(-np.log(0.9))
    # Averaging the single-instrument predictions alone gains nothing at N = 2 here.
    assert w["pred_avg_gain_2"].iloc[0] == pytest.approx(0.0)


def test_aggregation_weights_targets_equally_and_checks_pass():
    scores = _scores(factor=0.9)
    cells = scores.assign(model=scores["framework"].map(xa.FRAMEWORK_TO_MODEL))
    report = xa.checks(cells, cells.iloc[0:0])
    assert report["arm_row_counts"]["status"] == "pass"
    assert report["same_folds_within_tier"]["status"] == "pass"
    summ = xa.summary(_measures(scores), "main").set_index("measure")
    assert summ.loc["dose_8", "targets_agree_in_sign"]
    assert summ.loc["dose_8", "share_model_target_positive"] == 1.0
    assert summ.loc["dose_8", "n_model_target_cells"] == 6


def test_differing_fold_maps_fail_the_check():
    scores = _scores(factor=0.9)
    scores.loc[scores["arm"].eq("xinstr_core_n4") & scores["target_idx"].eq(0), "fold_map"] = "other"
    cells = scores.assign(model=scores["framework"].map(xa.FRAMEWORK_TO_MODEL))
    assert xa.checks(cells, cells.iloc[0:0])["same_folds_within_tier"]["status"] == "fail"
