"""The median rule shared by every fixed recipe choice (scripts/recipe_rule.py)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from recipe_rule import median_rule, nested_pick  # noqa: E402

def _reg(pct: dict[str, list[float]]) -> pd.DataFrame:
    """Pairs x recipes on the internal regression scale from % RMSE changes."""
    return pd.DataFrame({r: np.log1p(np.array(v) / 100) for r, v in pct.items()})


def test_lowest_median_wins_however_small_the_lead():
    E = _reg({"snv": [-2, -3, -4], "emsc": [-10, -12, -11]})
    assert median_rule(E, "regression") == "emsc"
    E = _reg({"snv": [-7, -7, -7], "prep_ensemble": [-7.1, -7.1, -7.1]})
    assert median_rule(E, "regression") == "prep_ensemble"  # no tolerance, no preference for snv


def test_none_is_a_candidate_and_wins_unless_a_recipe_is_lower():
    E = _reg({"emsc": [-0.5, 0.2, -0.4], "prep_ensemble": [3, 2, 4]})
    assert median_rule(E, "regression") == "emsc"  # median -0.4 % beats none
    E = _reg({"emsc": [0.5, 0.2, 0.4], "prep_ensemble": [3, 2, 4]})
    assert median_rule(E, "regression") == "none"


def test_exact_tie_goes_to_none_then_alphabetical():
    E = pd.DataFrame({"snv": [0.0, 0.0, 0.0], "avgpool": [0.0, 0.01, -0.01]})
    assert median_rule(E, "classification") == "none"
    E = pd.DataFrame({"snv": [-0.02] * 3, "avgpool": [-0.02] * 3})
    assert median_rule(E, "classification") == "avgpool"


def test_classification_points_are_pp():
    # internal scale = minus the balanced-accuracy difference (fraction)
    E = pd.DataFrame({"snv": [-0.013] * 3, "emsc": [-0.020] * 3, "prep_ensemble": [-0.035] * 3})
    assert median_rule(E, "classification") == "prep_ensemble"
    E["prep_ensemble"] = -0.019
    assert median_rule(E, "classification") == "emsc"


def test_heldout_rule_never_sees_the_scored_dataset():
    import analyze_study1_native_effects as ne

    # dataset d1 alone favours emsc strongly; on d2, d3 snv is lower by half a point.
    idx = pd.MultiIndex.from_tuples([("PLS", d, f"{d}__0") for d in ("d1", "d2", "d3")],
                                    names=["model", "dataset", "key"])
    E = pd.DataFrame({"snv": np.log1p([-0.01, -0.105, -0.105]), "emsc": np.log1p([-0.50, -0.10, -0.10])}, index=idx)
    eff, pick = ne.heldout_rule(E, "regression", "model")
    # d1 is scored with the choice on d2, d3 (snv); d2 and d3 see d1, which favours emsc
    assert pick.tolist() == ["snv", "emsc", "emsc"]
    eff_all, pick_all = ne.heldout_rule(E, "regression", "all")
    assert pick_all.equals(pick)
    assert np.isclose(eff.iloc[0], np.log1p(-0.01))


def test_nested_pick_prefers_none_then_the_first_name_whatever_the_row_order() -> None:
    assert nested_pick(pd.Series({"snv": 0.1, "none": 0.1, "emsc": 0.1})) == "none"
    assert nested_pick(pd.Series({"snv": 0.1, "emsc": 0.1, "none": 0.2})) == "emsc"
    assert nested_pick(pd.Series({"emsc": 0.1, "snv": 0.1, "none": 0.2})) == "emsc"
    assert nested_pick(pd.Series({"snv": 0.05, "emsc": 0.1, "none": float("nan")})) == "snv"
