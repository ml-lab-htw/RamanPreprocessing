"""The median rule shared by every fixed recipe choice (scripts/recipe_rule.py)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from recipe_rule import median_rule, nested_pick  # noqa: E402

COST = pd.Series({"snv": 1.0, "msc": 1.1, "emsc": 3.0, "prep_ensemble": 9.0})


def _reg(pct: dict[str, list[float]]) -> pd.DataFrame:
    """Pairs x recipes on the internal regression scale from % RMSE changes."""
    return pd.DataFrame({r: np.log1p(np.array(v) / 100) for r, v in pct.items()})


def test_lowest_median_wins_without_tie():
    E = _reg({"snv": [-2, -3, -4], "emsc": [-10, -12, -11]})
    assert median_rule(E, "regression", COST) == "emsc"


def test_snv_wins_a_tie():
    E = _reg({"snv": [-6, -7, -6.5], "prep_ensemble": [-7, -7.4, -7.2]})
    assert median_rule(E, "regression", COST) == "snv"


def test_cheapest_wins_a_tie_without_snv():
    E = _reg({"snv": [-1, -1, -1], "msc": [-7, -7, -7], "prep_ensemble": [-7.8, -7.5, -7.6]})
    assert median_rule(E, "regression", COST) == "msc"


def test_none_is_a_candidate():
    E = _reg({"emsc": [-0.5, 0.2, -0.4], "prep_ensemble": [3, 2, 4]})
    assert median_rule(E, "regression", COST) == "none"


def test_classification_points_are_pp():
    # internal scale = minus the balanced-accuracy difference (fraction)
    E = pd.DataFrame({"snv": [-0.013] * 3, "emsc": [-0.020] * 3, "prep_ensemble": [-0.035] * 3})
    assert median_rule(E, "classification", COST) == "prep_ensemble"
    E["prep_ensemble"] = -0.022
    assert median_rule(E, "classification", COST) == "snv"


def test_tie_without_cost_fails_loudly():
    E = _reg({"msc": [-7, -7, -7], "emsc": [-7.5, -7.5, -7.5]})
    with pytest.raises(ValueError):
        median_rule(E, "regression", None)


def test_heldout_rule_never_sees_the_scored_dataset():
    import analyze_study1_native_effects as ne

    # dataset d1 alone favours emsc strongly; on d2, d3 snv and emsc tie.
    idx = pd.MultiIndex.from_tuples([("PLS", d, f"{d}__0") for d in ("d1", "d2", "d3")],
                                    names=["model", "dataset", "key"])
    E = pd.DataFrame({"snv": np.log1p([-0.01, -0.10, -0.10]), "emsc": np.log1p([-0.50, -0.105, -0.105])}, index=idx)
    eff, pick = ne.heldout_rule(E, "regression", COST, "model")
    # d1 is scored with the choice on d2, d3 (tie -> snv); d2 and d3 see d1, which favours emsc
    assert pick.tolist() == ["snv", "emsc", "emsc"]
    eff_all, pick_all = ne.heldout_rule(E, "regression", COST, "all")
    assert pick_all.equals(pick)
    assert np.isclose(eff.iloc[0], np.log1p(-0.01))


def test_nested_pick_prefers_none_then_the_first_name_whatever_the_row_order() -> None:
    assert nested_pick(pd.Series({"snv": 0.1, "none": 0.1, "emsc": 0.1})) == "none"
    assert nested_pick(pd.Series({"snv": 0.1, "emsc": 0.1, "none": 0.2})) == "emsc"
    assert nested_pick(pd.Series({"emsc": 0.1, "snv": 0.1, "none": 0.2})) == "emsc"
    assert nested_pick(pd.Series({"snv": 0.05, "emsc": 0.1, "none": float("nan")})) == "snv"
