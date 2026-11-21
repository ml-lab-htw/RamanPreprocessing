"""model_aware_vs_family.vs_reference: difference of medians over (model, target) pairs to a reference rule."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from model_aware_vs_family import vs_reference  # noqa: E402


def _per() -> pd.DataFrame:
    # two targets in two families; target a has two models, b one
    rows = [("a", "f1", "M1", "family_fixed_best", 0.2), ("a", "f1", "M2", "family_fixed_best", 0.4),
            ("b", "f2", "M1", "family_fixed_best", 0.5),
            ("a", "f1", "M1", "router", 0.6), ("a", "f1", "M2", "router", 0.6),
            ("b", "f2", "M1", "router", 0.5)]
    return pd.DataFrame([dict(key=k, unit=u, model=m, method=me, features="-", score=s, group="regression")
                         for k, u, m, me, s in rows])


def test_difference_of_medians_over_pairs() -> None:
    out = vs_reference(_per(), "family_fixed_best", 200).set_index("method")
    # pairs: router (0.6, 0.6, 0.5) median 0.6; reference (0.2, 0.4, 0.5) median 0.4 -> gain 0.2
    assert out.loc["router", "gain"] == pytest.approx(0.2)
    assert out.loc["family_fixed_best", "gain"] == 0.0
    assert out.loc["router", "ref_median"] == pytest.approx(0.4)
    assert out.loc["router", "median"] == pytest.approx(0.6)


def test_missing_reference_target_fails() -> None:
    per = _per()
    per = per[~((per.key == "b") & (per.method == "family_fixed_best"))]
    with pytest.raises(AssertionError, match="without a family_fixed_best"):
        vs_reference(per, "family_fixed_best", 10)


def test_gain_in_reported_units() -> None:
    out = vs_reference(_per(), "family_fixed_best", 200).set_index("method")
    # regression: a gain of 0.2 in minus log RMSE ratio is an 18.1 % lower RMSE than the reference
    assert out.loc["router", "gain_pts"] == pytest.approx(100 * (math.exp(-0.2) - 1))
    assert out.loc["router", "gain_lo_pts"] <= out.loc["router", "gain_pts"] <= out.loc["router", "gain_hi_pts"]
    cls = vs_reference(_per().assign(group="classification"), "family_fixed_best", 200).set_index("method")
    assert cls.loc["router", "gain_pts"] == pytest.approx(20.0)   # pp of balanced accuracy
