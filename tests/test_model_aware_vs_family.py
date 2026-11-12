"""model_aware_vs_family.vs_reference: target-weighted gains over a reference rule."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from model_aware_vs_family import pool_task_types, vs_reference  # noqa: E402


def _per() -> pd.DataFrame:
    # two targets in two families; target a has two models, b one
    rows = [("a", "f1", "M1", "family_fixed_best", 0.2), ("a", "f1", "M2", "family_fixed_best", 0.4),
            ("b", "f2", "M1", "family_fixed_best", 0.5),
            ("a", "f1", "M1", "router", 0.6), ("a", "f1", "M2", "router", 0.6),
            ("b", "f2", "M1", "router", 0.5)]
    return pd.DataFrame([dict(key=k, unit=u, model=m, method=me, features="-", score=s, group="regression")
                         for k, u, m, me, s in rows])


def test_targets_weighted_equally() -> None:
    out = vs_reference(_per(), "family_fixed_best", 200).set_index("method")
    # target a: router 0.6 vs ref mean(0.2, 0.4) = 0.3 -> +0.3; target b: 0 -> mean gain 0.15
    assert out.loc["router", "gain"] == pytest.approx(0.15)
    assert out.loc["family_fixed_best", "gain"] == 0.0
    assert out.loc["router", "ref_mean"] == pytest.approx(0.4)


def test_missing_reference_target_fails() -> None:
    per = _per()
    per = per[~((per.key == "b") & (per.method == "family_fixed_best"))]
    with pytest.raises(AssertionError, match="without a family_fixed_best"):
        vs_reference(per, "family_fixed_best", 10)


def test_pooling_keeps_families_of_each_task_type_apart() -> None:
    reg = _per()
    cls = _per().assign(key=lambda d: "c_" + d.key, group="classification")  # same family names f1/f2
    pooled = pool_task_types(pd.concat([reg, cls], ignore_index=True))
    assert set(pooled.group) == {"pooled"}
    assert pooled.unit.nunique() == 4                     # regression:f1, regression:f2, classification:f1, ...
    out = vs_reference(pooled, "family_fixed_best", 200).set_index("method")
    assert out.loc["router", "n_targets"] == 4
    assert out.loc["router", "gain"] == pytest.approx(0.15)  # both halves gain 0.15 per target


def test_pooling_rejects_a_target_in_both_task_types() -> None:
    per = pd.concat([_per(), _per().assign(group="classification")], ignore_index=True)
    with pytest.raises(AssertionError, match="targets in both task types"):
        pool_task_types(per)
