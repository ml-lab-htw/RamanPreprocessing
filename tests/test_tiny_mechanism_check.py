"""tiny_mechanism_check: paired gaps, size trend and carry-over statistics."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from tiny_mechanism_check import carry_stats, paired_gap, response_cube, size_contrast, size_trend  # noqa: E402


def _pairs() -> pd.DataFrame:
    # three targets in three datasets, two models; rule a beats b on two targets, loses on one
    rows = [("d1", -0.4, 0.0), ("d1", -0.2, 0.0), ("d2", -0.2, 0.0), ("d2", -0.2, 0.0), ("d3", 0.2, 0.0), ("d3", 0.2, 0.0)]
    return pd.DataFrame([dict(dataset=d, key=f"{d}__0", model=f"m{i % 2}", a=a, b=b) for i, (d, a, b) in enumerate(rows)])


def test_paired_gap_counts_targets_on_their_median() -> None:
    r = paired_gap(_pairs(), "a", "b", 100)
    assert (r["n_targets"], r["better"], r["worse"], r["tied"]) == (3, 2, 1, 0)
    assert r["median_gap_pct"] == pytest.approx(100 * np.expm1(-0.2))


def test_size_trend_sees_a_falling_share() -> None:
    rows = []
    for i, share in enumerate([1.0, 0.5, 0.0, 0.0]):
        for m in range(2):
            worse = m < round(2 * share)
            rows.append(dict(dataset=f"d{i}", key=f"d{i}__0", model=f"m{m}", r=0.1 if worse else -0.1 * (i + 1), n=i))
    t = size_trend(pd.DataFrame(rows), "r", "n", 50)
    assert t["rho_share"] < -0.9 and t["n_targets"] == 4


def test_response_cube_is_relative_to_none() -> None:
    c = pd.DataFrame([dict(dataset="d", key="d__0", model="m", recipe=r, fold=f, score=s)
                      for r, s in (("none", 2.0), ("snv", 1.0)) for f in range(3)])
    cube, ds = response_cube(c, ["m"], ["none", "snv"])
    assert cube.shape == (1, 1, 2) and list(ds) == ["d"]
    assert cube[0, 0, 0] == 0 and cube[0, 0, 1] == pytest.approx(np.log(0.5))


def test_carry_stats_identical_cubes_agree_perfectly() -> None:
    cube = np.random.default_rng(0).normal(size=(5, 4, 6))
    cube[:, :, 0] = 0
    r = carry_stats(cube, cube, [1, 2, 3, 4, 5])
    assert r["response_rho"] == pytest.approx(1) and r["profile_rho"] == pytest.approx(1)


def test_size_contrast_counts_targets_on_their_median() -> None:
    rows = []
    for i, (n_lo, group, vals) in enumerate([(0, 0, [0.2, 0.3, -0.1]), (50, 1, [-0.3, -0.2, 0.1]),
                                             (100, 2, [-0.3, -0.2, 0.1]), (200, 3, [-0.3, -0.1, -0.2])]):
        rows += [dict(dataset=f"d{i}", key=f"d{i}__0", model=f"m{m}", n_lo=n_lo, group=group, r=v) for m, v in enumerate(vals)]
    c = size_contrast(pd.DataFrame(rows), "r", 100, 50)
    assert (c["failed_small"], c["n_small"], c["failed_large"], c["n_large"]) == (1, 2, 0, 2)
    assert c["diff_pp"] == pytest.approx(50)
    assert c["pair_share_small"] == pytest.approx(100 * 3 / 6)
