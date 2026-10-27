"""The normalised score and the rank statistics every study is built on."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import analyze_prep_effects as ape
import analyze_prep_effects_kfold as apk


# --- normalised score: best = 1, median = 0, clipped to [0, 1] -------------------------------

def test_best_scores_one_and_median_scores_zero():
    pool = pd.Series([0.6, 0.7, 0.8, 0.9, 1.0])
    assert ape._rank_and_norm(pool, 1.0, higher_better=True) == (1, 1.0)
    assert ape._rank_and_norm(pool, 0.8, higher_better=True) == (3, 0.0)
    rank, norm = ape._rank_and_norm(pool, 0.9, higher_better=True)
    assert rank == 2 and norm == pytest.approx(0.5)


def test_below_median_is_clipped_to_zero():
    pool = pd.Series([0.1, 0.5, 0.6, 0.7, 0.9])
    assert ape._rank_and_norm(pool, 0.1, higher_better=True) == (5, 0.0)


def test_lower_is_better_metrics_are_oriented():
    rmse = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    assert ape._rank_and_norm(rmse, 1.0, higher_better=False) == (1, 1.0)
    assert ape._rank_and_norm(rmse, 3.0, higher_better=False) == (3, 0.0)
    assert ape._rank_and_norm(rmse, 5.0, higher_better=False) == (5, 0.0)


def test_degenerate_pool_scores_zero():
    """A pool whose best equals its median (e.g. a collapsed model) carries no information."""
    pool = pd.Series([0.5, 0.5, 0.5, 0.9])
    assert ape._rank_and_norm(pool, 0.5, higher_better=True)[1] == 0.0
    assert ape._rank_and_norm(pd.Series([0.5] * 4), 0.5, higher_better=True) == (1, 0.0)


def test_ties_share_the_competition_rank():
    pool = pd.Series([0.9, 0.9, 0.5])
    assert ape._rank_and_norm(pool, 0.9, higher_better=True)[0] == 1
    assert ape._rank_and_norm(pool, 0.5, higher_better=True)[0] == 3


def test_normalised_score_is_invariant_to_affine_metric_changes():
    pool = pd.Series([0.2, 0.4, 0.5, 0.7, 0.8])
    for value in pool:
        a = ape._rank_and_norm(pool, value, True)
        b = ape._rank_and_norm(pool * 7.0 + 3.0, value * 7.0 + 3.0, True)
        assert a[0] == b[0] and a[1] == pytest.approx(b[1])


def _toy_long() -> pd.DataFrame:
    rows = []
    scores = {("A", "t1"): [1.0, 2.0, 3.0], ("A", "t2"): [3.0, 2.0, 1.0],
              ("B", "t1"): [0.5, 0.6, 0.7], ("B", "t2"): [5.0, 5.0, 5.0]}
    for (model, key), vals in scores.items():
        for recipe, s in zip(["none", "snv", "sg"], vals):
            rows.append({"model": model, "key": key, "recipe": recipe, "score": s})
    return pd.DataFrame(rows)


def test_within_model_pool_is_one_model_on_one_target():
    out = ape._add_within_model_stats(_toy_long(), higher_better=False).set_index(["model", "key", "recipe"])
    assert out.loc[("A", "t1", "none"), "within_norm_score"] == 1.0  # lowest RMSE of A on t1
    assert out.loc[("A", "t2", "sg"), "within_norm_score"] == 1.0
    assert out.loc[("A", "t1", "snv"), "within_norm_score"] == 0.0  # the median
    assert (out.loc[("B", "t2"), "within_norm_score"] == 0.0).all()  # constant pool


def test_global_pool_spans_every_model_and_recipe_of_a_target():
    out = ape._add_global_stats(_toy_long(), higher_better=False).set_index(["model", "key", "recipe"])
    assert out.loc[("B", "t1", "none"), "global_rank"] == 1
    assert out.loc[("B", "t1", "none"), "global_norm_score"] == 1.0
    assert out.loc[("A", "t1", "sg"), "global_rank"] == 6


# --- Friedman / Nemenyi -------------------------------------------------------------------------

def test_nemenyi_cd_matches_demsar_table():
    # Demsar (2006), Table 5a: q_0.05 = 1.960 (k = 2), 2.343 (k = 3), 3.164 (k = 10).
    for k, q in [(2, 1.960), (3, 2.343), (10, 3.164)]:
        n = 30
        assert ape._nemenyi_cd(k, n, 0.05) == pytest.approx(q * np.sqrt(k * (k + 1) / (6 * n)), abs=2e-3)


def test_nemenyi_cd_shrinks_with_more_blocks():
    assert ape._nemenyi_cd(23, 1000) < ape._nemenyi_cd(23, 100) < ape._nemenyi_cd(23, 10)


def test_cd_cliques_are_maximal_runs_within_cd():
    avg = pd.Series([1.0, 1.5, 2.2, 4.0, 4.3], index=list("abcde"))
    assert ape._cd_cliques(avg, cd=1.0) == [(0, 1), (1, 2), (3, 4)]
    assert ape._cd_cliques(avg, cd=10.0) == [(0, 4)]
    assert ape._cd_cliques(avg, cd=0.1) == []


def test_block_ranks_rank_recipes_within_each_block_and_drop_incomplete_blocks():
    long = pd.DataFrame({
        "model": ["A"] * 6 + ["B"] * 2,
        "key": ["t1"] * 3 + ["t2"] * 3 + ["t1"] * 2,
        "dataset": ["d1"] * 8,
        "recipe": ["none", "snv", "sg"] * 2 + ["none", "snv"],
        "within_rank": [3, 1, 2, 1, 2, 2, 1, 2],
    })
    ranks = apk._block_ranks(long, "model_target")
    assert list(ranks.index) == [("A", "t1"), ("A", "t2")]  # B lacks `sg`
    assert ranks.loc[("A", "t2")].to_dict() == {"none": 1.0, "sg": 2.5, "snv": 2.5}
    with pytest.raises(ValueError):
        apk._block_ranks(long, "nonsense")


def test_friedman_detects_a_consistent_winner_and_not_noise():
    rng = np.random.default_rng(0)
    n, k = 40, 5
    consistent = pd.DataFrame(np.tile(np.arange(1, k + 1, dtype=float), (n, 1)),
                              columns=[f"r{i}" for i in range(k)])
    summary, avg, pairs = apk._friedman_nemenyi(consistent, alpha=0.05)
    assert summary["friedman_p"] < 1e-10
    assert list(avg.index) == [f"r{i}" for i in range(k)]
    assert pairs.loc[(pairs.recipe_better == "r0") & (pairs.recipe_worse == "r4"), "separated"].item()

    # Cyclic Latin square: every recipe takes every rank equally often, so no recipe differs.
    balanced = pd.DataFrame([np.roll(np.arange(1, k + 1, dtype=float), i) for i in range(n)],
                            columns=[f"r{i}" for i in range(k)])
    summary, avg, pairs = apk._friedman_nemenyi(balanced, alpha=0.05)
    assert summary["friedman_p"] == pytest.approx(1.0)
    assert np.allclose(avg, (k + 1) / 2)
    assert not pairs["separated"].any()

    # Shuffling the rows of the consistent matrix changes nothing (blocks are exchangeable).
    shuffled = consistent.iloc[rng.permutation(n)]
    assert apk._friedman_nemenyi(shuffled, 0.05)[0]["friedman_chi2"] == pytest.approx(
        apk._friedman_nemenyi(consistent, 0.05)[0]["friedman_chi2"])


def test_snap_near_ties_merges_solver_noise_only():
    cells = pd.DataFrame({"key": ["t"] * 4, "score": [1.0, 1.0 + 1e-12, 1.5, 2.0]})
    snapped = apk._snap_near_ties(cells, rtol=1e-9)
    assert snapped["score"].iloc[0] == snapped["score"].iloc[1]
    assert snapped["score"].nunique() == 3
    assert apk._snap_near_ties(cells, rtol=0.0) is cells


# --- Bradley-Terry ratings ----------------------------------------------------------------------

def test_bradley_terry_orders_by_wins_and_is_symmetric_for_balanced_records():
    wins = np.array([[0, 8, 9], [2, 0, 7], [1, 3, 0]], dtype=float)
    beta = apk._bt_fit_counts(wins)
    assert beta[0] > beta[1] > beta[2]

    balanced = np.full((3, 3), 5.0)
    np.fill_diagonal(balanced, 0.0)
    assert np.allclose(apk._bt_fit_counts(balanced), 0.0, atol=1e-6)
