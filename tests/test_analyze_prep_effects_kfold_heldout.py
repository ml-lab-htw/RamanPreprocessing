"""Held-out fixed-best check of ``scripts/analyze_prep_effects_kfold.py`` when a dataset half has
no `none` cell for a model (as under ``--exclude-collapsed``; this once crashed with
``KeyError: 'none'``)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import analyze_prep_effects_kfold as apk  # noqa: E402

GAIN_COLS = ["heldout_gain_within_norm", "heldout_gain_global_norm",
             "insample_sel_half_gain_within_norm", "insample_sel_half_gain_global_norm",
             "insample_eval_half_gain_within_norm", "insample_eval_half_gain_global_norm"]


def _long() -> pd.DataFrame:
    """Four one-target datasets, recipes none/a/b. Model FULL has every cell; model GAPPY has no
    `none` cell on D0 and D1, so any half equal to {D0, D1} has no `none` for it."""
    rng = np.random.default_rng(0)
    rows = []
    for model in ["FULL", "GAPPY"]:
        for d in range(4):
            for recipe in ["none", "a", "b"]:
                if model == "GAPPY" and recipe == "none" and d < 2:
                    continue
                rows.append({"model": model, "recipe": recipe, "dataset": f"D{d}",
                             "key": f"D{d}__t", "within_norm_score": rng.uniform(-1, 1),
                             "within_rank": rng.uniform(1, 3),
                             "global_norm_score": rng.uniform(-1, 1),
                             "score": rng.uniform(0.5, 1.0), "time_train_s": 1.0})
    return pd.DataFrame(rows)


def test_gain_is_nan_without_none_cell() -> None:
    sums = (_long().groupby(["model", "recipe", "dataset"])
            .agg(n=("key", "size"), within_norm=("within_norm_score", "sum"),
                 within_rank=("within_rank", "sum"), global_norm=("global_norm_score", "sum"))
            .reset_index())
    gappy = sums[sums["model"] == "GAPPY"]
    assert all(np.isnan(apk._gain(gappy, {"D0", "D1"}, "a")))
    assert not any(np.isnan(apk._gain(gappy, {"D0", "D2"}, "a")))


def test_heldout_skips_splits_without_none() -> None:
    n_splits = 60
    summary, splits = apk._heldout_fixed_best(_long(), n_splits, seed=1, higher_better=True)

    gappy = splits[splits["model"] == "GAPPY"]
    full = splits[splits["model"] == "FULL"]
    assert not full[GAIN_COLS].isna().any().any()
    # The {D0, D1} half must actually occur on both sides, or the test checks nothing.
    assert gappy["insample_sel_half_gain_within_norm"].isna().any()
    assert gappy["heldout_gain_within_norm"].isna().any()
    # Within and global gains go missing together, and only for the half lacking `none`.
    for half in ["heldout", "insample_sel_half", "insample_eval_half"]:
        assert (gappy[f"{half}_gain_within_norm"].isna()
                == gappy[f"{half}_gain_global_norm"].isna()).all()
    assert (gappy["heldout_gain_within_norm"].isna()
            == gappy["insample_eval_half_gain_within_norm"].isna()).all()

    rec = summary.set_index("model")
    assert (rec.loc["FULL", ["n_splits_used", "n_splits_used_insample_sel_half",
                             "n_splits_used_insample_eval_half"]] == n_splits).all()
    g = rec.loc["GAPPY"]
    held = gappy["heldout_gain_within_norm"].dropna()
    assert g["n_splits_used"] == len(held) < n_splits
    assert g["n_splits_used_insample_sel_half"] == \
        gappy["insample_sel_half_gain_within_norm"].notna().sum() < n_splits
    assert np.isclose(g["heldout_gain_within_norm_mean"], held.mean())
    assert np.isclose(g["heldout_gain_within_norm_p2.5"], held.quantile(0.025))
    # Positive fraction over the defined splits only, not counting NaN splits as non-positive.
    assert np.isclose(g["frac_heldout_gain_within_positive"], (held > 0).mean())
    for col in GAIN_COLS:
        assert np.isfinite(g[f"{col}_mean"])

    pooled = rec.loc["__mean_over_models__"]
    assert pooled["n_splits_used"] == n_splits  # FULL is defined on every split
    assert np.isfinite(pooled["heldout_gain_within_norm_mean"])


def test_heldout_native_effect_is_mean_log_ratio_on_eval_half() -> None:
    """Lower-is-better metric: the held-out native effect is the mean over the evaluation half's
    targets of log(score_recipe / score_none) for the recipe chosen on the selection half."""
    long = _long()
    long = long[long["model"] == "FULL"]
    summary, splits = apk._heldout_fixed_best(long, 5, seed=3, higher_better=False)
    datasets = np.array(sorted(long["dataset"].unique()))
    rng = np.random.default_rng(3)
    perms = [rng.permutation(len(datasets)) for _ in range(5)]
    piv = long.pivot_table(index="dataset", columns="recipe", values="score")
    for s, p in enumerate(perms):
        row = splits[splits["split"] == s].iloc[0]
        ev = datasets[p[len(datasets) // 2:]]
        expected = np.mean(np.log(piv.loc[ev, row["selected_recipe"]] / piv.loc[ev, "none"]))
        assert np.isclose(row["heldout_native_effect"], expected)


def test_family_splits_keep_families_together() -> None:
    """With ``unit_of``, D0 and D1 (one family) always land on the same side: model GAPPY lacks
    `none` exactly on that family, so every split loses either its selection half or its
    evaluation half, never both and never neither."""
    fam = {"D0": "F0", "D1": "F0", "D2": "F1", "D3": "F1"}
    summary, splits = apk._heldout_fixed_best(_long(), 20, seed=1, higher_better=True,
                                              unit_of=fam.get)
    gappy = splits[splits["model"] == "GAPPY"]
    sel_nan = gappy["insample_sel_half_gain_within_norm"].isna()
    eval_nan = gappy["heldout_gain_within_norm"].isna()
    assert (sel_nan ^ eval_nan).all()
    assert (summary["n_units"] == 2).all()


def test_family_blocking_averages_within_family() -> None:
    """The family blocking has one row per dataset family (FAMILY_PREFIXES), not per dataset."""
    rows = [{"model": "M", "key": f"{d}__t", "dataset": d, "recipe": r, "within_rank": rank}
            for d in ["fuel_benchtop", "fuel_handheld", "alzheimer"]
            for r, rank in [("none", 2.0), ("a", 1.0)]]
    ranks = apk._block_ranks(pd.DataFrame(rows), "family")
    assert sorted(ranks.index) == ["alzheimer", "fuel"]
