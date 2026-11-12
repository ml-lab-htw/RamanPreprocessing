"""Verdict logic and ranking agreement of ``scripts/analyze_study5_kfold.py``.

The synthetic cases are the ones the validation of Study 5's consistency criterion
used (clearly consistent, mixed, single-dataset), plus the two-dataset case that decision D2
makes descriptive.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import analyze_study5_kfold as s5  # noqa: E402


def _benefit(family: str, per_dataset: dict[str, list[float]]) -> pd.DataFrame:
    rows = []
    for dataset, values in per_dataset.items():
        for i, v in enumerate(values):
            rows.append({"family": family, "variant": "snv", "metric": "rmse", "dataset": dataset,
                         "key": f"{dataset}__{i}", "model": "PLS", "benefit_vs_none": v,
                         "collapsed": False})
    return pd.DataFrame(rows)


def _verdict(frame: pd.DataFrame) -> str:
    return s5.family_consistency(frame, n_boot=500)["verdict"].iloc[0]


def test_consistent_family_helps():
    frame = _benefit("f", {f"D{d}": [0.2 + 0.01 * d, 0.25] for d in range(4)})
    assert _verdict(frame) == "consistent-helps"


def test_consistent_family_hurts():
    frame = _benefit("f", {f"D{d}": [-0.2 - 0.01 * d] for d in range(3)})
    assert _verdict(frame) == "consistent-hurts"


def test_mixed_family_is_inconsistent():
    frame = _benefit("f", {"D0": [0.3], "D1": [-0.3], "D2": [0.25], "D3": [-0.25]})
    assert _verdict(frame) == "inconsistent"


def test_single_dataset_family_not_applicable():
    frame = _benefit("f", {"D0": [0.3, 0.4, 0.5]})
    assert _verdict(frame) == "not-applicable (single dataset)"


def test_two_dataset_family_descriptive_only():
    out = s5.family_consistency(_benefit("f", {"D0": [0.3], "D1": [0.4]}), n_boot=500)
    assert out["verdict"].iloc[0] == "descriptive (2 datasets)"
    assert np.isnan(out["ci_lo"].iloc[0])
    assert out["mean_benefit_vs_none"].iloc[0] == pytest.approx(0.35)


def test_equal_weight_per_dataset():
    # D0 has three targets, D1 one: the point estimate is the mean of the dataset means.
    frame = _benefit("f", {"D0": [0.0, 0.0, 0.0], "D1": [0.6], "D2": [0.3]})
    assert s5.family_consistency(frame, n_boot=0)["mean_benefit_vs_none"].iloc[0] == pytest.approx(0.3)


def test_kendalls_w_extremes():
    same = np.array([[1.0, 2.0, 3.0, 4.0]] * 3)
    assert s5.kendalls_w(same) == pytest.approx(1.0)
    opposite = np.array([[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]])
    assert s5.kendalls_w(opposite) == pytest.approx(0.0)


def test_ranking_agreement_detects_concordant_family():
    rng = np.random.default_rng(0)
    rows = []
    recipes = [f"r{i}" for i in range(8)]
    for d in range(10):
        family = "A" if d < 4 else f"single{d}"
        scores = np.arange(8, dtype=float) if family == "A" else rng.permutation(8).astype(float)
        for recipe, s in zip(recipes, scores):
            rows.append({"metric": "rmse", "dataset": f"D{d}", "family": family,
                         "variant": recipe, "norm_score": s / 7.0})
    out = s5.ranking_agreement(pd.DataFrame(rows))
    a = out[out["family"].eq("A")].iloc[0]
    assert a["kendalls_w"] == pytest.approx(1.0)
    assert a["exact_enumeration"]  # C(10, 4) = 210 subsets
    assert a["p_value"] < 0.05


def test_uniform_bagging_drops_mixed_pools():
    cells = pd.DataFrame({
        "vgroup": ["fixed"] * 4, "model": ["PLS", "PLS", "RF", "RF"],
        "key": ["k", "k", "k", "k"], "n_bag_folds": [3, 8, 3, 3],
    })
    kept = s5._uniform_bagging(cells)
    assert set(kept["model"]) == {"RF"}


def test_refit_scores_replace_matching_rows(tmp_path):
    cols = ["framework", "recipe", "key", "repeat", "fold", "metric", "score", "n_bag_folds",
            "time_limit", "constant_prediction", "err"]
    main = pd.DataFrame([["PLS", "snv", "d__0", 0, f, "rmse", 1.0, 8, 3600.0, False, np.nan]
                         for f in range(3)], columns=cols)
    refit = pd.DataFrame([["PLS", "snv", "d__0", 0, 1, "rmse", 0.5, 3, 18000.0, False, np.nan]],
                         columns=cols)
    main.to_csv(tmp_path / "main.csv", index=False)
    refit.to_csv(tmp_path / "refit.csv", index=False)
    (tmp_path / "js.txt").write_text("".join(
        f"configs/x/snv.json d 0 PLS 0 {f}\n" for f in range(3)))
    folds, _ = s5.load_folds(tmp_path / "main.csv", tmp_path / "js.txt", [tmp_path / "refit.csv"])
    by_fold = folds.set_index("fold")
    assert by_fold.loc[1, "score"] == 0.5 and by_fold.loc[1, "n_bag_folds"] == 3
    assert by_fold.loc[0, "score"] == 1.0 and by_fold.loc[0, "source"] == "main"
    assert len(folds) == 3


def test_drop_excluded_families_removes_only_their_datasets():
    manifest = {"families": {"keep": {"datasets": ["a", "b"]}, "drop": {"datasets": ["c"]}},
                "excluded_families": {"families": ["drop"]}}
    folds = pd.DataFrame({"dataset": ["a", "b", "c", "c", "lange"], "score": range(5)})
    out = s5.drop_excluded_families(folds, manifest)
    assert out["dataset"].tolist() == ["a", "b", "lange"]
    with pytest.raises(ValueError):
        s5.drop_excluded_families(folds, {**manifest, "excluded_families": {"families": ["nope"]}})


def test_manifest_excludes_the_provider_preprocessed_families():
    """The families left out are exactly those whose datasets the benchmark's provider filter
    removes (configs/datasets/benchmark_funnel.json)."""
    import json
    manifest = json.loads((REPO_ROOT / "configs/dataset_specific_ablation/manifest.json").read_text())
    excluded = manifest["excluded_families"]["families"]
    funnel = json.loads((REPO_ROOT / "configs/datasets/benchmark_funnel.json").read_text())
    provider = set(funnel["provider_preprocessed"])
    for family, spec in manifest["families"].items():
        assert (family in excluded) == (set(spec["datasets"]) <= provider), family
