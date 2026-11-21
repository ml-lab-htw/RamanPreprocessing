"""The shared leave-one-family-out fits of scripts/leave_one_family_out.py give the same
predictions as calling the selector scripts' ``predict`` directly for every outer fold (all
families but u) and every nested fold (all families but u and v), in both orders of a pair.

The synthetic test checks the bookkeeping. The real-data tests run both scripts' predictors on four
classification families of descriptor fold 0 and require the same pick (argmax recipe) everywhere
and values within 1e-12, so a predictor whose output for one held-out target depended on the other
held-out targets would fail here. Exact equality is too strict: a ridge prediction for the same row
can differ in the last bit (~3e-17) when BLAS multiplies a test block with a different number of
rows."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from leave_one_family_out import build_caches  # noqa: E402

MG = ROOT / "results/main_grid"
S10 = ROOT / "results/descriptor_selector"
POOLS = MG / "analysis/degenerate_pools.csv"


def _folds(idx, units):
    """(tr, te) of every outer fold and of every nested fold inside it."""
    for u in np.unique(units[idx]):
        te, tr = idx[units[idx] == u], idx[units[idx] != u]
        yield tr, te
        for v in np.unique(units[tr]):
            yield tr[units[tr] != v], tr[units[tr] == v]


def _toy_predict(variant, D, X, tr, te):
    # row-wise, depends on the training set and the variant
    return np.outer(X[te], D["w"][tr].sum()) + variant[1]


def test_cache_returns_the_direct_prediction_for_every_fold():
    rng = np.random.default_rng(0)
    units = np.array(list("aabbbcdddde"))
    idx = np.flatnonzero(units != "e")      # a group without family e
    D, X = {"w": rng.random(len(units))}, rng.random(len(units))
    variants = [("m", 0.0), ("m", 1.0)]
    cache = build_caches(_toy_predict, {"g": dict(D=D, X=X, idx=idx, units=units, single=variants,
                                                  pair=variants[1:])}, workers=1)["g"]
    n = 0
    for tr, te in _folds(idx, units):
        outer = len(np.unique(units[tr])) == len(np.unique(units[idx])) - 1
        for v in variants if outer else variants[1:]:
            np.testing.assert_array_equal(cache(v, tr, te), _toy_predict(v, D, X, tr, te))
            n += 1
    assert n == 4 * 2 + 4 * 3


@pytest.fixture(scope="module")
def real_inputs():
    if not (MG / "fold_scores.csv.gz").exists():
        pytest.skip("main-grid fold scores not available")
    pytest.importorskip("lightgbm")  # the global router of the model-aware selector
    from select_recipe_from_descriptors import _family, fold_features

    return _family, fold_features


def _subset(D, family, n_fam=4):
    units = np.array([family(d) for d in D["dataset"]])
    idx = np.flatnonzero(D["task_type"] != "regression")
    keep = np.unique(units[idx])[:n_fam]
    return idx[np.isin(units[idx], keep)], units


def _check(predict, D, X, idx, units, variants, record, recipe_axis):
    cache = build_caches(predict, {0: dict(D=D, X=X, idx=idx, units=units, single=variants,
                                           pair=variants)}, workers=4, record=record)[0]
    for tr, te in _folds(idx, units):
        for v in variants:
            direct, cached = predict(v, D, X, tr, te), cache(v, tr, te)
            np.testing.assert_allclose(cached, direct, rtol=0, atol=1e-12, err_msg=str(v))
            pick = lambda S: np.where(np.isfinite(S), S, -np.inf).argmax(axis=recipe_axis)
            np.testing.assert_array_equal(pick(cached), pick(direct), err_msg=str(v))


def test_model_aware_predictions_match_direct_calls(real_inputs):
    import select_recipe_model_aware as ma

    family, fold_features = real_inputs
    D = ma.load_tensor(MG / "fold_scores.csv.gz", ROOT / "configs/models/model_metadata.json", POOLS)
    X = fold_features(D["keys"], S10 / "meta_features_v3_benchmark.csv",
                      S10 / "meta_features_v4_benchmark.csv", S10 / "fold_descriptors.csv")[0]
    D = dict(D, Y=D["T"][..., 0], Ytrain=D["Tc"][..., 0])
    idx, units = _subset(D, family)
    variants = [("transferred", None), ("pooled_fixed_best", None), ("family_fixed_best", None),
                ("blind_ridge", "sup"), ("per_model_ridge", "sup"), ("per_family_ridge", "all"),
                ("global_lgbm", "sup"), ("per_model_sparse_b5", "sup")]
    _check(ma.predict, D, X, idx, units, variants, record=True, recipe_axis=2)    # (n_te, M, R)


def test_meta_learning_predictions_match_direct_calls(real_inputs):
    import select_recipe_from_descriptors as ml

    family, fold_features = real_inputs
    D = ml.load_scores(MG / "fold_scores.csv.gz", ["RIDGE", "PLS", "KNN"], POOLS)
    XF = fold_features(D["keys"], S10 / "meta_features_v3_benchmark.csv",
                       S10 / "meta_features_v4_benchmark.csv", S10 / "fold_descriptors.csv")
    X = {k: [x[k] for x in XF] for k in ("sup", "spectro")}
    idx, units = _subset(D, family)
    variants = ([("fixed_best", None), ("lm_argmax", None), ("lm_long_ridge", None), ("lm_long_rf", None)]
                + [(m, "sup") for m in ml.APRIORI] + [("ridge_multi", "spectro")])
    _check(ml.predict, D, X, idx, units, variants, record=False, recipe_axis=1)   # (n_te, R, 3)
