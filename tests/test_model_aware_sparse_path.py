"""The truncated, cached sparse path of scripts/select_recipe_model_aware.py gives the same supports
and predictions as the full 100-alpha ``enet_path``, on the published descriptors.

Default: fold 0, one outer and one inner training set, three models, three feature sets. Set
``SPARSE_PATH_CHECK=full`` for all three folds and every model (about 20 min: the reference
computes the full path)."""

import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import select_recipe_model_aware as ma  # noqa: E402
from select_recipe_from_descriptors import _family, _prep, _ridge, fold_features  # noqa: E402

MG = ROOT / "results/main_grid"
S10 = ROOT / "results/descriptor_selector"
FULL = os.environ.get("SPARSE_PATH_CHECK") == "full"


def _reference(Xtr, Ytr, Xte):
    """The full-path implementation (it ran once per budget; here the path is computed once and
    every budget read from it, which gives the same supports)."""
    from sklearn.linear_model import enet_path

    Xc, Yc = Xtr - Xtr.mean(axis=0), Ytr - Ytr.mean(axis=0)
    _, coefs, _ = enet_path(Xc, Yc, l1_ratio=ma.SPARSE_L1_RATIO, n_alphas=100, eps=1e-3)
    nz = np.abs(coefs).sum(axis=0) > 0
    size = nz.sum(axis=0)
    out = {}
    for b in ma.SPARSE_BUDGETS:
        ok = np.flatnonzero(size <= b)
        S = np.flatnonzero(nz[:, ok[np.argmax(size[ok])]])
        fit = (np.broadcast_to(Ytr.mean(axis=0), (len(Xte), Ytr.shape[1])).copy() if len(S) == 0
               else _ridge(Xtr[:, S], Ytr, Xte[:, S]))
        out[b] = fit, S
    return out


def _training_sets(D, n_outer, n_inner):
    group = np.where(D["task_type"] == "regression", "regression", "classification")
    units = np.array([_family(d) for d in D["dataset"]])
    idx = np.flatnonzero(group == "regression")
    us = np.unique(units[idx])
    for u in us[:n_outer]:
        tr = idx[units[idx] != u]
        yield tr
        for u2 in [x for x in us if x != u][:n_inner]:
            yield tr[units[tr] != u2]


def test_truncated_path_matches_full_path():
    D = ma.load_tensor(MG / "fold_scores.csv.gz", ROOT / "configs/models/model_metadata.json",
                       MG / "analysis/degenerate_pools.csv")
    XF = fold_features(D["keys"], S10 / "meta_features_v3_benchmark.csv",
                       S10 / "meta_features_v4_benchmark.csv", S10 / "fold_descriptors.csv")
    folds = range(3) if FULL else [0]
    models = range(len(D["models"])) if FULL else [0, len(D["models"]) // 2, len(D["models"]) - 1]
    n_checked, t_ref, t_new = 0, 0.0, 0.0
    for f in folds:
        Y = D["T"][..., f]                                   # fold f's within-model scores
        for tr in _training_sets(D, 1, 1):
            te = np.setdiff1d(np.flatnonzero(D["task_type"] == "regression"), tr)
            for fs in ("unsup", "sup", "all"):
                Xa = XF[f][fs].to_numpy(dtype=float)
                Xtr, Xte = _prep(Xa[tr], Xa[te], quantile=True)
                ma._SUPPORT_CACHE.clear()
                for m in models:
                    v = D["valid"][tr, m]
                    if v.sum() < 5:
                        continue
                    y = Y[tr[v], m] - Y[tr[v], m].mean(axis=0)
                    t0 = time.time()
                    ref = _reference(Xtr[v], y, Xte)
                    t1 = time.time()
                    new = {b: ma._sparse_ridge(Xtr[v], y, Xte, b) for b in ma.SPARSE_BUDGETS}
                    t2 = time.time()
                    t_ref, t_new = t_ref + 3 * (t1 - t0), t_new + (t2 - t1)  # full path: one per budget
                    for b in ma.SPARSE_BUDGETS:
                        (ref_fit, ref_S), (fit, S) = ref[b], new[b]
                        assert np.array_equal(S, ref_S), (f, fs, D["models"][m], b, S, ref_S)
                        assert np.allclose(fit, ref_fit, rtol=1e-10, atol=1e-12)
                        n_checked += 1
    print(f"\n{n_checked} (training set, features, model, budget) checks identical; "
          f"full path {t_ref:.1f}s, truncated+cached {t_new:.1f}s ({t_ref / max(t_new, 1e-9):.0f}x)",
          flush=True)
    assert n_checked > 0
