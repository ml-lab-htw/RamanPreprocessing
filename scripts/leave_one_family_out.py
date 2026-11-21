"""Leave-one-family-out predictions shared by the recipe-selector scripts.

The outer loop holds out one family u and trains on all other families. The nested choice
(``auto_*``) also holds out an inner family v from that training set. The fit on "all families but
{u, v}" is the same for (outer u, inner v) and (outer v, inner u), and every predictor of
``select_recipe_from_descriptors.py`` and ``select_recipe_model_aware.py`` scores a held-out target from the
training rows alone. So each (excluded set, variant) is fitted once, on singletons for the outer
folds and on unordered pairs for the nested choice. All fits of a run go to one flat parallel list.

``build_caches`` returns one ``LofoCache`` per run key. A cache is called like the scripts'
``predict`` without ``D``/``X``: ``cache(variant, tr, te)``, with ``tr``/``te`` global target
indices, and it finds the excluded set from ``tr``.
"""
from __future__ import annotations

import time
import warnings
from itertools import combinations

import numpy as np
from joblib import Parallel, delayed


class LofoCache:
    def __init__(self, idx: np.ndarray, units: np.ndarray, store: dict, records: dict):
        self.idx, self.units, self.store, self.records = idx, units, store, records
        self.all_units = set(units[idx])

    def __call__(self, variant, tr, te) -> np.ndarray:
        excl = tuple(sorted(self.all_units - set(self.units[tr])))
        te_all, preds = self.store[excl]
        pos = np.searchsorted(te_all, te)
        assert len(te) and (pos < len(te_all)).all() and (te_all[pos] == te).all(), (excl, te)
        return preds[variant][pos]


def _fit_set(predict, D, X, idx, units, excl, variants, record):
    m = np.isin(units[idx], excl)
    te, tr = idx[m], idx[~m]
    rec = [] if record else None
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for v in variants:
            out[v] = predict(v, D, X, tr, te, rec) if record else predict(v, D, X, tr, te)
    return te, out, rec or []


def build_caches(predict, specs: dict, workers: int, record: bool = False) -> dict:
    """``specs``: run key -> dict(D, X, idx, units, single=[variants], pair=[nested candidates]).

    ``record``: ``predict`` takes a sixth argument, a list that collects the sparse routers'
    supports; it is passed for the singletons (outer folds) only, as in the outer loop before."""
    tasks = []
    for key, s in specs.items():
        us = sorted(set(s["units"][s["idx"]]))
        single = list(dict.fromkeys(list(s["single"]) + list(s["pair"])))
        tasks += [(key, (u,), single, record) for u in us]
        if s["pair"]:
            tasks += [(key, p, list(s["pair"]), False) for p in combinations(us, 2)]
    t0 = time.time()
    print(f"LOFO fits: {len(tasks)} excluded sets over {len(specs)} runs, {workers} workers", flush=True)
    res = Parallel(n_jobs=workers, verbose=5)(
        delayed(_fit_set)(predict, specs[k]["D"], specs[k]["X"], specs[k]["idx"], specs[k]["units"],
                          excl, vs, rec)
        for k, excl, vs, rec in tasks)
    print(f"LOFO fits done in {(time.time() - t0) / 60:.1f} min", flush=True)
    stores = {k: ({}, {}) for k in specs}
    for (k, excl, _, _), (te, out, rec) in zip(tasks, res):
        stores[k][0][excl] = (te, out)
        if len(excl) == 1:
            stores[k][1][excl[0]] = rec
    return {k: LofoCache(s["idx"], s["units"], *stores[k]) for k, s in specs.items()}
