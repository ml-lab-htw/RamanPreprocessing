"""How much does the misprinted airPLS weight update matter?

RamanBench's ``baseline_correction_airpls`` (v1.3.0) implements Eq. 9 of Zhang et al. (2010) as
printed: channels below the baseline get weight exp(t * d_j / |S|) with d_j < 0, i.e. weights in
(0, 1] that shrink with distance below the baseline. The authors' reference code uses
exp(t * |d_j| / |S|) (weights >= 1, growing with distance) and also sets both end-point weights
to exp(t * max(d_neg) / |S|). This script fits both variants, followed by SNV as in the
``airpls_snv`` recipe, next to ``none`` and ``snv`` on the Study 1 targets with simple scikit-learn
models under one shared 3-fold split, and records (a) how far the two corrected spectra differ and
(b) how far the downstream scores move compared with the snv-vs-none difference.
PLS centres only (``scale=False``), as everywhere in the study.

Runs where raman_data and raman_bench are installed (the cluster env):

    python scripts/airpls_correction_check.py \
        --dataset-lists configs/datasets/regression_bench_v1.json \
                        configs/datasets/classification_bench_v1.json \
        --max-spectra 3000 --out results/parameter_sweep/airpls_check
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.sparse import csc_matrix, diags
from scipy.sparse.linalg import spsolve
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss, mean_squared_error, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def airpls(X, corrected, lam=1e5, max_iter=15, tol=1e-3):
    """RamanBench's airPLS (corrected=False) or Zhang et al.'s reference update (corrected=True)."""
    n = X.shape[1]
    D = diags([1, -2, 1], [0, 1, 2], shape=(n - 2, n))
    H = csc_matrix(lam * D.T.dot(D))
    out = np.empty_like(X, dtype=float)
    for i in range(X.shape[0]):
        y = X[i].astype(float)
        w = np.ones(n)
        z = y.copy()
        y_abs_sum = np.sum(np.abs(y))
        for t in range(1, max_iter + 1):
            z = spsolve(csc_matrix(diags(w, 0, shape=(n, n)) + H), w * y)
            d = y - z
            neg = d < 0
            s = abs(d[neg].sum()) if neg.any() else 0.0
            if s < tol * y_abs_sum or t == max_iter:
                break
            w = np.zeros(n)
            if corrected:
                if not neg.any():  # only reachable for an all-zero spectrum (tol * 0)
                    break
                w[neg] = np.exp(t * np.abs(d[neg]) / s)
                w[0] = w[-1] = np.exp(t * d[neg].max() / s)
            else:
                w[neg] = np.exp(t * d[neg] / s)
        out[i] = y - z
    return out


def snv(X):
    sd = X.std(axis=1, keepdims=True)
    return (X - X.mean(axis=1, keepdims=True)) / np.where(sd > 0, sd, 1.0)


def _score(task, est, Xtr, ytr, Xte, yte, classes):
    est.fit(Xtr, ytr)
    if task == "regression":
        return np.sqrt(mean_squared_error(yte, np.ravel(est.predict(Xte))))
    proba = np.zeros((len(Xte), len(classes)))
    proba[:, np.searchsorted(classes, est.classes_)] = est.predict_proba(Xte)
    if len(classes) == 2:
        return roc_auc_score(yte, proba[:, 1]) if len(np.unique(yte)) == 2 else np.nan
    return log_loss(yte, np.clip(proba, 1e-15, 1), labels=classes)


def _models(task, n, p):
    if task == "regression":
        return {"PLS": lambda: PLSRegression(n_components=min(10, n // 2, p), scale=False),
                "RIDGE": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
                "KNN": lambda: KNeighborsRegressor(n_neighbors=5)}
    return {"LOGREG": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
            "KNN": lambda: KNeighborsClassifier(n_neighbors=5)}


CACHE_DIR = os.environ.get("RAMAN_BENCH_CACHE", os.path.expanduser("~/.cache/raman_bench"))


def _load(name, cache_dir):
    """Load through RamanBench's HuggingFace-mirror loader and shared cache, as the fits did."""
    from types import SimpleNamespace

    from raman_bench.benchmark import RamanBenchmark
    # fallback_to_source/mirror_revision: read by the RamanBench loader; mirror only, a failed load raises
    shim = SimpleNamespace(use_mirror=True, mirror_repo="HTW-KI-Werkstatt/RamanBench", mirror_revision=None,
                           fallback_to_source=False, cache_dir_raw=str(Path(cache_dir) / "datasets_mirror"))
    shim._load_from_mirror = lambda n: RamanBenchmark._load_from_mirror(shim, n)
    return RamanBenchmark._load_raman_dataset(shim, name)


def run_dataset(name, max_spectra, cache_dir=CACHE_DIR):
    ds = _load(name, cache_dir)
    X = np.asarray(ds.spectra, dtype=float)
    if len(X) > max_spectra:
        return [], [{"dataset": name, "skipped": f"n={len(X)}"}]
    arms = {"none": X, "snv": snv(X)}
    a_p, a_c = airpls(X, False), airpls(X, True)
    arms["airpls_snv_printed"], arms["airpls_snv_corrected"] = snv(a_p), snv(a_c)
    div = [{"dataset": name, "n": len(X), "p": X.shape[1],
            "relL1_baseline_corrected": float(np.abs(a_p - a_c).sum() / np.abs(a_p).sum()),
            "relL1_after_snv": float(np.abs(arms["airpls_snv_printed"] - arms["airpls_snv_corrected"]).sum()
                                     / np.abs(arms["airpls_snv_printed"]).sum())}]
    task = "regression" if ds.task_type.name.lower().startswith("regr") else "classification"
    Y = np.asarray(ds.targets)
    Y = Y.reshape(len(X), -1) if task == "regression" else Y.reshape(len(X), 1)
    groups = getattr(ds, "group_ids", None)
    rows = []
    for ti in range(Y.shape[1]):
        y = Y[:, ti]
        ok = ~pd.isna(y)
        if task == "classification":
            y = pd.factorize(y)[0]
            classes = np.unique(y[ok])
            cv = StratifiedKFold(3, shuffle=True, random_state=0)
        else:
            y = y.astype(float)
            classes = None
            cv = GroupKFold(3) if groups is not None and len(np.unique(groups)) >= 3 else KFold(3, shuffle=True, random_state=0)
        idx = np.where(ok)[0]
        g = None if groups is None else np.asarray(groups)[idx]
        splits = list(cv.split(idx, y[idx], g) if isinstance(cv, GroupKFold) else cv.split(idx, y[idx]))
        for mname, mk in _models(task, len(idx), X.shape[1]).items():
            for arm, Xa in arms.items():
                s = [_score(task, mk(), Xa[idx[tr]], y[idx[tr]], Xa[idx[te]], y[idx[te]], classes)
                     for tr, te in splits]
                rows.append({"dataset": name, "target_idx": ti, "task": task,
                             "metric": "rmse" if task == "regression" else ("roc_auc" if len(classes) == 2 else "log_loss"),
                             "model": mname, "arm": arm, "score": float(np.nanmean(s))})
    return rows, div


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-lists", nargs="+", required=True)
    p.add_argument("--max-spectra", type=int, default=3000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--cache-dir", default=CACHE_DIR)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    names = [n for f in a.dataset_lists for n in json.load(open(f))]
    def _safe(n):
        try:
            return run_dataset(n, a.max_spectra, a.cache_dir)
        except Exception as e:  # one broken dataset should not cost the others
            return [], [{"dataset": n, "skipped": f"{type(e).__name__}: {e}"}]

    res = Parallel(n_jobs=a.workers)(delayed(_safe)(n) for n in names)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([r for rows, _ in res for r in rows]).to_csv(out / "scores.csv", index=False)
    pd.DataFrame([d for _, div in res for d in div]).to_csv(out / "divergence.csv", index=False)


if __name__ == "__main__":
    main()
