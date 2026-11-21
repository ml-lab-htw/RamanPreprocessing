#!/usr/bin/env python
r"""Descriptor selector: meta-learning the preprocessing recipe for a new dataset.

Exploratory; reported in the ESI section on choosing a recipe from dataset descriptors (docs/studies.md, Descriptor selector).

Scores are native. Study
1's per-fold results (``cell_scores.csv`` of the subject-grouped main grid) become the per-fold
change against ``none`` of the same model and target (``fold_gain``: minus the log RMSE ratio, the
balanced-accuracy difference; higher = better, ``none`` = 0). Selectors are trained on these gains
capped at +-``CAP`` (a tenfold RMSE change) and scored on the uncapped gains. The recipe score a
selector is judged on is the mean over the *pool* models, all
models except the landmark models (default RIDGE, PLS, KNN), so landmarking never sees the
models it is judged on. Every method is evaluated per outer fold f of the target: it may use the
target's other two folds (landmarks, self-selection) but is scored on fold f; the target's score
is the mean over its three folds. A-priori methods use nothing of the target but its features.

Methods (all fitted on the other families only, leave-one-family-out within a task group):

- references: ``oracle`` (best recipe on fold f), ``self_select`` (best recipe on the other two
  folds with all pool models: running the whole grid), ``chance`` (uniform recipe),
  ``fixed_best`` (best mean recipe on the training families), ``none``;
- a priori from meta-features: ``rf_cls`` (v3: random forest on the best recipe), ``knn``,
  ``ridge_multi`` (multi-output ridge on the 23 scores, shrinks to fixed-best), ``rf_multi``,
  ``lowrank`` (collaborative filtering: SVD of the training score matrix, ridge from features to
  the latent factors), ``lgbm_rank`` (LambdaRank, group = target), ``portfolio`` (random forest
  choosing among a greedy 4-recipe portfolio), ``fs_ridge`` (ridge on the 30 features most
  correlated with the leading score components, chosen in-fold);
- landmarking (the target's own cheap fits on its other two folds): ``lm_argmax`` (the landmark
  models' best recipe), ``lm_<model>``, ``lm_long_ridge`` / ``lm_long_rf`` (a model of the pool
  score from the landmark scores of that recipe, the recipe's prior and its identity, trained on
  the other families' (target, fold, recipe) rows), ``lm_long_rf_meta`` (plus meta-features);
- ``auto_apriori`` / ``auto_landmark``: the variant (method x feature set) with the best inner
  leave-one-family-out score on the training families, applied to the held-out family -- the
  selection-free estimate of what the whole search is worth.

Budget curve: candidates ordered by a method's predicted scores, the top k evaluated with the
pool models on the other two folds, the best of them scored on fold f (k = 1..23).

Standalone (raman_bench env, which has scikit-learn and LightGBM):
    python scripts/select_recipe_from_descriptors.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from recipe_rule import median_rule  # noqa: E402
from leave_one_family_out import build_caches  # noqa: E402

HIGHER_BETTER = {"roc_auc": True, "log_loss": False, "rmse": False, "balanced_accuracy": True}
ID_V3 = ["key", "dataset_id", "target_idx", "task_type", "n_samples_used", "n_channels_used"]
SEED = 0
CAP = float(np.log(10))  # training targets capped at a tenfold RMSE change
FAMILY_PREFIXES = ["adenine_", "amino_acids_", "bioprocess_analytes_", "cancer_cell_", "ecoli_", "fuel_",
                   "microgel_size_", "sugar_mixtures_"]
APRIORI = ["rf_cls", "knn", "ridge_multi", "rf_multi", "lowrank", "lgbm_rank", "portfolio", "fs_ridge"]
# Tabular foundation models (TabArena classes, as in Study 1 and analyze_recipe_selector.py); they
# need a CUDA GPU (Kumo's Triton kernels), so run them on a GPU machine with ``--preset fm``.
FMS = ["tabpfn", "tabicl", "kumo"]


def _fm(name: str, num_gpus: int):
    from analyze_recipe_selector import _FoundationModel

    return _FoundationModel(name, "regression", num_gpus)
LANDMARK = ["lm_long_ridge", "lm_long_rf", "lm_long_rf_meta"]


def _family(d: str) -> str:
    return next((p.rstrip("_") for p in FAMILY_PREFIXES if d.startswith(p)), d)


# ----------------------------------------------------------------------------- data
def fold_gain(c: pd.DataFrame) -> pd.Series:
    """Per-fold change of each row against ``none`` of the same (model, target, fold), higher =
    better: minus the log RMSE ratio (regression), the balanced-accuracy difference
    (classification). ``c``: repeat-0 fold rows of cell_scores.csv."""
    assert set(c["metric"]) <= {"rmse", "balanced_accuracy"}, set(c["metric"])
    base = c[c["recipe"] == "none"].set_index(["model", "key", "fold"])["score"]
    x0 = c.set_index(["model", "key", "fold"]).index.map(base).to_numpy(dtype=float)
    x = c["score"].to_numpy(dtype=float)
    assert np.isfinite(x0).all(), "fold rows without a none fit"
    return pd.Series(np.where(c["metric"] == "rmse", -np.log(x / x0), x - x0), index=c.index)


def points(x, group: str):
    """Internal gain -> reported units: % change in RMSE (negative = better) or pp of balanced
    accuracy (positive = better)."""
    x = np.asarray(x, dtype=float)
    return 100.0 * (np.exp(-x) - 1.0) if group == "regression" else 100.0 * x


def points_ci(lo, hi, group: str) -> tuple[float, float]:
    """An interval of gains in reported units, ordered (the RMSE conversion reverses it)."""
    a, b = float(points(lo, group)), float(points(hi, group))
    return min(a, b), max(a, b)


def with_points(r: dict, group: str) -> dict:
    """Adds ``<col>_pts`` (reported units) for ``mean`` and every ``vs_*``/``gain`` value with
    ``_lo``/``_hi`` bounds in a summary row; a difference of gains converts to the relative change
    of the selector against the reference (% RMSE) or to pp."""
    out = dict(r)
    for k in [k for k in r if k in ("mean", "median") or ((k.startswith("vs_") or k == "gain") and f"{k}_lo" in r)]:
        out[f"{k}_pts"] = float(points(r[k], group))
        if f"{k}_lo" in r:
            out[f"{k}_lo_pts"], out[f"{k}_hi_pts"] = points_ci(r[f"{k}_lo"], r[f"{k}_hi"], group)
    return out


def native_effect_tensor(c: pd.DataFrame, keys, models, recipes):
    """Native effects against ``none`` per (target, model, recipe), (K, M, R), on the internal
    scale of ``recipe_rule`` (log RMSE ratio; minus the balanced-accuracy difference) from the
    fold-mean score: the input of the median rule. ``c``: repeat-0 fold rows of cell_scores.csv."""
    cell = c.groupby(["key", "model", "recipe"]).agg(score=("score", "mean"),
                                                    metric=("metric", "first"))
    ref = cell.xs("none", level="recipe").reindex(cell.index.droplevel("recipe"))
    hb = cell["metric"].map(HIGHER_BETTER).to_numpy(dtype=bool)
    x, x0 = cell["score"].to_numpy(), ref["score"].to_numpy()
    eff = np.where(hb, -(x - x0), np.log(np.where(hb, 1.0, x / x0)))
    E = np.full((len(keys), len(models), len(recipes)), np.nan)
    pos = [{v: i for i, v in enumerate(vals)} for vals in (keys, models, recipes)]
    E[tuple(cell.index.get_level_values(lvl).map(p).to_numpy() for lvl, p in zip(("key", "model", "recipe"), pos))] = eff
    return E


def load_scores(path: Path, landmarks: list[str], pools: Path | None = None):
    c = pd.read_csv(path, usecols=["model", "recipe", "key", "dataset", "fold", "metric", "score",
                                   "task_type", "repeat", "time_train_s"], low_memory=False)
    c = c[c["repeat"] == 0]
    if pools is not None:  # the all-tied (model, target) pools, as in the main analyses
        tied = pd.read_csv(pools, usecols=["model", "key"]).set_index(["model", "key"]).index
        c = c[~c.set_index(["model", "key"]).index.isin(tied)]
    c["gain"] = fold_gain(c)
    keys = sorted(c["key"].unique())
    models = sorted(c["model"].unique())
    recipes = sorted(c["recipe"].unique())
    T = np.full((len(keys), len(models), len(recipes), 3), np.nan)
    ki = {k: i for i, k in enumerate(keys)}
    mi = {m: i for i, m in enumerate(models)}
    ri = {r: i for i, r in enumerate(recipes)}
    T[c["key"].map(ki), c["model"].map(mi), c["recipe"].map(ri), c["fold"].astype(int)] = c["gain"]
    Tc = np.clip(T, -CAP, CAP)                               # training copy
    pool = [mi[m] for m in models if m not in landmarks]
    lm = [mi[m] for m in landmarks]
    P = np.nanmean(T[:, pool], axis=1)                       # (K, R, 3), scoring
    Ptrain = np.nanmean(Tc[:, pool], axis=1)                 # (K, R, 3), training
    L = Tc[:, lm]                                            # (K, nL, R, 3), landmark inputs
    info = lambda A: (A.sum(axis=-1, keepdims=True) - A) / 2  # mean of the other two folds
    keymeta = c.drop_duplicates("key").set_index("key").loc[keys, ["dataset", "task_type"]]
    Eff = native_effect_tensor(c, keys, models, recipes)
    return dict(keys=keys, recipes=recipes, P=P, Ptrain=Ptrain, Pinfo=info(P), Linfo=info(L), Y=Ptrain.mean(axis=2),
                Eff=Eff[:, pool],
                landmarks=landmarks, task_type=keymeta["task_type"].to_numpy(),
                dataset=keymeta["dataset"].to_numpy())


LABEL_FREE_PREFIXES = ("raman_", "change_", "meta_", "ax_", "sp_", "c22")


def load_features(keys: list[str], v3: Path, v4: Path) -> dict[str, pd.DataFrame]:
    return features_from_frames(keys, pd.read_csv(v3), pd.read_csv(v4))


def fold_features(keys: list[str], v3: Path, v4: Path, fold_desc: Path) -> list[dict[str, pd.DataFrame]]:
    """``load_features`` once per outer fold, with every label-using descriptor (v3 pymfe, v4
    ``mfe2_*`` and ``sup_*``) replaced by its value on that fold's training rows
    (``compute_fold_descriptors.py``); the label-free ones
    (``LABEL_FREE_PREFIXES``) stay per target."""
    a, b, fd = pd.read_csv(v3), pd.read_csv(v4), pd.read_csv(fold_desc)
    ids = set(ID_V3) | {"dataset_id", "target_idx", "task_type"}
    out = []
    for f in range(3):
        x = fd[fd["fold"] == f].set_index("key")
        missing_keys = sorted(set(keys) - set(x.index))
        assert not missing_keys, f"fold {f}: no fold descriptors for {missing_keys}"
        frames = []
        for frame in (a, b):
            frame = frame.set_index("key").copy()
            lab = [c for c in frame.columns if c not in ids and not c.startswith(LABEL_FREE_PREFIXES)]
            missing = sorted(set(lab) - set(x.columns))
            assert not missing, f"fold {f}: label-using descriptors without a fold value: {missing[:10]}"
            frame[lab] = x.reindex(frame.index)[lab].to_numpy()
            frames.append(frame.reset_index())
        out.append(features_from_frames(keys, *frames))
    return out


def features_from_frames(keys: list[str], a: pd.DataFrame, b: pd.DataFrame) -> dict[str, pd.DataFrame]:
    a = a.set_index("key")
    a = a.drop(columns=[c for c in ID_V3 if c in a.columns])
    b = b.set_index("key")
    b = b.drop(columns=[c for c in ["dataset_id", "target_idx", "task_type"] if c in b.columns])
    allf = a.join(b, how="outer").reindex(keys).apply(pd.to_numeric, errors="coerce")
    cols = allf.columns
    unsup = [c for c in cols if c.startswith(LABEL_FREE_PREFIXES)]
    sets = {
        "v3": allf[[c for c in a.columns]],
        "unsup": allf[unsup],                                  # label-free, truly a priori
        "spectro": allf[[c for c in cols if c.startswith(("raman_", "meta_", "ax_", "sp_"))]],
        "sup": allf[[c for c in cols if c.startswith("sup_")]],  # preprocessing probes
        "mfe": allf[[c for c in cols if not c.startswith(("raman_", "change_", "meta_", "ax_",
                                                           "sp_", "c22", "sup_"))]],
        "all": allf,
    }
    return {k: v for k, v in sets.items() if v.shape[1] > 0}


# ----------------------------------------------------------------------------- helpers
def _prep(Xtr: np.ndarray, Xte: np.ndarray, quantile: bool = False):
    Xtr = np.where(np.isfinite(Xtr), Xtr, np.nan)
    Xte = np.where(np.isfinite(Xte), Xte, np.nan)
    keep = ~np.isnan(Xtr).all(axis=0)
    Xtr, Xte = Xtr[:, keep], Xte[:, keep]
    med = np.nanmedian(Xtr, axis=0)
    Xtr = np.where(np.isnan(Xtr), med, Xtr)
    Xte = np.where(np.isnan(Xte), med, Xte)
    var = Xtr.std(axis=0) > 1e-12
    Xtr, Xte = Xtr[:, var], Xte[:, var]
    if quantile:
        from sklearn.preprocessing import QuantileTransformer

        qt = QuantileTransformer(n_quantiles=min(len(Xtr), 100), output_distribution="normal",
                                 random_state=SEED).fit(Xtr)
        Xtr, Xte = qt.transform(Xtr), qt.transform(Xte)
    return Xtr, Xte


def _ridge(Xtr, Ytr, Xte):
    from sklearn.linear_model import RidgeCV

    m = RidgeCV(alphas=np.logspace(-1, 5, 13)).fit(Xtr, Ytr)
    return m.predict(Xte)


# ----------------------------------------------------------------------------- a-priori methods
def apriori_scores(method: str, Xtr, Ytr, Xte, num_gpus: int = 0) -> np.ndarray:
    """Predicted recipe scores (n_te, R) from meta-features."""
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

    R = Ytr.shape[1]
    prior = Ytr.mean(axis=0)
    if method.startswith("fm_"):
        # One row per (target, recipe): meta-features, recipe one-hot and the recipe's prior.
        Xtr, Xte = _prep(Xtr, Xte)
        eye = np.eye(R)
        long = lambda X: np.hstack([np.repeat(X, R, axis=0), np.tile(eye, (len(X), 1)),
                                    np.tile(prior, len(X))[:, None]])
        m = _fm(method[3:], num_gpus).fit(long(Xtr), Ytr.reshape(-1))
        return np.asarray(m.predict(long(Xte)), dtype=float).reshape(len(Xte), R)
    if method == "rf_cls":
        Xtr, Xte = _prep(Xtr, Xte)
        y = Ytr.argmax(axis=1)
        if len(np.unique(y)) == 1:
            out = np.zeros((len(Xte), R)); out[:, y[0]] = 1; return out
        m = RandomForestClassifier(500, random_state=SEED, n_jobs=1).fit(Xtr, y)
        out = np.zeros((len(Xte), R)); out[:, m.classes_] = m.predict_proba(Xte)
        return out + 1e-6 * prior
    if method == "knn":
        Xtr, Xte = _prep(Xtr, Xte, quantile=True)
        d = ((Xte[:, None] - Xtr[None]) ** 2).sum(axis=2)
        nn = np.argsort(d, axis=1)[:, :5]
        return Ytr[nn].mean(axis=1)
    if method == "ridge_multi":
        Xtr, Xte = _prep(Xtr, Xte, quantile=True)
        return _ridge(Xtr, Ytr - prior, Xte) + prior
    if method == "fs_ridge":
        Xtr, Xte = _prep(Xtr, Xte, quantile=True)
        Yc = Ytr - prior
        U, S, _ = np.linalg.svd(Yc, full_matrices=False)
        Z = U[:, :3] * S[:3]
        Xs = (Xtr - Xtr.mean(0)) / (Xtr.std(0) + 1e-12)
        Zs = (Z - Z.mean(0)) / (Z.std(0) + 1e-12)
        corr = np.abs(Xs.T @ Zs / len(Xs)).max(axis=1)
        top = np.argsort(corr)[::-1][:30]
        return _ridge(Xtr[:, top], Yc, Xte[:, top]) + prior
    if method == "rf_multi":
        Xtr, Xte = _prep(Xtr, Xte)
        m = RandomForestRegressor(500, min_samples_leaf=3, max_features=0.33, random_state=SEED,
                                  n_jobs=1).fit(Xtr, Ytr)
        return m.predict(Xte)
    if method == "lowrank":
        Xtr, Xte = _prep(Xtr, Xte, quantile=True)
        Yc = Ytr - prior
        U, S, Vt = np.linalg.svd(Yc, full_matrices=False)
        k = min(3, len(S))
        Zhat = _ridge(Xtr, U[:, :k] * S[:k], Xte)
        return prior + Zhat @ Vt[:k]
    if method == "lgbm_rank":
        import lightgbm as lgb

        Xtr, Xte = _prep(Xtr, Xte)
        eye = np.eye(R)
        long = lambda X: np.hstack([np.repeat(X, R, axis=0), np.tile(eye, (len(X), 1)),
                                    np.tile(prior, len(X))[:, None]])
        rel = np.clip(np.rint(Ytr * 4), 0, 4).astype(int).reshape(-1)
        m = lgb.LGBMRanker(objective="lambdarank", n_estimators=300, learning_rate=0.05,
                           num_leaves=7, min_child_samples=10, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.5, random_state=SEED, verbose=-1, n_jobs=1)
        m.fit(long(Xtr), rel, group=[R] * len(Xtr))
        return m.predict(long(Xte)).reshape(len(Xte), R)
    if method == "portfolio":
        chosen = []
        for _ in range(4):
            best = max((r for r in range(R) if r not in chosen),
                       key=lambda r: Ytr[:, chosen + [r]].max(axis=1).mean())
            chosen.append(best)
        y = np.array(chosen)[Ytr[:, chosen].argmax(axis=1)]
        Xtr, Xte = _prep(Xtr, Xte)
        out = np.full((len(Xte), R), -1.0)
        if len(np.unique(y)) == 1:
            out[:, y[0]] = 1; return out
        from sklearn.ensemble import RandomForestClassifier

        m = RandomForestClassifier(500, min_samples_leaf=2, random_state=SEED, n_jobs=1).fit(Xtr, y)
        out[:, m.classes_] = m.predict_proba(Xte)
        return out
    raise ValueError(method)


# ----------------------------------------------------------------------------- landmark methods
def landmark_scores(method: str, D: dict, tr: np.ndarray, te: np.ndarray, Xtr=None, Xte=None):
    """Predicted pool scores (n_te, R, 3) from the target's landmark fits on its other folds."""
    Linfo, P = D["Linfo"], D["P"]
    R = P.shape[1]
    prior = D["Y"][tr].mean(axis=0)
    if method == "lm_argmax":
        return Linfo[te].mean(axis=1)
    if method.startswith("lm_") and method[3:] in D["landmarks"]:
        return Linfo[te][:, D["landmarks"].index(method[3:])]

    def rows(idx, X=None):
        L = Linfo[idx]                                     # (n, nL, R, 3)
        n = len(idx)
        Lm = L.mean(axis=1)                                # (n, R, 3)
        pct = Lm.argsort(axis=1).argsort(axis=1) / (R - 1)
        parts = [L.transpose(0, 3, 2, 1).reshape(n * 3 * R, -1),           # (k, f, r) order
                 Lm.transpose(0, 2, 1).reshape(-1, 1), pct.transpose(0, 2, 1).reshape(-1, 1),
                 np.tile(prior, n * 3)[:, None], np.tile(np.eye(R), (n * 3, 1))]
        if X is not None:
            parts.append(np.repeat(X, 3 * R, axis=0))
        return np.hstack(parts)

    y = D["Ptrain"][tr].transpose(0, 2, 1).reshape(-1)
    meta = method.endswith("_meta")
    if meta:
        Xtr, Xte = _prep(Xtr, Xte)
    Ztr, Zte = rows(tr, Xtr if meta else None), rows(te, Xte if meta else None)
    learner = method[len("lm_long_"):].removesuffix("_meta")
    if learner == "ridge":
        from sklearn.linear_model import RidgeCV

        m = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(Ztr, y)
    elif learner == "rf":
        from sklearn.ensemble import RandomForestRegressor

        m = RandomForestRegressor(300, min_samples_leaf=5, max_features=0.33, random_state=SEED,
                                  n_jobs=1).fit(Ztr, y)
    else:
        m = _fm(learner, D.get("num_gpus", 0)).fit(Ztr, y)
    pred = np.asarray(m.predict(Zte), dtype=float)
    return pred.reshape(len(te), 3, R).transpose(0, 2, 1)


def predict(variant: tuple, D: dict, X: dict, tr: np.ndarray, te: np.ndarray) -> np.ndarray:
    """(n_te, R, 3) predicted scores for a variant (method, feature set or None)."""
    method, fs = variant
    R = D["P"].shape[1]
    if method == "fixed_best":
        # one recipe for all pool models by the median rule on the training targets' (target,
        # pool model) pairs
        task = "regression" if D["task_type"][tr[0]] == "regression" else "classification"
        rows = D["Eff"][tr].reshape(-1, R)
        rows = rows[~np.isnan(rows).all(axis=1)]
        r = median_rule(pd.DataFrame(rows, columns=D["recipes"]).drop(columns="none"), task)
        out = np.zeros((len(te), R, 3)); out[:, D["recipes"].index(r)] = 1; return out
    if method == "none":
        out = np.zeros((len(te), R, 3)); out[:, D["recipes"].index("none")] = 1; return out
    if method == "oracle":
        return D["P"][te]
    if method == "self_select":
        return D["Pinfo"][te]
    if fs and isinstance(X[fs], list):
        # Fold mode (--fold-descriptors): per outer fold, train on that fold's descriptors and
        # pool scores of the training targets and predict the held-out target's pick for it.
        assert method in APRIORI or method.startswith("fm_"), f"{method} has no fold mode"
        S = np.empty((len(te), R, 3))
        for f, Xf in enumerate(X[fs]):
            Xa = Xf.to_numpy(dtype=float)
            if not np.isfinite(Xa[tr]).any(axis=0).any():
                S[:, :, f] = predict(("fixed_best", None), D, X, tr, te)[:, :, f]
            else:
                S[:, :, f] = apriori_scores(method, Xa[tr], D["Ptrain"][tr, :, f], Xa[te], D.get("num_gpus", 0))
        return S
    Xa = X[fs].to_numpy(dtype=float) if fs else None
    if Xa is not None and not np.isfinite(Xa[tr]).any(axis=0).any():
        return predict(("fixed_best", None), D, X, tr, te)  # no usable feature: the prior
    if method in APRIORI or method.startswith("fm_"):
        s = apriori_scores(method, Xa[tr], D["Y"][tr], Xa[te], D.get("num_gpus", 0))
        return np.repeat(s[:, :, None], 3, axis=2)
    return landmark_scores(method, D, tr, te, Xa[tr] if fs else None, Xa[te] if fs else None)


def picks_score(D, te, S) -> np.ndarray:
    """Per held-out target: mean over folds of the pool score of the argmax recipe."""
    pick = S.argmax(axis=1)                                # (n_te, 3)
    P = D["P"][te]
    return np.array([[P[i, pick[i, f], f] for f in range(3)] for i in range(len(te))]).mean(axis=1), pick


def inner_choice(cands, D, pred, units, tr):
    """The candidate with the best inner leave-one-family-out score on the training rows;
    ``pred(variant, tr, te)`` is a ``leave_one_family_out.LofoCache``."""
    best, best_s = None, -np.inf
    Dtrain = dict(D, P=D["Ptrain"])  # the choice is learned from training targets: capped gains
    for v in cands:
        tot = []
        for u in np.unique(units[tr]):
            ite, itr = tr[units[tr] == u], tr[units[tr] != u]
            tot.append(picks_score(Dtrain, ite, pred(v, itr, ite))[0])
        s = np.concatenate(tot).mean()
        if s > best_s:
            best, best_s = v, s
    return best


def outer_fold(u, idx, units, variants, autos, D, pred, budget_methods):
    """``units`` is indexed by global target index, like ``idx``, ``te`` and ``tr``; ``pred`` is the
    group's ``leave_one_family_out.LofoCache``."""
    te, tr = idx[units[idx] == u], idx[units[idx] != u]
    out, preds = [], {}
    for v in variants:
        S = pred(v, tr, te)
        sc, pick = picks_score(D, te, S)
        preds[v] = S
        for i, k in enumerate(te):
            out.append(dict(key=D["keys"][k], unit=u, method=v[0], features=v[1] or "-",
                            score=sc[i], recipe_fold0=D["recipes"][pick[i, 0]]))
    for name, cands in autos.items():
        v = inner_choice(cands, D, pred, units, tr)
        S = pred(v, tr, te)
        preds[(name, None)] = S
        sc, pick = picks_score(D, te, S)
        for i, k in enumerate(te):
            out.append(dict(key=D["keys"][k], unit=u, method=name, features="-",
                            chosen=f"{v[0]}|{v[1]}", score=sc[i],
                            recipe_fold0=D["recipes"][pick[i, 0]]))
    # Budget curve: evaluate the top-k predicted recipes with the pool on the other two folds.
    rng = np.random.default_rng(SEED)
    curve = []
    R = D["P"].shape[1]
    for bm in budget_methods:
        S = preds[bm] if bm != ("random", None) else rng.random((len(te), R, 3))
        order = np.argsort(-S, axis=1)
        for k in range(1, R + 1):
            sc = np.zeros(len(te))
            for i, t in enumerate(te):
                for f in range(3):
                    cand = order[i, :k, f]
                    r = cand[np.argmax(D["Pinfo"][t, cand, f])]
                    sc[i] += D["P"][t, r, f] / 3
            curve += [dict(key=D["keys"][t], unit=u, method=bm[0], features=bm[1] or "-", k=k,
                           score=sc[i]) for i, t in enumerate(te)]
    return out, curve


def boot_ci(v: pd.Series, units: pd.Series, n=2000) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    groups = [v[units == u].to_numpy() for u in units.unique()]
    bs = [np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))]).mean()
          for _ in range(n)]
    return tuple(np.percentile(bs, [2.5, 97.5]))


def median_boot_ci(v, units, n=2000, ref=None) -> tuple[float, float, float]:
    """Median of the per-pair gains ``v`` against ``none`` -- or, with ``ref`` (the reference rule's
    gains on the same pairs), the difference of the two medians -- and its 95% interval from a
    bootstrap that resamples the ``units`` (dataset families) of the pairs. The paper's summary since
    (medians), in place of the mean over targets of ``boot_ci``; the
    difference of medians, as in Table S5, not the median of paired differences, which is zero
    wherever two rules pick the same recipe for most pairs."""
    from sweep_best_median import weighted_median
    v = np.asarray(v, dtype=float)
    idx, uniq = pd.factorize(pd.Series(units).to_numpy())
    rng = np.random.default_rng(SEED)
    counts = np.stack([np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq)) for _ in range(n)])
    w = counts[:, idx]
    point, draws = float(np.median(v)), weighted_median(v, w)
    if ref is not None:
        r = np.asarray(ref, dtype=float)
        point, draws = point - float(np.median(r)), draws - weighted_median(r, w)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return point, float(lo), float(hi)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell-scores", default=str(REPO_ROOT / "results/main_grid/fold_scores.csv.gz"))
    ap.add_argument("--degenerate-pools", default=str(REPO_ROOT / "results/main_grid/analysis/degenerate_pools.csv"),
                    help="All-tied (model, target) pools, left out as in the main analyses")
    ap.add_argument("--meta-v3", default=str(REPO_ROOT / "results/descriptor_selector/meta_features_v3_benchmark.csv"))
    ap.add_argument("--meta-v4", default=str(REPO_ROOT / "results/descriptor_selector/meta_features_v4_benchmark.csv"))
    ap.add_argument("--landmarks", nargs="+", default=["RIDGE", "PLS", "KNN"])
    ap.add_argument("--groups", nargs="+", default=["regression", "classification"])
    ap.add_argument("--feature-sets", nargs="+", default=["v3", "unsup", "spectro", "sup", "mfe", "all"])
    ap.add_argument("--preset", default="full", choices=["full", "fm"],
                    help="full: every sklearn/LightGBM variant (local); fm: the foundation models "
                         "against the strongest sklearn variants (needs a GPU)")
    ap.add_argument("--fm-models", nargs="+", default=FMS, choices=FMS)
    ap.add_argument("--num-gpus", type=int, default=0)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "results/descriptor_selector/v4_bacc"))
    ap.add_argument("--raw-only", action="store_true",
                    help="Drop the targets whose provider had already preprocessed the spectra "
                         "(source_processed in --sample-series) from training and evaluation")
    ap.add_argument("--sample-series", default=str(REPO_ROOT / "configs/datasets/sample_series.json"))
    ap.add_argument("--fold-descriptors", default=str(REPO_ROOT / "results/descriptor_selector/fold_descriptors.csv"),
                    help="compute_fold_descriptors.py output: the label-using descriptors per outer "
                         "fold from its training rows; each fold's pick then uses that fold's "
                         "descriptors. The landmark variants with "
                         "descriptors have no fold mode and are left out.")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    D = load_scores(Path(args.cell_scores), args.landmarks, Path(args.degenerate_pools))
    D["num_gpus"] = args.num_gpus
    if args.fold_descriptors:
        XF = fold_features(D["keys"], Path(args.meta_v3), Path(args.meta_v4), Path(args.fold_descriptors))
        X = {k: [x[k] for x in XF] for k in XF[0] if k in args.feature_sets}
        print("fold mode; feature sets:", {k: v[0].shape[1] for k, v in X.items()}, flush=True)
    else:
        X = load_features(D["keys"], Path(args.meta_v3), Path(args.meta_v4))
        X = {k: v for k, v in X.items() if k in args.feature_sets}
        print("feature sets:", {k: v.shape[1] for k, v in X.items()}, flush=True)
    group = np.where(D["task_type"] == "regression", "regression", "classification")
    units_all = np.array([_family(d) for d in D["dataset"]])
    keep = np.ones(len(D["keys"]), dtype=bool)
    if args.raw_only:
        processed = set(json.loads(Path(args.sample_series).read_text())["source_processed"])
        keep = ~np.isin(D["dataset"], list(processed))
        print(f"raw-only: dropping {int((~keep).sum())} provider-processed targets", flush=True)

    refs = [(m, None) for m in ["oracle", "self_select", "fixed_best", "none", "lm_argmax"]
            + [f"lm_{m}" for m in args.landmarks]]
    apri = [(m, fs) for m in APRIORI for fs in X]
    meta_fs = [] if args.fold_descriptors else list(X)
    lmv = [("lm_long_ridge", None), ("lm_long_rf", None)] + [("lm_long_rf_meta", fs) for fs in meta_fs]
    variants = refs + apri + lmv
    autos = {"auto_apriori": apri,
             "auto_landmark": [("lm_argmax", None), ("lm_long_ridge", None), ("lm_long_rf", None)]
                              + [("lm_long_rf_meta", fs) for fs in ("spectro", "sup") if fs in meta_fs]}
    budget = [("random", None), ("fixed_best", None), ("ridge_multi", "all" if "all" in X else next(iter(X))),
              ("auto_apriori", None), ("lm_long_rf", None), ("auto_landmark", None)]
    if args.preset == "fm":
        # The foundation models against the variants the full run chose most often.
        fs = [f for f in ("spectro", "sup") if f in X]
        base_lm = ([("lm_argmax", None), ("lm_long_ridge", None), ("lm_long_rf", None)]
                   + [("lm_long_rf_meta", f) for f in fs])
        base_ap = [(m, f) for m in ("ridge_multi", "fs_ridge", "portfolio", "lgbm_rank") for f in fs]
        fm_lm = ([(f"lm_long_{m}", None) for m in args.fm_models]
                 + [(f"lm_long_{m}_meta", "spectro") for m in args.fm_models if "spectro" in X])
        fm_ap = [(f"fm_{m}", f) for m in args.fm_models for f in fs]
        variants = refs + base_lm[1:] + base_ap + fm_lm + fm_ap
        variants = list(dict.fromkeys(variants))
        autos = {"auto_landmark": base_lm, "auto_landmark_fm": base_lm + fm_lm,
                 "auto_apriori": base_ap, "auto_apriori_fm": base_ap + fm_ap}
        budget = [("random", None), ("fixed_best", None), ("auto_landmark", None),
                  ("auto_landmark_fm", None)] + [v for v in fm_lm if v[1]]

    units = units_all  # indexed by global key index
    specs, nested = {}, list(dict.fromkeys(v for c in autos.values() for v in c))
    for g in args.groups:
        idx = np.flatnonzero((group == g) & keep)
        print(f"[{g}] {len(idx)} targets, {len(set(D['dataset'][idx]))} datasets, "
              f"{len(np.unique(units[idx]))} families, {len(variants)} variants + {len(autos)} nested",
              flush=True)
        specs[g] = dict(D=D, X=X, idx=idx, units=units, single=variants, pair=nested)
    caches = build_caches(predict, specs, args.workers)
    rows, curve = [], []
    for g in args.groups:
        idx = specs[g]["idx"]
        res = [outer_fold(u, idx, units, variants, autos, D, caches[g], budget) for u in np.unique(units[idx])]
        for o, c in res:
            for r in o:
                r["group"] = g
            for r in c:
                r["group"] = g
            rows += o
            curve += c
        # chance per target
        for k in idx:
            rows.append(dict(key=D["keys"][k], unit=units[k], method="chance", features="-",
                             score=D["P"][k].mean(axis=0).mean(), recipe_fold0="-", group=g))

    per = pd.DataFrame(rows)
    per.to_csv(out_dir / "per_target.csv", index=False)
    pd.DataFrame(curve).to_csv(out_dir / "budget_curve.csv", index=False)

    summ = []
    for g, pg in per.groupby("group"):
        base = {m: pg[pg["method"] == m].set_index("key")["score"] for m in ["chance", "fixed_best", "lm_argmax", "oracle"]}
        for (m, fs), sub in pg.groupby(["method", "features"], sort=False):
            s = sub.set_index("key")["score"]
            un = sub.set_index("key")["unit"]
            r = dict(group=g, method=m, features=fs, n=len(s), mean=s.mean())
            for b, bs in base.items():
                if b == "oracle":
                    continue
                d = s - bs.loc[s.index]
                lo, hi = boot_ci(d, un, args.bootstrap)
                r.update({f"vs_{b}": d.mean(), f"vs_{b}_lo": lo, f"vs_{b}_hi": hi})
            gap = (base["oracle"] - base["chance"]).loc[s.index].mean()
            r["gap_closed"] = (s.mean() - base["chance"].loc[s.index].mean()) / gap
            summ.append(with_points(r, g))
    summ = pd.DataFrame(summ).sort_values(["group", "mean"], ascending=[True, False])
    summ.to_csv(out_dir / "summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 400):
        print(summ.round(3).to_string(index=False))
    cv = pd.DataFrame(curve).groupby(["group", "method", "features", "k"])["score"].mean().unstack("k")
    ks = [1, 2, 3, 5, 8, 12, int(cv.columns.max())]   # the last column: all recipes
    cv[ks].round(3).to_csv(out_dir / "budget_curve_summary.csv")
    print(cv[ks].round(3).to_string())


if __name__ == "__main__":
    main()
