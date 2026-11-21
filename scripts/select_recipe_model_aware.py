#!/usr/bin/env python
r"""Model-aware recipe router: does knowing the model help choose a recipe a priori?

Exploratory; reported in the ESI section on choosing a recipe from dataset descriptors.
``select_recipe_from_descriptors.py`` predicts one recipe per target for the mean of a pool of
models. The main grid shows that the best recipe depends on the model (model x recipe interaction
19--30% of the variance), so here the unit is a (target, model) pair and every method is scored
by that model's own change against ``none`` under the recipe it picks
(``select_recipe_from_descriptors.fold_gain``: minus the log RMSE ratio, the balanced-accuracy difference,
per fold, averaged over the three folds). Every fit is trained on the gains capped at +-``CAP`` (``Ytrain``); scores,
references and ``none`` use the uncapped gains. Summaries are per task type, with ``*_pts``
columns in % RMSE and pp.

Methods, all fitted leave-one-family-out within a task group (the held-out family's targets are
never seen):

- references: ``oracle`` (the model's best recipe per fold), ``self_select`` (the model's best
  recipe on the other two folds: per-target cross-validation), ``none``;
- model-blind baselines: ``pooled_fixed_best`` (best mean recipe over all models and training
  targets, the v4 baseline), ``blind_ridge`` (v4's ``ridge_multi`` on the all-model mean score:
  one recipe per target, the same for every model);
- model-aware without dataset features: ``transferred`` (the model's best mean recipe on the
  training families, the paper's transferred rule at family level) and ``family_fixed_best``
  (the best mean recipe of the model's family);
- model-aware routers from dataset descriptors:
  ``per_model_ridge`` -- one multi-output ridge per model, features -> the model's 23 scores
  minus its prior (so it shrinks to ``transferred``);
  ``per_family_ridge`` -- one ridge per model family, features -> the residual from each model's
  prior averaged over the family's models, so the models of a family share the dataset effects;
  ``per_model_sparse_b<k>`` (``--sparse``) -- as ``per_model_ridge`` but on at most k
  descriptors per model: the support of a multi-task elastic net path (L2,1 row sparsity, so
  one support for all 23 recipe scores, l1_ratio 0.9) at the largest size <= k, then a ridge
  refit on that support (relaxed elastic net); the supports go to ``sparse_supports.csv``;
  ``global_lgbm`` -- one LightGBM regressor on (target, model, recipe) rows with the
  descriptors, model, family and recipe one-hots and the model, family and pool priors of the
  recipe, fitted to the residual from the model's prior;
- ``auto_model_aware`` / ``auto_blind`` / ``auto_sparse``: the variant with the best inner leave-one-family-out
  score among the model-aware routers / model-blind ridges, applied to the held-out family.

Summaries weight targets equally (mean over the target's models first); intervals are
family-clustered bootstrap intervals of the paired difference.

    python scripts/select_recipe_model_aware.py \
        --cell-scores results/main_grid/fold_scores.csv.gz
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from analyze_prep_effects_kfold import _model_families, drop_degenerate  # noqa: E402
from recipe_rule import median_rule  # noqa: E402
from leave_one_family_out import build_caches  # noqa: E402
from select_recipe_from_descriptors import CAP, SEED, fold_gain, native_effect_tensor, with_points, _family, _prep, _ridge, boot_ci, fold_features, load_features  # noqa: E402

ROUTERS = ["per_model_ridge", "per_family_ridge", "global_lgbm"]
SPARSE_BUDGETS = (3, 5, 10)
SPARSE_L1_RATIO = 0.9
SPARSE_STOP = 3 * max(SPARSE_BUDGETS)   # the path stops once the support exceeds this size
SPARSE_CHUNK = 5                        # alphas per warm-started enet_path call
_SUPPORT_CACHE: dict[bytes, dict[int, np.ndarray]] = {}


def _kept_columns(Xa_tr: np.ndarray) -> np.ndarray:
    """Indices of the columns ``_prep`` keeps (not all-missing, non-constant after imputation)."""
    X = np.where(np.isfinite(Xa_tr), Xa_tr, np.nan)
    keep = np.flatnonzero(~np.isnan(X).all(axis=0))
    X = X[:, keep]
    X = np.where(np.isnan(X), np.nanmedian(X, axis=0), X)
    return keep[X.std(axis=0) > 1e-12]


def _sparse_supports(Xtr, Ytr) -> dict[int, np.ndarray]:
    """Support of size <= b for every budget b in ``SPARSE_BUDGETS``: the multi-task elastic-net
    path (l1_ratio ``SPARSE_L1_RATIO``, scikit-learn's grid of 100 alphas from alpha_max down to
    1e-3 * alpha_max), and per budget the support at the first alpha reaching the largest size
    <= b. The path is solved in chunks, each warm-started from the previous solution (the same
    sequence of solves as one ``enet_path`` call), and stops once the support exceeds
    ``SPARSE_STOP`` descriptors: the near-unpenalised tail, where p >> n makes coordinate descent
    slow, is never needed. Results are cached by content, so the three budgets and repeated
    (training rows, model) pairs share one path."""
    from sklearn.linear_model import enet_path

    key = hashlib.blake2b(repr((Xtr.shape, Ytr.shape)).encode() + Xtr.tobytes() + Ytr.tobytes(),
                          digest_size=16).digest()
    if key in _SUPPORT_CACHE:
        return _SUPPORT_CACHE[key]
    Xc, Yc = Xtr - Xtr.mean(axis=0), Ytr - Ytr.mean(axis=0)
    alpha_max = np.sqrt(((Xc.T @ Yc) ** 2).sum(axis=1)).max() / (len(Xc) * SPARSE_L1_RATIO)
    alphas = np.geomspace(alpha_max, alpha_max * 1e-3, num=100)   # sklearn's _alpha_grid
    nz, coef = [], None
    for i in range(0, len(alphas), SPARSE_CHUNK):
        _, c, _ = enet_path(Xc, Yc, l1_ratio=SPARSE_L1_RATIO, alphas=alphas[i:i + SPARSE_CHUNK],
                            coef_init=coef)
        coef = c[..., -1]
        nz.append(np.abs(c).sum(axis=0) > 0)                 # (features, alphas of the chunk)
        if nz[-1][:, -1].sum() > SPARSE_STOP:
            break
    nz = np.concatenate(nz, axis=1)
    size = nz.sum(axis=0)
    out = {}
    for b in SPARSE_BUDGETS:
        ok = np.flatnonzero(size <= b)
        out[b] = np.flatnonzero(nz[:, ok[np.argmax(size[ok])]])  # first alpha reaching the max size
    _SUPPORT_CACHE[key] = out
    return out


def _sparse_ridge(Xtr, Ytr, Xte, budget: int):
    """Relaxed multi-task elastic net: support of size <= budget, then a ridge refit on it."""
    S = _sparse_supports(Xtr, Ytr)[budget]
    if len(S) == 0:
        return np.broadcast_to(Ytr.mean(axis=0), (len(Xte), Ytr.shape[1])).copy(), S
    return _ridge(Xtr[:, S], Ytr, Xte[:, S]), S


def load_tensor(path: Path, model_metadata: Path, pools: Path | None = None) -> dict:
    """Per-fold gains against ``none`` T (K, M, R, 3) for scoring and their capped copy Tc for
    training; Y / Ytrain are the fold means."""
    c = pd.read_csv(path, usecols=["model", "recipe", "key", "dataset", "fold", "metric", "score",
                                   "task_type", "repeat", "time_train_s"], low_memory=False)
    c = c[c["repeat"] == 0]
    if pools is not None:  # the all-tied (model, target) pools, left out as in the main analyses
        c = drop_degenerate(c, pools)
    c["gain"] = fold_gain(c)
    keys, models, recipes = (sorted(c[x].unique()) for x in ("key", "model", "recipe"))
    T = np.full((len(keys), len(models), len(recipes), 3), np.nan)
    idx = {x: {v: i for i, v in enumerate(vals)} for x, vals in
           (("key", keys), ("model", models), ("recipe", recipes))}
    T[c["key"].map(idx["key"]), c["model"].map(idx["model"]), c["recipe"].map(idx["recipe"]),
      c["fold"].astype(int)] = c["gain"]
    Tc = np.clip(T, -CAP, CAP)
    keymeta = c.drop_duplicates("key").set_index("key").loc[keys, ["dataset", "task_type"]]
    Eff = native_effect_tensor(c, keys, models, recipes)
    fam = _model_families(model_metadata, models)
    families = sorted(set(fam.values()))
    Y = T.mean(axis=3)                                       # (K, M, R), scoring
    return dict(keys=keys, models=models, recipes=recipes, T=T, Tc=Tc, Y=Y, Ytrain=Tc.mean(axis=3), Eff=Eff,
                Tinfo=(T.sum(axis=3, keepdims=True) - T) / 2,
                valid=~np.isnan(Y).any(axis=2),              # (K, M): model fitted on target
                model_family=np.array([families.index(fam[m]) for m in models]), families=families,
                task_type=keymeta["task_type"].to_numpy(), dataset=keymeta["dataset"].to_numpy())


def _priors(D, tr):
    """Mean training gain per (model, recipe), per (family, recipe) and over all models."""
    Y, valid = D["Ytrain"][tr], D["valid"][tr]
    Ym = np.where(valid[:, :, None], Y, np.nan)
    pm = np.nanmean(Ym, axis=0)                              # (M, R); NaN for unfitted models
    pool = np.nanmean(Ym.reshape(-1, Y.shape[2]), axis=0)    # (R,)
    pf = np.stack([np.nanmean(Ym[:, D["model_family"] == f].reshape(-1, Y.shape[2]), axis=0)
                   for f in range(len(D["families"]))])      # (F, R)
    pm = np.where(np.isnan(pm), pool, pm)
    return pm, pf, pool


def _median_picks(D, tr):
    """Fixed recipes chosen by the median rule (``recipe_rule.median_rule``) on
    the training targets: per model (M,), per model family (F,) and over all models (scalar)."""
    task = "regression" if D["task_type"][tr[0]] == "regression" else "classification"
    assert (D["task_type"][tr] == "regression").all() == (task == "regression")
    recipes = D["recipes"]
    Eff, valid = D["Eff"][tr], D["valid"][tr]

    def pick(model_mask):
        rows = Eff[:, model_mask][valid[:, model_mask]]            # (pairs, R)
        return recipes.index(median_rule(pd.DataFrame(rows, columns=recipes).drop(columns="none"), task))

    M = len(D["models"])
    pool = pick(np.ones(M, dtype=bool))
    pm = np.array([pick(np.arange(M) == m) if valid[:, m].any() else pool for m in range(M)])
    pf = np.array([pick(D["model_family"] == f) for f in range(len(D["families"]))])
    return pm, pf, pool


def _one_hot(picks, n_te, R):
    out = np.zeros((n_te, len(picks), R))
    out[:, np.arange(len(picks)), picks] = 1.0
    return out


def predict(variant, D, X, tr, te, record: list | None = None) -> np.ndarray:
    """Predicted scores (n_te, M, R) of a variant (method, feature set or None).

    ``record``, if given, collects the selected descriptors of the sparse routers."""
    method, fs = variant
    M, R = D["Y"].shape[1:]
    pm, pf, pool = _priors(D, tr)
    if method in ("pooled_fixed_best", "transferred", "family_fixed_best"):
        mp, fp, gp = _median_picks(D, tr)
        picks = {"pooled_fixed_best": np.full(M, gp), "transferred": mp,
                 "family_fixed_best": fp[D["model_family"]]}[method]
        return _one_hot(picks, len(te), R)
    if method == "none":
        out = np.zeros((len(te), M, R)); out[:, :, D["recipes"].index("none")] = 1; return out
    Xa = X[fs].to_numpy(dtype=float)
    if method == "blind_ridge":
        Xtr, Xte = _prep(Xa[tr], Xa[te], quantile=True)
        P = np.nanmean(np.where(D["valid"][:, :, None], D["Ytrain"], np.nan), axis=1)  # (K, R)
        s = _ridge(Xtr, P[tr] - pool, Xte) + pool
        return np.repeat(s[:, None], M, axis=1)
    if method == "per_model_ridge":
        Xtr, Xte = _prep(Xa[tr], Xa[te], quantile=True)
        out = np.broadcast_to(pm, (len(te), M, R)).copy()
        for m in range(M):
            v = D["valid"][tr, m]
            if v.sum() >= 5:
                out[:, m] = _ridge(Xtr[v], D["Ytrain"][tr[v], m] - pm[m], Xte) + pm[m]
        return out
    if method.startswith("per_model_sparse_b"):
        budget = int(method.removeprefix("per_model_sparse_b"))
        names = X[fs].columns[_kept_columns(Xa[tr])]
        Xtr, Xte = _prep(Xa[tr], Xa[te], quantile=True)
        assert Xtr.shape[1] == len(names)
        out = np.broadcast_to(pm, (len(te), M, R)).copy()
        for m in range(M):
            v = D["valid"][tr, m]
            if v.sum() >= 5:
                fit, S = _sparse_ridge(Xtr[v], D["Ytrain"][tr[v], m] - pm[m], Xte, budget)
                out[:, m] = fit + pm[m]
                if record is not None:
                    record += [dict(model=D["models"][m], method=method, features=fs,
                                    descriptor=names[j], rank=i) for i, j in enumerate(S)]
        return out
    if method == "per_family_ridge":
        Xtr, Xte = _prep(Xa[tr], Xa[te], quantile=True)
        out = np.broadcast_to(pm, (len(te), M, R)).copy()
        for f in range(len(D["families"])):
            ms = np.flatnonzero(D["model_family"] == f)
            # One row per target: the residual averaged over the family's fitted models (a ridge
            # on the stacked (target, model) rows would repeat each X row, and its SVD can fail).
            v = D["valid"][tr][:, ms]
            res = np.where(v[:, :, None], D["Ytrain"][tr][:, ms] - pm[ms][None], np.nan)
            ok = v.any(axis=1)
            if ok.sum() < 5:
                continue
            fit = _ridge(Xtr[ok], np.nanmean(res[ok], axis=1), Xte)    # (n_te, R) shared residual
            out[:, ms] = fit[:, None] + pm[ms][None]
        return out
    if method == "global_lgbm":
        import lightgbm as lgb

        Xtr, Xte = _prep(Xa[tr], Xa[te])
        eM, eF, eR = np.eye(M), np.eye(len(D["families"])), np.eye(R)
        mf = D["model_family"]

        def rows(Xs, n):
            # (target, model, recipe) in C order
            return np.hstack([np.repeat(Xs, M * R, axis=0),
                              np.tile(np.repeat(eM, R, axis=0), (n, 1)),
                              np.tile(np.repeat(eF[mf], R, axis=0), (n, 1)),
                              np.tile(eR, (n * M, 1)),
                              np.tile(pm.reshape(-1), n)[:, None],
                              np.tile(pf[mf].reshape(-1), n)[:, None],
                              np.tile(pool, n * M)[:, None]])

        Ztr = rows(Xtr, len(tr))
        y = (D["Ytrain"][tr] - pm[None]).reshape(-1)
        ok = np.repeat(D["valid"][tr].reshape(-1), R) & np.isfinite(y)
        m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=15,
                              min_child_samples=20, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.5, random_state=SEED, verbose=-1, n_jobs=1)
        m.fit(Ztr[ok], y[ok])
        return m.predict(rows(Xte, len(te))).reshape(len(te), M, R) + pm[None]
    raise ValueError(method)


def score_picks(D, te, S):
    """Gain (n_te, M) of the argmax recipe; NaN where the model was not fitted."""
    S = np.where(np.isfinite(S), S, -np.inf)
    pick = S.argmax(axis=2)
    sc = np.take_along_axis(D["Y"][te], pick[:, :, None], axis=2)[:, :, 0]
    return np.where(D["valid"][te], sc, np.nan), pick


def reference_scores(method, D, te):
    T, Tinfo = D["T"][te], D["Tinfo"][te]
    src = T if method == "oracle" else Tinfo
    pick = np.where(np.isfinite(src), src, -np.inf).argmax(axis=2)   # (n_te, M, 3)
    sc = np.take_along_axis(T, pick[:, :, None, :], axis=2)[:, :, 0].mean(axis=2)
    return np.where(D["valid"][te], sc, np.nan), pick[:, :, 0]


def inner_choice(cands, D, pred, units, tr):
    """The candidate with the best inner leave-one-family-out score on the training rows;
    ``pred(variant, tr, te)`` is a ``leave_one_family_out.LofoCache``."""
    best, best_s = None, -np.inf
    Dtrain = dict(D, Y=D["Ytrain"])  # the choice is learned from training targets: capped gains
    for v in cands:
        tot = []
        for u in np.unique(units[tr]):
            ite, itr = tr[units[tr] == u], tr[units[tr] != u]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sc, _ = score_picks(Dtrain, ite, pred(v, itr, ite))
            tot.append(np.nanmean(sc, axis=1))
        s = np.concatenate(tot).mean()
        if s > best_s:
            best, best_s = v, s
    return best


def outer_fold(u, idx, units, variants, autos, D, pred):
    te, tr = idx[units[idx] == u], idx[units[idx] != u]
    out = []

    def emit(name, fs, sc, pick, chosen="-"):
        for i, k in enumerate(te):
            for m in np.flatnonzero(D["valid"][k]):
                out.append(dict(key=D["keys"][k], unit=u, model=D["models"][m],
                                model_family=D["families"][D["model_family"][m]], method=name,
                                features=fs or "-", chosen=chosen, score=sc[i, m],
                                none_score=D["Y"][k, m, D["recipes"].index("none")],
                                recipe=D["recipes"][pick[i, m]]))

    for ref in ("oracle", "self_select"):
        emit(ref, None, *reference_scores(ref, D, te))
    for v in variants:
        emit(v[0], v[1], *score_picks(D, te, pred(v, tr, te)))
    for name, cands in autos.items():
        v = inner_choice(cands, D, pred, units, tr)
        emit(name, None, *score_picks(D, te, pred(v, tr, te)), chosen=f"{v[0]}|{v[1]}")
    return out, [dict(r, unit=u) for r in pred.records[u]]


def summarise(per: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    """Targets weighted equally: mean over a target's models, then over targets."""
    rows = []
    for g, pg in per.groupby("group"):
        tgt = pg.groupby(["method", "features", "key", "unit"])["score"].mean().reset_index()
        base = {b: tgt[tgt.method == b].set_index("key")["score"]
                for b in ("transferred", "pooled_fixed_best", "none", "oracle", "self_select")}
        for (m, fs), sub in tgt.groupby(["method", "features"], sort=False):
            s, un = sub.set_index("key")["score"], sub.set_index("key")["unit"]
            pairs = pg[(pg.method == m) & (pg.features == fs)]
            r = dict(group=g, method=m, features=fs, n_targets=len(s), mean=s.mean(),
                     worse_than_none=(pairs.score < pairs.none_score - 1e-12).mean())
            for b in ("transferred", "pooled_fixed_best"):
                d = s - base[b].loc[s.index]
                lo, hi = boot_ci(d, un, n_boot)
                r.update({f"vs_{b}": d.mean(), f"vs_{b}_lo": lo, f"vs_{b}_hi": hi})
            gap = (base["oracle"] - base["transferred"]).loc[s.index].mean()
            r["gap_closed_vs_transferred"] = (s.mean() - base["transferred"].loc[s.index].mean()) / gap
            rows.append(with_points(r, g))
    return pd.DataFrame(rows).sort_values(["group", "mean"], ascending=[True, False])


def by_family(per: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    """Mean gain over ``transferred`` per model family (targets weighted equally within family)."""
    tr = per[per.method == "transferred"].set_index(["key", "model"])["score"]
    out = []
    for (g, m, fs), sub in per[per.method.isin(methods)].groupby(["group", "method", "features"]):
        sub = sub.assign(d=sub.score.to_numpy() - tr.loc[list(zip(sub.key, sub.model))].to_numpy())
        f = sub.groupby(["model_family", "key"])["d"].mean().groupby("model_family").mean()
        out.append(pd.DataFrame({"group": g, "method": m, "features": fs, "model_family": f.index,
                                 "vs_transferred": f.values}))
    return pd.concat(out).pivot_table(index=["group", "method", "features"], columns="model_family",
                                      values="vs_transferred")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell-scores", default=str(REPO_ROOT / "results/main_grid/fold_scores.csv.gz"))
    ap.add_argument("--degenerate-pools", default=str(REPO_ROOT / "results/main_grid/analysis/degenerate_pools.csv"),
                    help="All-tied (model, target) pools, left out as in the main analyses")
    ap.add_argument("--meta-v3", default=str(REPO_ROOT / "results/descriptor_selector/meta_features_v3_benchmark.csv"))
    ap.add_argument("--meta-v4", default=str(REPO_ROOT / "results/descriptor_selector/meta_features_v4_benchmark.csv"))
    ap.add_argument("--model-metadata", default=str(REPO_ROOT / "configs/models/model_metadata.json"))
    ap.add_argument("--groups", nargs="+", default=["regression", "classification"])
    ap.add_argument("--feature-sets", nargs="+", default=["v3", "unsup", "spectro", "sup", "all"])
    ap.add_argument("--lgbm-feature-sets", nargs="+", default=["sup", "all"])
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "results/descriptor_selector/model_aware_bacc"))
    ap.add_argument("--sparse", action="store_true",
                    help="Add the sparse per-model routers (budgets %s) and auto_sparse" % (SPARSE_BUDGETS,))
    ap.add_argument("--sparse-feature-sets", nargs="+", default=["unsup", "sup", "all"])
    ap.add_argument("--raw-only", action="store_true",
                    help="Drop the targets whose provider had already preprocessed the spectra")
    ap.add_argument("--sample-series", default=str(REPO_ROOT / "configs/datasets/sample_series.json"))
    ap.add_argument("--fold-descriptors", default=str(REPO_ROOT / "results/descriptor_selector/fold_descriptors.csv"),
                    help="compute_fold_descriptors.py output: the label-using descriptors per outer "
                         "fold from its training rows. The whole evaluation then runs once per outer "
                         "fold f, on fold f's descriptors and fold f's gains, and every "
                         "(target, model, method) is averaged over the three folds.")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    D = load_tensor(Path(args.cell_scores), Path(args.model_metadata), Path(args.degenerate_pools))
    if args.fold_descriptors:
        XF = [{k: v for k, v in x.items() if k in args.feature_sets}
              for x in fold_features(D["keys"], Path(args.meta_v3), Path(args.meta_v4), Path(args.fold_descriptors))]
        runs = [(f, dict(D, Y=D["T"][..., f], Ytrain=D["Tc"][..., f]), XF[f]) for f in range(3)]
        X = XF[0]
    else:
        X = load_features(D["keys"], Path(args.meta_v3), Path(args.meta_v4))
        X = {k: v for k, v in X.items() if k in args.feature_sets}
        runs = [(None, D, X)]
    print("feature sets:", {k: v.shape[1] for k, v in X.items()}, "| families:", D["families"], flush=True)
    group = np.where(D["task_type"] == "regression", "regression", "classification")
    units = np.array([_family(d) for d in D["dataset"]])
    keep = np.ones(len(D["keys"]), dtype=bool)
    if args.raw_only:
        processed = set(json.loads(Path(args.sample_series).read_text())["source_processed"])
        keep = ~np.isin(D["dataset"], list(processed))
        print(f"raw-only: dropping {int((~keep).sum())} provider-processed targets", flush=True)

    refs = [(m, None) for m in ("none", "pooled_fixed_best", "transferred", "family_fixed_best")]
    blind = [("blind_ridge", fs) for fs in X]
    routers = ([(m, fs) for m in ("per_model_ridge", "per_family_ridge") for fs in X]
               + [("global_lgbm", fs) for fs in args.lgbm_feature_sets if fs in X])
    variants = refs + blind + routers
    autos = {"auto_blind": blind, "auto_model_aware": routers}
    if args.sparse:
        sparse = [(f"per_model_sparse_b{b}", fs) for b in SPARSE_BUDGETS
                  for fs in args.sparse_feature_sets if fs in X]
        variants += sparse
        autos["auto_sparse"] = sparse

    specs, nested = {}, list(dict.fromkeys(v for c in autos.values() for v in c))
    for fold, Dr, Xr in runs:
        for g in args.groups:
            idx = np.flatnonzero((group == g) & keep)
            print(f"[{g}] fold {fold}: {len(idx)} targets, {len(np.unique(units[idx]))} families, "
                  f"{len(variants)} variants + {len(autos)} nested", flush=True)
            specs[(fold, g)] = dict(D=Dr, X=Xr, idx=idx, units=units, single=variants, pair=nested)
    caches = build_caches(predict, specs, args.workers, record=True)
    rows, sup_rows = [], []
    for fold, Dr, _ in runs:
        for g in args.groups:
            idx = specs[(fold, g)]["idx"]
            for u in np.unique(units[idx]):
                o, sp = outer_fold(u, idx, units, variants, autos, Dr, caches[(fold, g)])
                rows += [dict(r, group=g, fold=fold) for r in o]
                sup_rows += [dict(r, group=g, fold=fold) for r in sp]

    per = pd.DataFrame(rows)
    if args.fold_descriptors:
        per.to_csv(out_dir / "per_pair_fold.csv", index=False)
        per = (per.groupby(["group", "key", "unit", "model", "model_family", "method", "features"],
                           sort=False, as_index=False)
               .agg(score=("score", "mean"), none_score=("none_score", "mean"),
                    chosen=("chosen", lambda x: "/".join(x)), recipe=("recipe", lambda x: "/".join(x))))
        assert (per.groupby(["group", "key", "model", "method", "features"]).size() == 1).all()
    per.to_csv(out_dir / "per_pair.csv", index=False)
    if sup_rows:
        sup = pd.DataFrame(sup_rows)
        sup.to_csv(out_dir / "sparse_supports.csv", index=False)
        # Stability: share of outer folds in which a (model, variant) selected a descriptor.
        n_units = sup.groupby(["group", "model", "method", "features"])["unit"].nunique()
        freq = (sup.groupby(["group", "model", "method", "features", "descriptor"])["unit"].nunique()
                .div(n_units).rename("share_of_folds").reset_index()
                .sort_values(["group", "method", "features", "model", "share_of_folds"],
                             ascending=[True, True, True, True, False]))
        freq.to_csv(out_dir / "sparse_support_frequency.csv", index=False)
    summ = summarise(per, args.bootstrap)
    summ.to_csv(out_dir / "summary.csv", index=False)
    fam = by_family(per, ["blind_ridge", "pooled_fixed_best", "auto_blind", "auto_model_aware",
                          "auto_sparse", "self_select", "oracle"] + ROUTERS)
    fam.to_csv(out_dir / "by_model_family.csv")
    chosen = per[per.method.str.startswith("auto_")].drop_duplicates(["group", "unit", "method"])
    chosen.groupby(["group", "method"])["chosen"].value_counts().to_csv(out_dir / "auto_choices.csv")
    with pd.option_context("display.width", 250, "display.max_rows", 400):
        print(summ.round(3).to_string(index=False))
        print(fam.round(3).to_string())


if __name__ == "__main__":
    main()
