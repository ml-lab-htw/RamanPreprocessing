#!/usr/bin/env python
r"""Descriptor selector (v3): predict which preprocessing recipe to use for a new dataset from its meta-features.

Exploratory; superseded by select_recipe_from_descriptors.py, which imports its foundation-model wrapper. Meta-features
come from scripts/compute_meta_features.py; recipe scores from Study 1's Pipeline-B
``within_cell_ranks.csv`` (analyze_prep_effects_kfold.py).

Score of a recipe on a target: its ``within_norm_score`` (best=1, median=0 within each model cell)
averaged over every model, so the selector picks one recipe before the model is known.

Two formulations, both validated leave-one-DATASET-out (targets of one dataset share their
spectra, so leave-one-target-out would leak):

- ``classify``: the label is the target's best recipe; the model predicts it from meta-features.
- ``rank``: one row per (target, recipe) with the recipe one-hot encoded next to the meta-features
  and the recipe's score as the regression target; the held-out target gets the recipe with the
  highest predicted score. 23x more training rows than ``classify``, and it learns from how good
  every recipe was, not only which one won.

``knn`` is the classic meta-learning neighbour rule instead: average the score vectors of the k
training targets nearest in standardised meta-feature space and pick the best recipe of that mean.

Models: ``tree`` (depth-3 decision tree, the interpretable one), ``linear`` (logistic regression /
ridge on standardised features), ``rf`` (random forest), ``knn``, and the tabular foundation models
used in Study 1 (``tabpfn`` = TabPFN-3.5, ``tabicl`` = TabICLv2, ``kumo`` = Kumo-Tabular), called
through TabArena's AutoGluon model classes with their default configuration. The foundation models
need a CUDA GPU (Kumo's Triton kernels in particular), so run them on the cluster.

Baselines, all computed inside each fold from the training datasets only: ``none`` (always no
preprocessing), ``fixed_best`` (the recipe with the best mean score on the training datasets) and
``oracle`` (the held-out target's own best recipe, the upper bound). The headline is the mean score
of the selected recipe and its paired gain over ``fixed_best``, with a 95% CI from resampling whole
datasets. Classification and regression are fitted and reported separately, never pooled; binary
and multiclass targets share the classification selector because the normalised score is
metric-free, and the per-target output keeps the subtype.

Standalone:
    python scripts/analyze_recipe_selector.py --models tree linear rf knn
    python scripts/analyze_recipe_selector.py --models tree linear rf knn tabpfn tabicl kumo --num-gpus 1
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

ID_COLS = ["key", "dataset_id", "target_idx", "task_type", "n_samples_used", "n_channels_used"]
TREE_DEPTH = 3
KNN_K = 5
SEED = 0
TIE_TOL = 1e-9

# TabArena model classes, as RamanBench's wrapped_models.py imports them for Study 1.
FM_CLASSES = {
    "tabpfn": ("tabarena.models.tabpfn_3_5.model", "TabPFN35Model"),
    "tabicl": ("tabarena.models.tabicl.model", "TabICLv2Model"),
    "kumo": ("tabarena.models.kumo_tabular.model", "KumoTabularModel"),
}
SKLEARN_MODELS = ["tree", "linear", "rf", "knn"]

# Datasets that share samples, instruments or a source study. Leave-one-dataset-out keeps a
# held-out dataset's siblings in training (e.g. the seven microgel_size_* variants are the same
# measurements cropped/preprocessed differently; the bioprocess_analytes_* sets are one study on
# seven instruments), so a selector can recognise the sibling instead of generalising.
# Leave-one-family-out (--holdout family) removes the whole family at once.
FAMILY_PREFIXES = ["adenine_", "amino_acids_", "bioprocess_analytes_", "cancer_cell_", "ecoli_", "fuel_",
                   "microgel_size_", "sugar_mixtures_"]


def _family(dataset_id: str) -> str:
    for prefix in FAMILY_PREFIXES:
        if dataset_id.startswith(prefix):
            return prefix.rstrip("_")
    return dataset_id


def _group(task_type: str) -> str:
    return "regression" if task_type == "regression" else "classification"


def _score_table(cells: pd.DataFrame) -> pd.DataFrame:
    """keys x recipes: within_norm_score averaged over models."""
    return cells.pivot_table(index="key", columns="recipe", values="within_norm_score",
                             aggfunc="mean")


class _FoundationModel:
    """A TabArena foundation model fitted directly as an AutoGluon model (no predictor, no
    bagging), default hyperparameters. ``problem`` is "multiclass"/"binary"/"regression"."""

    def __init__(self, name: str, problem: str, num_gpus: int):
        import importlib

        module, cls = FM_CLASSES[name]
        self.cls = getattr(importlib.import_module(module), cls)
        self.problem = problem
        self.num_gpus = num_gpus
        self.tmp = tempfile.mkdtemp(prefix=f"selector_{name}_")

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_FoundationModel":
        metric = {"regression": "root_mean_squared_error", "binary": "log_loss",
                  "multiclass": "log_loss"}[self.problem]
        self.model = self.cls(path=self.tmp + "/", name="m", problem_type=self.problem,
                              eval_metric=metric, hyperparameters={})
        X_df = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
        self.model.fit(X=X_df, y=pd.Series(y), num_gpus=self.num_gpus, num_cpus=8)
        return self

    def _df(self, X: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict(self._df(X)))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        proba = np.asarray(self.model.predict_proba(self._df(X)))
        if proba.ndim == 1:  # binary: probability of class 1
            proba = np.column_stack([1.0 - proba, proba])
        return proba


def _make(name: str, formulation: str, problem: str, num_gpus: int):
    if name in FM_CLASSES:
        return _FoundationModel(name, problem, num_gpus)
    if formulation == "classify":
        return {"tree": lambda: DecisionTreeClassifier(max_depth=TREE_DEPTH, random_state=SEED),
                "linear": lambda: make_pipeline(StandardScaler(),
                                                LogisticRegression(C=1.0, max_iter=5000)),
                "rf": lambda: RandomForestClassifier(n_estimators=500, random_state=SEED,
                                                     n_jobs=-1)}[name]()
    return {"tree": lambda: DecisionTreeRegressor(max_depth=TREE_DEPTH, random_state=SEED),
            "linear": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
            "rf": lambda: RandomForestRegressor(n_estimators=500, random_state=SEED,
                                                n_jobs=-1)}[name]()


def _impute(X_train: np.ndarray, X_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median imputation fitted on the training fold; columns with no training value dropped."""
    X_train = np.where(np.isinf(X_train), np.nan, X_train)
    X_test = np.where(np.isinf(X_test), np.nan, X_test)
    keep = ~np.isnan(X_train).all(axis=0)
    X_train, X_test = X_train[:, keep], X_test[:, keep]
    med = np.nanmedian(X_train, axis=0)
    X_train = np.where(np.isnan(X_train), med, X_train)
    X_test = np.where(np.isnan(X_test), med, X_test)
    # Constant columns carry nothing and break some scalers' assumptions downstream.
    var = X_train.std(axis=0) > 0
    return X_train[:, var], X_test[:, var]


def _select_classify(name, X_tr, S_tr, X_te, recipes, num_gpus) -> np.ndarray:
    """Recipe index per test row, from a classifier of the training targets' best recipe."""
    y = np.nanargmax(S_tr, axis=1)
    labels = np.unique(y)
    if len(labels) == 1:
        return np.full(len(X_te), labels[0])
    y_enc = np.searchsorted(labels, y)  # 0..K-1, as AutoGluon models expect
    problem = "binary" if len(labels) == 2 else "multiclass"
    model = _make(name, "classify", problem, num_gpus).fit(X_tr, y_enc)
    return labels[np.argmax(model.predict_proba(X_te), axis=1)]


def _select_rank(name, X_tr, S_tr, X_te, recipes, num_gpus) -> np.ndarray:
    """Recipe index per test row, from a regressor of (meta-features, recipe) -> score."""
    n_r = len(recipes)
    onehot = np.eye(n_r)

    def _long(X):
        return np.hstack([np.repeat(X, n_r, axis=0), np.tile(onehot, (len(X), 1))])

    X_long, y_long = _long(X_tr), S_tr.reshape(-1)
    ok = ~np.isnan(y_long)
    model = _make(name, "rank", "regression", num_gpus).fit(X_long[ok], y_long[ok])
    pred = np.asarray(model.predict(_long(X_te)), dtype=float).reshape(len(X_te), n_r)
    return np.argmax(pred, axis=1)


def _select_knn(X_tr, S_tr, X_te) -> np.ndarray:
    scaler = StandardScaler().fit(X_tr)
    A, B = scaler.transform(X_tr), scaler.transform(X_te)
    d = ((B[:, None, :] - A[None, :, :]) ** 2).sum(axis=2)
    nn = np.argsort(d, axis=1)[:, :min(KNN_K, len(A))]
    return np.array([np.nanargmax(np.nanmean(S_tr[idx], axis=0)) for idx in nn])


def _lodo(group: str, meta: pd.DataFrame, S: pd.DataFrame, feature_cols: list[str],
          models: list[str], formulations: list[str], num_gpus: int) -> pd.DataFrame:
    recipes = list(S.columns)
    S_all = S.loc[meta["key"]].to_numpy(dtype=float)
    X_all = meta[feature_cols].to_numpy(dtype=float)
    datasets = meta["unit"].to_numpy()  # held-out unit: a dataset or a dataset family
    none_idx = recipes.index("none") if "none" in recipes else None
    variants = [(m, f) for m in models for f in (["knn"] if m == "knn" else formulations)]

    rows = []
    for held in np.unique(datasets):
        te, tr = datasets == held, datasets != held
        X_tr, X_te = _impute(X_all[tr], X_all[te])
        S_tr, S_te = S_all[tr], S_all[te]
        fixed = int(np.nanargmax(np.nanmean(S_tr, axis=0)))
        picks = {("fixed_best", "-"): np.full(te.sum(), fixed)}
        if none_idx is not None:
            picks[("none", "-")] = np.full(te.sum(), none_idx)
        for model, form in variants:
            t0 = time.time()
            try:
                if form == "knn":
                    picks[(model, form)] = _select_knn(X_tr, S_tr, X_te)
                elif form == "classify":
                    picks[(model, form)] = _select_classify(model, X_tr, S_tr, X_te, recipes,
                                                            num_gpus)
                else:
                    picks[(model, form)] = _select_rank(model, X_tr, S_tr, X_te, recipes,
                                                        num_gpus)
            except Exception as exc:  # report and keep the other models running
                print(f"  [{group}] {model}/{form} failed on held-out {held}: {exc!r}",
                      flush=True)
                continue
            if model in FM_CLASSES:
                print(f"  [{group}] {held}: {model}/{form} {time.time() - t0:.1f}s", flush=True)
        keys_te = meta.loc[te, "key"].to_numpy()
        subtypes = meta.loc[te, "task_type"].to_numpy()
        ds_te = meta.loc[te, "dataset_id"].to_numpy()
        for (model, form), idx in picks.items():
            for i, k in enumerate(keys_te):
                s = S_te[i]
                oracle = np.nanmax(s)
                chosen = s[idx[i]]
                rows.append({
                    "group": group, "task_type": subtypes[i], "key": k, "dataset_id": ds_te[i],
                    "unit": held,
                    "model": model, "formulation": form, "recipe": recipes[idx[i]],
                    "score": chosen, "oracle_score": oracle,
                    "fixed_best_recipe": recipes[fixed], "fixed_best_score": s[fixed],
                    "best_recipe": recipes[int(np.nanargmax(s))],
                    "top1": bool(chosen >= oracle - TIE_TOL),
                    "top3": bool(chosen >= np.sort(s[~np.isnan(s)])[::-1][:3].min() - TIE_TOL),
                })
        # Chance level: the expected score of a uniformly random recipe (an expectation, so
        # top-1/top-3 are the probabilities of hitting them).
        for i, k in enumerate(keys_te):
            s = S_te[i]
            valid = s[~np.isnan(s)]
            oracle = valid.max()
            rows.append({
                "group": group, "task_type": subtypes[i], "key": k, "dataset_id": ds_te[i],
                "unit": held, "model": "random", "formulation": "-", "recipe": "(uniform)",
                "score": valid.mean(), "oracle_score": oracle,
                "fixed_best_recipe": recipes[fixed], "fixed_best_score": s[fixed],
                "best_recipe": recipes[int(np.nanargmax(s))],
                "top1": float((valid >= oracle - TIE_TOL).mean()),
                "top3": float((valid >= np.sort(valid)[::-1][:3].min() - TIE_TOL).mean()),
            })
    return pd.DataFrame(rows)


def _dataset_bootstrap(values: pd.Series, datasets: pd.Series, n_boot: int) -> tuple[float, float]:
    """95% percentile CI for a mean over targets, resampling whole datasets with replacement."""
    rng = np.random.default_rng(SEED)
    by_ds = {d: values[datasets == d].to_numpy(dtype=float) for d in datasets.unique()}
    ids = list(by_ds)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        drawn = rng.choice(len(ids), size=len(ids), replace=True)
        boots[b] = np.concatenate([by_ds[ids[j]] for j in drawn]).mean()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


def _summarise(per_key: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    # The normalised score is floored at 0 below the median, so chance (a uniformly random
    # recipe) sits near 0.24, and the in-fold fixed-best recipe can land below it on a new family.
    # A selector has to beat both, so both gains are reported.
    rand = per_key[per_key["model"] == "random"].set_index(["group", "key"])["score"]
    out = []
    for (group, model, form), sub in per_key.groupby(["group", "model", "formulation"],
                                                      sort=False):
        gain = sub["score"] - sub["fixed_best_score"]
        lo, hi = _dataset_bootstrap(gain, sub["unit"], n_boot)
        s_lo, s_hi = _dataset_bootstrap(sub["score"], sub["unit"], n_boot)
        gain_r = sub["score"].to_numpy() - rand.loc[list(zip(sub["group"], sub["key"]))].to_numpy()
        gain_r = pd.Series(gain_r, index=sub.index)
        r_lo, r_hi = _dataset_bootstrap(gain_r, sub["unit"], n_boot)
        out.append({
            "gain_vs_random": gain_r.mean(), "gain_vs_random_ci_lo": r_lo,
            "gain_vs_random_ci_hi": r_hi,
            "group": group, "model": model, "formulation": form,
            "n_targets": len(sub), "n_datasets": sub["dataset_id"].nunique(),
            "n_holdout_units": sub["unit"].nunique(),
            "mean_score": sub["score"].mean(), "score_ci_lo": s_lo, "score_ci_hi": s_hi,
            "gain_vs_fixed_best": gain.mean(), "gain_ci_lo": lo, "gain_ci_hi": hi,
            "win_rate_vs_fixed_best": float((gain > TIE_TOL).mean()),
            "loss_rate_vs_fixed_best": float((gain < -TIE_TOL).mean()),
            "regret_to_oracle": (sub["oracle_score"] - sub["score"]).mean(),
            "top1_accuracy": sub["top1"].mean(), "top3_hit_rate": sub["top3"].mean(),
            "n_distinct_picks": sub["recipe"].nunique(),
        })
    res = pd.DataFrame(out)
    return res.sort_values(["group", "mean_score"], ascending=[True, False])


def _display_tree(group: str, meta: pd.DataFrame, S: pd.DataFrame, feature_cols: list[str],
                  out_dir: Path) -> None:
    """Depth-3 tree on ALL targets of the group: the readable rule set, not a held-out estimate."""
    X_raw = np.where(np.isinf(meta[feature_cols].to_numpy(dtype=float)), np.nan,
                     meta[feature_cols].to_numpy(dtype=float))
    keep = ~np.isnan(X_raw).all(axis=0)
    names = np.asarray(feature_cols)[keep]
    X_kept = X_raw[:, keep]
    X_kept = np.where(np.isnan(X_kept), np.nanmedian(X_kept, axis=0), X_kept)
    var = X_kept.std(axis=0) > 0
    names, X_kept = names[var], X_kept[:, var]
    S_g = S.loc[meta["key"]].to_numpy(dtype=float)
    y = np.asarray(S.columns)[np.nanargmax(S_g, axis=1)]
    clf = DecisionTreeClassifier(max_depth=TREE_DEPTH, random_state=SEED).fit(X_kept, y)
    text = export_text(clf, feature_names=list(names), max_depth=TREE_DEPTH)
    path = out_dir / f"tree_{group}.txt"
    path.write_text(f"# {group}: depth-{TREE_DEPTH} tree for the best recipe, fit on all "
                    f"{len(meta)} targets ({meta['dataset_id'].nunique()} datasets).\n"
                    f"# The rule set only; its held-out quality is the 'tree/classify' row of "
                    f"selector_summary.csv. EXPLORATORY, not in the paper.\n\n" + text)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell-ranks", default=str(REPO_ROOT / "results" / "main_grid" / "analysis" / "within_cell_ranks.csv"))
    ap.add_argument("--meta-features", default=str(REPO_ROOT / "results" / "descriptor_selector" / "meta_features_v3.csv"))
    ap.add_argument("--models", nargs="+", default=SKLEARN_MODELS,
                    choices=SKLEARN_MODELS + list(FM_CLASSES))
    ap.add_argument("--formulations", nargs="+", default=["classify", "rank"],
                    choices=["classify", "rank"])
    ap.add_argument("--groups", nargs="+", default=["classification", "regression"],
                    choices=["classification", "regression"])
    ap.add_argument("--holdout", default="family", choices=["family", "dataset"],
                    help="Unit left out per fold and resampled by the bootstrap (see "
                         "FAMILY_PREFIXES); 'family' is the honest estimate for a new dataset")
    ap.add_argument("--num-gpus", type=int, default=0, help="GPUs for the foundation models")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "results" / "descriptor_selector" / "v3"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cells = pd.read_csv(args.cell_ranks)
    meta = pd.read_csv(args.meta_features)
    S = _score_table(cells)
    missing = sorted(set(S.index) - set(meta["key"]))
    if missing:
        print(f"Note: {len(missing)} target(s) have scores but no meta-features, excluded: "
              f"{', '.join(missing[:10])}{' ...' if len(missing) > 10 else ''}")
    meta = meta[meta["key"].isin(S.index)].reset_index(drop=True)
    feature_cols = [c for c in meta.columns if c not in ID_COLS]
    meta["group"] = meta["task_type"].map(_group)
    meta["unit"] = (meta["dataset_id"].map(_family) if args.holdout == "family"
                    else meta["dataset_id"])

    per_key = []
    for group in args.groups:
        sub = meta[meta["group"] == group].reset_index(drop=True)
        if sub["unit"].nunique() < 5:
            print(f"[{group}] only {sub['unit'].nunique()} held-out units -- skipped")
            continue
        print(f"[{group}] {len(sub)} targets, {sub['dataset_id'].nunique()} datasets, "
              f"{sub['unit'].nunique()} leave-one-{args.holdout}-out folds, {S.shape[1]} "
              f"recipes, {len(feature_cols)} meta-features", flush=True)
        per_key.append(_lodo(group, sub, S, feature_cols, args.models, args.formulations,
                             args.num_gpus))
        if "tree" in args.models:
            _display_tree(group, sub, S, feature_cols, out_dir)

    per_key = pd.concat(per_key, ignore_index=True)
    summary = _summarise(per_key, args.bootstrap)
    per_key.to_csv(out_dir / "selector_per_target.csv", index=False)
    summary.to_csv(out_dir / "selector_summary.csv", index=False)
    cols = ["group", "model", "formulation", "mean_score", "gain_vs_fixed_best", "gain_ci_lo",
            "gain_ci_hi", "gain_vs_random", "gain_vs_random_ci_lo", "gain_vs_random_ci_hi",
            "win_rate_vs_fixed_best", "regret_to_oracle", "top1_accuracy"]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary[cols].round(3).to_string(index=False))
    print(f"\nWritten: {out_dir / 'selector_summary.csv'}, {out_dir / 'selector_per_target.csv'}")


if __name__ == "__main__":
    main()
