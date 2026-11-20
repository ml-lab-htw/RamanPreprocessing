"""Evaluate a model or a recipe on the benchmark's targets and folds, and compare it with the paper.

This is the light route: any scikit-learn estimator, preceded by a recipe, is fitted on each outer
fold's training spectra and scored on its test spectra, with RMSE (regression) or balanced accuracy
(classification), the paper's metrics. Nothing else is tuned or wrapped, so it runs in seconds to
minutes per target on a laptop::

    from sklearn.cross_decomposition import PLSRegression
    import ramanprep

    res = ramanprep.evaluate(PLSRegression(10), recipes=["none", "snv", "bc_snv_avgpool"],
                             task_type="regression")
    ramanprep.summarize(res)            # median change against no preprocessing, per recipe
    ramanprep.compare_with_paper(res)   # distance to each target's best configuration in the paper

A new recipe is any scikit-learn transformer, passed by name in a dict
(``recipes={"none": ramanprep.recipe("none"), "mine": my_transformer}``). The paper's models ran inside
RamanBench's AutoGluon/TabArena protocol (bagging, time limits, model-specific defaults); to run a
model under that protocol use RamanBench's ``raman_bench.evaluate.evaluate_estimator`` instead (see
``docs/extending.md``). Scores of the light route are therefore comparable with each other, and with the
paper only approximately.
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score, mean_squared_error
from sklearn.pipeline import make_pipeline

from .benchmark import load_target, paper_scores, targets
from .recipes import recipe

METRIC = {"regression": "rmse", "classification": "balanced_accuracy"}


def _score(task_type: str, y_true, y_pred) -> float:
    if task_type == "regression":
        return float(np.sqrt(mean_squared_error(np.asarray(y_true, float), np.ravel(y_pred))))
    return float(balanced_accuracy_score(y_true, np.ravel(y_pred)))


def _recipes(recipes) -> dict:
    if isinstance(recipes, str):
        recipes = [recipes]
    if isinstance(recipes, Mapping):
        return dict(recipes)
    return {name: recipe(name) for name in recipes}


def evaluate(estimator, recipes: Iterable[str] | Mapping = ("none",), *, tasks: Iterable[str] | None = None,
             task_type: str | None = None, cache_dir: str = ".cache_v1") -> pd.DataFrame:
    """Score ``estimator`` after each recipe on the paper's three outer folds.

    ``recipes``: benchmark recipe names (:func:`ramanprep.recipe_names`) or a dict ``{name: transformer}``.
    ``tasks``: target keys (:func:`ramanprep.targets`); default all targets of ``task_type``.
    Returns one row per target, recipe and fold: ``task``, ``task_type``, ``recipe``, ``fold``,
    ``metric``, ``score``, ``fit_seconds``.
    """
    if tasks is None:
        if task_type is None:
            raise ValueError("give tasks or task_type ('regression' or 'classification')")
        tasks = targets(task_type)["task"].tolist()
    tasks = list(tasks)
    preps = _recipes(recipes)
    rows, t0 = [], time.time()
    for i, task in enumerate(tasks, 1):
        t = load_target(task, cache_dir=cache_dir)
        if task_type is not None and t.task_type != task_type:
            raise ValueError(f"{task} is a {t.task_type} target, not {task_type}")
        for name, prep in preps.items():
            for fold in range(3):
                X_tr, X_te, y_tr, y_te = t.split(fold)
                model = make_pipeline(clone(prep), clone(estimator))
                start = time.time()
                model.fit(X_tr, y_tr)
                rows.append({"task": task, "task_type": t.task_type, "recipe": name, "fold": fold,
                             "metric": METRIC[t.task_type], "score": _score(t.task_type, y_te, model.predict(X_te)),
                             "fit_seconds": time.time() - start})
        done = time.time() - t0
        print(f"[{i}/{len(tasks)}] {task}: {len(t.y)} spectra, {len(preps)} recipes "
              f"({done:.0f} s, about {done / i * (len(tasks) - i):.0f} s left)", flush=True)
    return pd.DataFrame(rows)


def config_scores(results: pd.DataFrame) -> pd.DataFrame:
    """Mean of the three test folds per target and recipe, the paper's score of a configuration."""
    n = results.groupby(["task", "recipe"])["fold"].nunique()
    if (n != 3).any():
        raise ValueError(f"every (task, recipe) needs its three folds; incomplete: {n[n != 3].index.tolist()}")
    return results.groupby(["task", "task_type", "metric", "recipe"], as_index=False)["score"].mean()


def change_vs_none(results: pd.DataFrame) -> pd.DataFrame:
    """Per target and recipe, the change against ``none``: % change in RMSE (negative = better) or
    the change in balanced accuracy in percentage points (positive = better)."""
    s = config_scores(results)
    if "none" not in set(s["recipe"]):
        raise ValueError("the results need the recipe 'none' as the reference")
    base = s[s["recipe"] == "none"].set_index("task")["score"]
    s = s[s["recipe"] != "none"].copy()
    ref = s["task"].map(base)
    reg = s["task_type"] == "regression"
    s["change"] = np.where(reg, 100 * (s["score"] / ref - 1), 100 * (s["score"] - ref))
    s["unit"] = np.where(reg, "% RMSE", "pp balanced accuracy")
    return s


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Per task type and recipe: median change against ``none`` over the targets, the share of targets
    where the recipe is worse than ``none``, and the number of targets. Sorted best first."""
    c = change_vs_none(results)
    worse = np.where(c["task_type"] == "regression", c["change"] > 0, c["change"] < 0)
    out = (c.assign(worse=worse).groupby(["task_type", "unit", "recipe"], as_index=False)
           .agg(median_change=("change", "median"), share_worse=("worse", "mean"), n_targets=("task", "nunique")))
    sign = np.where(out["task_type"] == "regression", 1, -1)
    return (out.assign(_k=sign * out["median_change"]).sort_values(["task_type", "_k"])
            .drop(columns="_k").reset_index(drop=True))


def compare_with_paper(results: pd.DataFrame, name: str = "yours") -> pd.DataFrame:
    """Your configurations next to the paper's 15 models on the same targets.

    For every target the reference is its best configuration in the paper (any model, any recipe). The
    distance to it is the % RMSE above it (regression) or the balanced accuracy below it in percentage
    points (classification); 0 is the paper's best, negative beats it. Returns per task type, model and
    recipe the median distance over the targets you evaluated, your rows labelled ``name``, sorted best
    first.
    """
    yours = config_scores(results).assign(model=name, family=name)
    paper = paper_scores()
    paper = paper[paper["task"].isin(set(yours["task"]))]
    best = paper.groupby(["task", "task_type"])["score"].agg(["min", "max"]).reset_index()
    best["best"] = np.where(best["task_type"] == "regression", best["min"], best["max"])
    both = pd.concat([paper, yours[paper.columns]], ignore_index=True).merge(best[["task", "best"]], on="task")
    reg = both["task_type"] == "regression"
    both["distance"] = np.where(reg, 100 * (both["score"] / both["best"] - 1), 100 * (both["best"] - both["score"]))
    out = (both.groupby(["task_type", "model", "family", "recipe"], as_index=False)
           .agg(median_distance=("distance", "median"), n_targets=("task", "nunique")))
    out["unit"] = np.where(out["task_type"] == "regression", "% RMSE above best", "pp below best")
    return out.sort_values(["task_type", "median_distance"]).reset_index(drop=True)
