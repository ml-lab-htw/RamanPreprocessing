"""The ramanprep package: its data (recipes, the paper's fixed recipes, targets, folds, scores) and
the light evaluation on a synthetic target (no download)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import ramanprep as rp
from ramanprep import evaluation as ev


def test_recipes_are_ramanbench_recipes():
    pytest.importorskip("raman_bench.preprocessing.recipes")
    names = rp.recipe_names()
    assert len(names) == 26 and set(names) == set(rp.paper_scores()["recipe"])
    assert rp.recipe_definition("none")["preprocessing"] == {}
    assert rp.recipe_description("bc_snv_avgpool") == "AsLS baseline -> SNV -> average pooling"


def test_fixed_recipes():
    names = set(rp.paper_scores()["recipe"])
    assert len(names) == 26 and "none" in names
    for task in ("regression", "classification"):
        assert rp.default_recipe(task, rule="global") in names
        for fam in rp.FAMILIES:
            assert rp.default_recipe(task, family=fam) in names
    for model in rp.paper_scores()["model"].unique():
        assert rp.default_recipe("classification", rule="model", model=model) in names
        assert rp.default_recipe("regression", model=model) == rp.default_recipe(
            "regression", family=rp.model_family(model))
    with pytest.raises(ValueError):
        rp.default_recipe("regression", family="Linear")


def test_targets_folds_and_scores_agree():
    t = rp.targets()
    assert len(t) == 118 and t["task_type"].value_counts().to_dict() == {"regression": 106, "classification": 12}
    f = rp.paper_folds()
    assert f.groupby("task").size().to_dict() == t.set_index("task")["n_spectra"].to_dict()
    assert not f.duplicated(["task", "spectrum_id"]).any() and set(f["fold"]) == {0, 1, 2}
    s = rp.paper_scores()
    n = s.groupby("task_type")[["model", "recipe", "task"]].nunique().prod(axis=1)
    assert len(s) == n.sum() and s["recipe"].nunique() == 26
    assert set(s.loc[s["task_type"] == "regression", "metric"]) == {"rmse"}
    assert set(s.loc[s["task_type"] == "classification", "metric"]) == {"balanced_accuracy"}


def test_every_recipe_transforms_spectra():
    pytest.importorskip("raman_bench.preprocessing.recipes")
    rng = np.random.default_rng(0)
    shifts = np.linspace(400, 1800, 300)
    X = pd.DataFrame(rng.normal(1, 0.1, (40, 300)) + np.exp(-((shifts - 1000) / 30) ** 2), columns=shifts)
    for name in rp.recipe_names():
        Z = rp.recipe(name).fit_transform(X)
        assert len(Z) == 40 and np.isfinite(np.asarray(Z, float)).all(), name


def _fake_target(task: str, task_type: str, n: int = 60) -> rp.Target:
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(n, 20)), columns=np.arange(20, dtype=float))
    y = pd.Series(X.iloc[:, 0] * 2 + rng.normal(scale=0.1, size=n)) if task_type == "regression" \
        else pd.Series(np.where(X.iloc[:, 0] > 0, "a", "b"))
    return rp.Target(task=task, task_type=task_type, X=X, y=y, folds=np.arange(n) % 3)


def test_light_evaluation_and_comparison(monkeypatch):
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import FunctionTransformer, StandardScaler

    reg, cls = rp.targets("regression")["task"][0], rp.targets("classification")["task"][0]
    monkeypatch.setattr(ev, "load_target", lambda task, **_: _fake_target(task, rp.targets().set_index("task").loc[task, "task_type"]))
    recipes = {"none": FunctionTransformer(), "scaled": StandardScaler()}
    res = pd.concat([rp.evaluate(Ridge(), recipes, tasks=[reg]), rp.evaluate(LogisticRegression(), recipes, tasks=[cls])])
    assert len(res) == 2 * 2 * 3 and set(res["metric"]) == {"rmse", "balanced_accuracy"}
    c = rp.change_vs_none(res).set_index("task")
    s = rp.config_scores(res).set_index(["task", "recipe"])["score"]
    assert c.loc[reg, "change"] == pytest.approx(100 * (s[(reg, "scaled")] / s[(reg, "none")] - 1))
    assert c.loc[cls, "change"] == pytest.approx(100 * (s[(cls, "scaled")] - s[(cls, "none")]))
    assert set(rp.summarize(res)["recipe"]) == {"scaled"}
    cmp = rp.compare_with_paper(res, name="mine")
    paper = cmp[cmp["model"] != "mine"]
    assert (paper.groupby("task_type")["median_distance"].min() == 0).all()  # the paper's best configuration
    assert set(cmp.loc[cmp["model"] == "mine", "recipe"]) == {"none", "scaled"}
