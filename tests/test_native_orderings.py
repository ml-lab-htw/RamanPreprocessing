"""scripts/native_orderings.py: pair effects against none (log RMSE ratio; minus the balanced-accuracy
difference) and the orderings with targets, datasets or domains weighted equally."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import native_orderings as no  # noqa: E402


def _cells(task, scores):
    rows = []
    for (model, dataset, domain, key), per_recipe in scores.items():
        for recipe, s in per_recipe.items():
            rows.append({"task_type": task, "model": model, "dataset": dataset, "domain": domain, "key": key,
                         "recipe": recipe, "score": s})
    return pd.DataFrame(rows)


def test_pair_effects_signs():
    reg = _cells("regression", {("PLS", "a", "bio", "a__0"): {"none": 2.0, "snv": 1.0}})
    cls = _cells("classification", {("PLS", "b", "bio", "b__0"): {"none": 0.6, "snv": 0.7}})
    E = no.pair_effects(pd.concat([reg, cls])).set_index("task_type")["effect"]
    assert np.isclose(E["regression"], np.log(0.5)) and np.isclose(E["classification"], -0.1)


def test_weighting_levels():
    # dataset a has two targets (effects -1, -1), dataset b one (effect +1), both in one domain
    E = pd.DataFrame({"recipe": "snv", "domain": "bio", "dataset": ["a", "a", "b"],
                      "key": ["a__0", "a__1", "b__0"], "effect": [-1.0, -1.0, 1.0]})
    assert np.isclose(no.ordering(E, "target")["snv"], -1 / 3)
    assert np.isclose(no.ordering(E, "dataset")["snv"], 0.0)
    assert np.isclose(no.ordering(E, "domain")["snv"], 0.0)
    assert np.isclose(no.ordering(E, "median")["snv"], -1.0)
