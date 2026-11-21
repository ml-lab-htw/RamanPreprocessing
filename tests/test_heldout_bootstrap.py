"""heldout_bootstrap: weighted median rule equals recipe_rule.median_rule; weights act as duplicates."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from heldout_bootstrap import choose, heldout  # noqa: E402
from recipe_rule import median_rule  # noqa: E402


def test_choose_matches_median_rule_with_ties_and_nan():
    rng = np.random.default_rng(0)
    recipes = ["a", "b", "none", "z"]
    for _ in range(100):
        E = rng.normal(size=(7, 4)).round(1)
        E[:, 2] = 0.0
        E[rng.random(E.shape) < 0.1] = np.nan
        E[:, 2] = 0.0
        pick = choose(E, recipes, np.ones((1, 7)))[0]
        ref = median_rule(pd.DataFrame(E, columns=recipes).drop(columns="none"), "classification")
        assert recipes[pick] == ref


def test_weight_two_equals_duplicated_target():
    E = np.array([[-0.2, 0.0], [0.1, 0.0], [-0.05, 0.0]])
    recipes = ["a", "none"]
    w = np.array([[2.0, 1.0, 0.0]])
    dup = np.array([[-0.2, 0.0], [-0.2, 0.0], [0.1, 0.0]])
    assert np.allclose(heldout(E, recipes, w, w), heldout(dup, recipes, np.ones((1, 3)), np.ones((1, 3))))
