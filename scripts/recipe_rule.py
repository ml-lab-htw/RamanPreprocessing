"""The median rule for choosing one fixed recipe.

Every fixed recipe choice in the paper (global recipe, family recipe, per-model recipe, the
in-sample model best and the descriptor-selector baselines) uses this rule:

  the recipe with the lowest median change against ``none`` over the (model, target) pairs it is
  chosen on, in % RMSE (regression) or percentage points of balanced accuracy (classification);
  ``none`` counts as a candidate with change 0, and an exact tie goes to ``none`` if it is tied,
  else to the alphabetically first recipe. There is no tolerance and no training-time tie-break.

Effects come on the internal scale of ``analyze_study1_native_effects`` (negative = better): log
RMSE ratio for regression, minus the balanced-accuracy difference (fraction) for classification.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NONE = "none"


def nested_pick(val: pd.Series) -> str:
    """Recipe with the best validation score (``val``: recipe -> score, lower is better).

    An exact tie goes to ``none`` if it is tied, else to the alphabetically first recipe, so the
    pick does not depend on the order of the rows."""
    tied = val.index[val == val.min()]
    return NONE if NONE in tied else min(tied)


def points(internal, task: str):
    """Internal effect -> change in points, lower is better (% RMSE or -pp balanced accuracy)."""
    v = np.asarray(internal, dtype=float)
    return 100.0 * (np.exp(v) - 1.0) if task == "regression" else 100.0 * v


def median_points(E: pd.DataFrame, task: str) -> pd.Series:
    """Median change in points per recipe of a pairs x recipes effect matrix, ``none`` at 0."""
    med = pd.Series(points(np.nanmedian(E.to_numpy(dtype=float), axis=0), task), index=E.columns)
    if NONE not in med.index:
        med[NONE] = 0.0
    return med.dropna()


def median_rule(E: pd.DataFrame, task: str) -> str:
    """Recipe chosen by the median rule on the pairs (rows) of ``E`` (columns = recipes)."""
    med = median_points(E, task)
    tied = med.index[med == med.min()]
    return NONE if NONE in tied else min(tied)
