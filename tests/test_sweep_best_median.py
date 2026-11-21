"""sweep_best_median: weighted median and best-value selection for Table S7."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from sweep_best_median import best_median, pick_best, weighted_median  # noqa: E402


def test_weighted_median_equals_median_of_expanded_sample():
    rng = np.random.default_rng(0)
    for _ in range(200):
        v = rng.normal(size=rng.integers(1, 12))
        w = rng.integers(0, 4, size=(1, len(v)))
        if w.sum() == 0:
            continue
        assert np.isclose(weighted_median(v, w)[0], np.median(np.repeat(v, w[0])))


def test_default_wins_a_tie():
    assert pick_best(np.array([0.0, 0.0, -0.1]), ["a", "d", "c"], "d") == 1
    assert pick_best(np.array([0.2, 0.0, 0.2]), ["a", "d", "c"], "d") == 0


def test_best_median_picks_largest_median_and_interval_not_below_zero():
    rows = []
    for ds in range(4):
        for k in range(3):
            key = f"d{ds}_t{k}"
            rows += [{"dataset": f"d{ds}", "model": "M", "key": key, "variant": "def", "is_default": True, "gain_native": 0.0},
                     {"dataset": f"d{ds}", "model": "M", "key": key, "variant": "good", "is_default": False, "gain_native": 0.05 + 0.01 * k},
                     {"dataset": f"d{ds}", "model": "M", "key": key, "variant": "bad", "is_default": False, "gain_native": -0.1}]
    r = best_median(pd.DataFrame(rows), 200, "test")
    assert r["best_variant"] == "good" and np.isclose(r["gain_native_median"], 0.06)
    assert r["gain_native_median_ci_lo"] >= 0.0
