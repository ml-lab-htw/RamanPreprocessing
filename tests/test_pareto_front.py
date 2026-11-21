"""Pareto frontier of the speed-vs-score figure (scripts/plot_prep_effects_kfold.py)."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from plot_prep_effects_kfold import pareto_front  # noqa: E402


def test_keeps_only_undominated_models_sorted_by_time():
    pts = pd.DataFrame({"model": list("ABCDE"),
                        "median": [10.0, 1.0, 5.0, 100.0, 5.0],   # training time, lower is better
                        "score": [3.0, 9.0, 6.0, 1.0, 7.0]})      # distance to best, lower is better
    front = pareto_front(pts)
    # E is dominated by C (same time, worse score); nothing else is dominated
    assert front["model"].tolist() == ["B", "C", "A", "D"]


def test_slower_and_not_closer_is_dropped():
    pts = pd.DataFrame({"model": ["fast_good", "slow_bad", "slow_equal"],
                        "median": [1.0, 50.0, 60.0], "score": [2.0, 5.0, 2.0]})
    assert pareto_front(pts)["model"].tolist() == ["fast_good"]
