"""select_recipe_from_descriptors.median_boot_ci: median and difference of medians with a unit bootstrap."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from select_recipe_from_descriptors import median_boot_ci  # noqa: E402


def test_median_and_difference_of_medians():
    rng = np.random.default_rng(3)
    a, b = rng.normal(0.1, 0.2, 80), rng.normal(0.0, 0.2, 80)
    units = np.repeat(np.arange(8), 10)
    m, lo, hi = median_boot_ci(a, units, 400)
    assert np.isclose(m, np.median(a)) and lo <= m <= hi
    d, dlo, dhi = median_boot_ci(a, units, 400, ref=b)
    assert np.isclose(d, np.median(a) - np.median(b)) and dlo <= d <= dhi


def test_same_rule_has_zero_difference():
    a = np.linspace(-1, 1, 30)
    assert median_boot_ci(a, np.repeat([0, 1, 2], 10), 200, ref=a) == (0.0, 0.0, 0.0)
