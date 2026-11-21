"""Tie snapping and sign test of analyze_region_checks_all_models."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_region_checks_all_models import pct, sign_p, snap  # noqa: E402


def test_snap_zeroes_float_noise_but_keeps_real_differences():
    x = pd.Series([1e-15, -4e-9, 1e-6 * 0.5, 2e-6, -0.04])
    out = snap(x)
    assert out.tolist()[:3] == [0.0, 0.0, 0.0]
    assert out.iloc[3] == 2e-6 and out.iloc[4] == -0.04


def test_sign_test_ignores_ties():
    # 1 positive of 8 non-zero targets -> two-sided p = 0.0703; zeros do not count
    v = pd.Series([0.1] + [-0.1] * 7 + [0.0, 0.0])
    assert abs(sign_p(v) - 0.0703125) < 1e-9


def test_pct_is_rmse_change_of_native_difference():
    assert np.isclose(pct(-np.log(1.1)), 10.0)
