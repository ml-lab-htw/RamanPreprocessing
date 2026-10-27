"""Arm construction of ``scripts/run_cross_instrument_averaged.py`` (Study 3c-ii)."""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import run_cross_instrument_averaged as xi  # noqa: E402


def _instruments(n_core=4, n_pair=3, reps=2, seed=0):
    """Synthetic instruments: core samples on all 8, pair samples on two instruments each.
    Spectrum of sample s on instrument i = gain_i * (s + 1) on every channel."""
    rng = np.random.default_rng(seed)
    core = [(float(s + 1), 0.0, float(s) / 10) for s in range(n_core)]
    pairs = [(float(100 + s), float(s + 1), 0.0) for s in range(n_pair)]
    pair_members = [xi.INSTRUMENTS[2 * s % 8: 2 * s % 8 + 2] for s in range(n_pair)]
    per_instrument = {}
    for k, inst in enumerate(xi.INSTRUMENTS):
        axis = np.linspace(300 + k, 1900 - k, 400 + 10 * k)  # different axis per instrument
        gain = 10.0 ** k
        rows, spectra = [], []
        samples = core + [p for p, m in zip(pairs, pair_members) if inst in m]
        for t in samples:
            for _ in range(reps):
                rows.append(t)
                spectra.append(np.full(len(axis), gain * t[0]) + rng.normal(0, 1e-9, len(axis)))
        per_instrument[inst] = (axis, np.array(spectra), np.array(rows))
    grid = xi.common_grid([v[0] for v in per_instrument.values()])
    means = xi.scale_instruments(
        {i: xi.instrument_means(a, s, t, grid) for i, (a, s, t) in per_instrument.items()})
    return means, grid, core, pairs


def test_grid_is_the_overlap_of_all_axes():
    grid = xi.common_grid([np.array([303.7, 1000, 3500]), np.array([300.0, 1941.3])])
    assert grid[0] == 304 and grid[-1] == 1940 and np.allclose(np.diff(grid), 2.0)


def test_core_arm_sizes_and_nesting():
    means, grid, core, _ = _instruments()
    sizes = {}
    for n, rows_per_sample in [(1, 8), (2, 4), (4, 2), (8, 1)]:
        X, T, sid, labels = xi.build_arm(f"xinstr_core_n{n}", means, grid)
        assert len(X) == len(core) * rows_per_sample
        assert np.bincount(sid).tolist() == [rows_per_sample] * len(core)
        assert all(len(lab.split("+")) == n for lab in labels)
        sizes[n] = len(X)
    # Each N=2 pair lies inside one N=4 quad, both quads inside the octet.
    for pair in xi.CORE_GROUPS[2]:
        assert sum(set(pair) <= set(q) for q in xi.CORE_GROUPS[4]) == 1


def test_gain_scaling_makes_instruments_comparable():
    # Gains span 1e0..1e7; after per-instrument scaling a sample's spectra agree across
    # instruments up to the shared within-instrument shape, so the octet mean is not one
    # instrument's spectrum.
    means, grid, core, _ = _instruments()
    X1, _, sid1, _ = xi.build_arm("xinstr_core_n1", means, grid)
    per_sample = X1[sid1 == 0].mean(axis=1)
    assert per_sample.max() / per_sample.min() == pytest.approx(1.0, rel=1e-6)


def test_targets_and_pair_tier():
    means, grid, core, pairs = _instruments()
    X, T, sid, labels = xi.build_arm("xinstr_core_n8", means, grid)
    assert sorted(map(tuple, T.tolist())) == sorted(core)
    Xp1, Tp1, sp1, lp1 = xi.build_arm("xinstr_pair_n1", means, grid)
    Xp2, Tp2, sp2, lp2 = xi.build_arm("xinstr_pair_n2", means, grid)
    assert len(Xp1) == 2 * len(pairs) and len(Xp2) == len(pairs)
    assert np.bincount(sp1).tolist() == [2] * len(pairs)
    assert all(len(lab.split("+")) == 2 for lab in lp2)
    # The pair mean equals the mean of the two single-instrument rows.
    for s in range(len(pairs)):
        assert np.allclose(Xp2[sp2 == s][0], Xp1[sp1 == s].mean(axis=0))


def test_sample_key_ignores_zeros_and_nans():
    assert xi.sample_key(np.array([0.5, 0.0, np.nan])) == xi.sample_key(np.array([0.5, np.nan, 0.0]))
