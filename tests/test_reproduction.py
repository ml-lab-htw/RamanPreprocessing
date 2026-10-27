"""Re-running an analysis on the shipped per-fold scores reproduces the shipped outputs.

Each analysis writes into a temporary directory, and every CSV it writes is compared with the
published file of the same name (numbers to a relative tolerance of 1e-9, text exactly).
Study 9 takes about six minutes and runs only with ``--run-slow``.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]

CASES = {
    "study3c_i": (["analyze_replicate_averaging.py", "--scores",
                   "results/replicate_averaging/study3c_i_scores_fullmatrix_20261025.csv"],
                  "results/replicate_averaging/analysis_fullmatrix"),
    "study3c_ii": (["analyze_cross_instrument_averaging.py", "--scores",
                    "results/cross_instrument_averaging/study3c_ii_scores_htw_20261025.csv"],
                   "results/cross_instrument_averaging/analysis"),
    "study4a": (["analyze_microgel_fingerprint_study.py"], "results/analysis/microgel_fp"),
    "study5": (["analyze_study5_kfold.py", "--refit-fold-scores",
                "results/kfold/study5/analysis/study5_bag3_fold_scores_20261025.csv"],
               "results/kfold/study5/analysis/main"),
    "study9": (["analyze_small_n_study.py", "--fold-scores",
                "results/kfold/study9/analysis/study9_fold_scores_htw_20261021.csv"],
               "results/kfold/study9/analysis"),
}
SLOW = {"study9"}


def assert_frames_match(new: pd.DataFrame, ref: pd.DataFrame, name: str) -> None:
    assert list(new.columns) == list(ref.columns), f"{name}: columns differ"
    assert new.shape == ref.shape, f"{name}: shape {new.shape} != {ref.shape}"
    for col in ref.columns:
        a, b = new[col], ref[col]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            ok = np.allclose(a.to_numpy(float), b.to_numpy(float), rtol=1e-9, atol=1e-12, equal_nan=True)
        else:
            ok = a.astype(str).equals(b.astype(str))
        assert ok, f"{name}: column {col!r} differs"


@pytest.mark.parametrize("study", [pytest.param(s, marks=pytest.mark.slow) if s in SLOW else s
                                   for s in CASES])
def test_analysis_reproduces_published_outputs(study, tmp_path, unchanged_tree):
    args, published = CASES[study]
    script, *rest = args
    env = {**os.environ, "MPLBACKEND": "Agg"}
    subprocess.run([sys.executable, str(ROOT / "scripts" / script), *rest, "--out-dir", str(tmp_path)],
                   cwd=ROOT, check=True, capture_output=True, env=env, timeout=1800)
    ref_dir = ROOT / published
    written = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*.csv"))
    assert written, "the analysis wrote no CSV"
    for rel in written:
        assert (ref_dir / rel).exists(), f"{rel} is not published"
        assert_frames_match(pd.read_csv(tmp_path / rel), pd.read_csv(ref_dir / rel), str(rel))
