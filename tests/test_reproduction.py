"""Re-running an analysis on the shipped per-fold scores reproduces the shipped outputs.

Each analysis writes into a temporary directory, and every CSV it writes is compared with the
published file of the same name (numbers to a relative tolerance of 1e-9, text exactly).
The analyses marked slow (several minutes each) run only with ``--run-slow``.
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
    "replicate_averaging": (["analyze_replicate_averaging.py", "--scores",
                             "results/spectral_quality/replicate_averaging/scores.csv.gz",
                             "results/spectral_quality/replicate_averaging/scores_gpu.csv.gz"],
                            "results/spectral_quality/replicate_averaging/analysis"),
    "cross_instrument_averaging": (["analyze_cross_instrument_averaging.py", "--scores",
                                    "results/spectral_quality/cross_instrument_averaging/scores.csv.gz",
                                    "results/spectral_quality/cross_instrument_averaging/scores_gpu.csv.gz"],
                                   "results/spectral_quality/cross_instrument_averaging/analysis"),
    "microgel_region": (["analyze_microgel_fp_kfold.py", "--fp-scores",
                         "results/region_and_family_checks/microgel_region/fingerprint_fold_scores.csv.gz",
                         "results/region_and_family_checks/microgel_region/fingerprint_pls_fold_scores.csv.gz"],
                        "results/region_and_family_checks/microgel_region/analysis"),
    "region_checks_all_models": (["analyze_region_checks_all_models.py"],
                                 "results/region_and_family_checks/all_models"),
    "region_and_family_checks": (["analyze_study5_kfold.py", "--refit-fold-scores",
                                  "results/region_and_family_checks/refit_bag3_fold_scores.csv.gz",
                                  "results/region_and_family_checks/refit_subject_grouped_fold_scores.csv.gz",
                                  "results/region_and_family_checks/refit_subsample_fold_scores.csv.gz",
                                  "results/region_and_family_checks/fold_scores_pooling.csv.gz",
                                  "results/region_and_family_checks/fold_scores_pooling_families.csv.gz"],
                                 "results/region_and_family_checks/analysis"),
    "tuned_models": (["analyze_prep_effects_kfold.py", "--results-root", "results/design_checks/tuned_models/none",
                      "--extra-cell-scores", "results/design_checks/tuned_models/fold_scores.csv.gz",
                      "--allow-incomplete", "--workers", "4"],
                     "results/design_checks/tuned_models/analysis"),
    "small_data": (["analyze_small_n_study.py"], "results/small_data/analysis"),
    "small_data_mechanism": (["tiny_mechanism_check.py"], "results/small_data/mechanism_check"),
    "native_effects": (["analyze_study1_native_effects.py"], "results/main_grid/native_effects"),
    "compute": (["collect_compute_used.py"], "results/compute"),
    "descriptor_selector": (["select_recipe_from_descriptors.py"], "results/descriptor_selector/v4_bacc"),
    "model_aware_selector": (["select_recipe_model_aware.py"], "results/descriptor_selector/model_aware_bacc"),
}
SLOW = {"tuned_models", "small_data", "small_data_mechanism", "native_effects", "descriptor_selector", "model_aware_selector"}
NEEDS_LIGHTGBM = {"descriptor_selector", "model_aware_selector"}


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
    if study in NEEDS_LIGHTGBM:
        pytest.importorskip("lightgbm")
    args, published = CASES[study]
    script, *rest = args
    env = {**os.environ, "MPLBACKEND": "Agg"}
    subprocess.run([sys.executable, str(ROOT / "scripts" / script), *rest, "--out-dir", str(tmp_path)],
                   cwd=ROOT, check=True, capture_output=True, env=env, timeout=1800)
    ref_dir = ROOT / published
    # cell_scores.csv is the analysis's parsed copy of its inputs, which are published compressed
    # as fold scores rather than a second time.
    written = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*.csv") if p.name != "cell_scores.csv")
    assert written, "the analysis wrote no CSV"
    for rel in written:
        assert (ref_dir / rel).exists(), f"{rel} is not published"
        assert_frames_match(pd.read_csv(tmp_path / rel), pd.read_csv(ref_dir / rel), str(rel))


@pytest.mark.parametrize("script,out_arg", [("write_study1_paper_tables.py", "--out-dir"),
                                            ("write_family_recipe_table.py", "family_recipes.tex"),
                                            ("write_param_sweep_table.py", "study2_best.tex"),
                                            ("write_dataset_overview_table.py", "datasets.tex"),
                                            ("write_tuned_hyperparameter_table.py", "tuned_hyperparameters.tex")])
def test_paper_tables_reproduce(script, out_arg, tmp_path, unchanged_tree):
    args = ["--out-dir", str(tmp_path)] if out_arg == "--out-dir" else ["--out", str(tmp_path / out_arg)]
    if script == "write_tuned_hyperparameter_table.py":
        args += ["--csv-dir", str(tmp_path)]
    subprocess.run([sys.executable, str(ROOT / "scripts" / script), *args], cwd=ROOT, check=True,
                   capture_output=True, timeout=600)
    written = sorted(tmp_path.glob("*.tex"))
    assert written
    for path in written:
        assert path.read_text() == (ROOT / "results/paper_tables" / path.name).read_text(), path.name
