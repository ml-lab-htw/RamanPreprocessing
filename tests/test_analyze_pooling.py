"""scripts/analyze_pooling.py: each contrast is the paired difference of two recipes on the internal
scale (log RMSE; minus balanced accuracy), so a recipe that improves on its partner comes out
negative, and the time ratios divide the two recipes' training times."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_pooling as ap  # noqa: E402

SCORES = {"regression": {"none": 1.0, "avgpool": 0.9, "bc_snv": 0.8, "bc_snv_avgpool": 0.6, "decimate": 1.2},
          "classification": {"none": 0.70, "avgpool": 0.75, "bc_snv": 0.80, "bc_snv_avgpool": 0.78,
                             "decimate": 0.75}}
TIMES = {"none": 10.0, "avgpool": 5.0, "bc_snv": 20.0, "bc_snv_avgpool": 4.0, "decimate": 4.0}


def _cfg():
    ds = {"regression": "acetic_acid_species", "classification": "alzheimer"}
    return pd.DataFrame([{"task_type": t, "metric": "x", "dataset": ds[t], "key": f"{ds[t]}__0", "model": "PLS",
                          "recipe": r, "score": s, "t_train": TIMES[r]}
                         for t, rs in SCORES.items() for r, s in rs.items()])


def test_contrasts_and_time_ratios():
    p = ap.pairs(_cfg()).set_index("task_type")
    reg, cls = p.loc["regression"], p.loc["classification"]
    assert np.isclose(reg["pool_alone"], np.log(0.9))
    assert np.isclose(reg["pool_after_bc_snv"], np.log(0.6 / 0.8))
    assert np.isclose(reg["decimate_vs_pool"], np.log(1.2 / 0.9))
    assert np.isclose(cls["pool_alone"], -(0.75 - 0.70))
    assert np.isclose(cls["pool_after_bc_snv"], -(0.78 - 0.80))
    assert np.isclose(cls["decimate_vs_pool"], 0.0)
    assert np.isclose(reg["t_pool_after_bc_snv"], 0.2) and np.isclose(reg["t_decimate_vs_pool"], 0.8)
    assert reg["family"] == "Chemometric" and reg["spacing"] > 0
