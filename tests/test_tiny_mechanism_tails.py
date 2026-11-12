"""Small-data tail, composition and TFM-gap helpers of scripts/tiny_mechanism_check.py."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from tiny_mechanism_check import tail_rows, tfm_gap_rows  # noqa: E402


def _pairs() -> pd.DataFrame:
    # four datasets, one target each, two models; log ratios against none
    rows = []
    for i, d in enumerate("abcd"):
        for m in ("PLS", "RF"):
            rows.append(dict(dataset=d, key=f"{d}__0", model=m,
                             family=np.log(1.6) if (d == "a") else np.log(0.9),  # a: +60% for both models
                             nested=np.log(1.3) if (d, m) == ("b", "PLS") else np.log(0.8)))
    return pd.DataFrame(rows)


def test_tail_shares_and_worst_target():
    t = pd.DataFrame(tail_rows(_pairs(), "x", ["family", "nested"], n_boot=50)).set_index(["threshold_pct", "rule"])
    assert t.loc[(50, "family"), "share_pct"] == 25.0  # 2 of 8 pairs above +50%
    assert t.loc[(50, "nested"), "share_pct"] == 0.0
    assert t.loc[(25, "nested"), "share_pct"] == 12.5  # the +30% pair
    assert t.loc[(50, "family"), "minus_nested_pp"] == 25.0
    assert np.isclose(t.loc[(50, "family"), "worst_target_pct"], 60.0)


def test_tfm_gap_sign_and_split():
    rows = []
    for d, pls, tfm in (("acid1", 2.0, 1.0), ("acid2", 2.0, 1.0), ("x", 1.0, 2.0)):
        rows.append(dict(key=f"{d}__0", dataset=d, model="PLS", selected_score=pls, none_score=pls * 1.1))
        for m in ("KUMO-TABULAR", "TABPFN-V3.5", "TABICLV2", "RAMANPFN"):
            rows.append(dict(key=f"{d}__0", dataset=d, model=m, selected_score=tfm, none_score=tfm))
    g = pd.DataFrame(tfm_gap_rows(pd.DataFrame(rows), {"acid1", "acid2"}, n_boot=20))
    k = g[g.tfm == "KUMO-TABULAR"].set_index("part")
    assert k.loc["all", "pls_better"] == 1 and k.loc["all", "n_targets"] == 3
    assert np.isclose(k.loc["acid titrations", "median_pls_over_tfm_pct"], 100.0)  # PLS RMSE twice the TFM's
    assert np.isclose(k.loc["other", "median_pls_over_tfm_pct"], -50.0)
