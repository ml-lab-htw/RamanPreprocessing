"""Independence unit of the small-data ablation: the sample series.

Datasets that record the same samples (``configs/datasets/sample_series.json``; among the
small-data targets the two fuel instruments, ``fuel_benchtop`` and ``fuel_handheld``, with the same
22 gasoline samples) form one unit: the fixed recipes are chosen on the other units and the
bootstrap resamples units, not datasets, so a leave-one-out choice never keeps the other instrument's
copy of the samples in the pool.
Datasets outside every series are their own unit.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

SERIES = Path(__file__).resolve().parents[1] / "configs/datasets/sample_series.json"


def series_map(path: Path = SERIES) -> dict[str, str]:
    """Dataset -> series name, for the datasets in a series."""
    out: dict[str, str] = {}
    for name, members in json.loads(path.read_text())["series"].items():
        for d in members:
            assert d not in out, f"{d} is in two sample series"
            out[d] = name
    return out


def to_unit(datasets: pd.Series, path: Path = SERIES) -> pd.Series:
    """Each dataset's unit: its series name, else the dataset itself."""
    m = series_map(path)
    return datasets.map(lambda d: m.get(d, d))


def unit_meta(meta: pd.DataFrame, path: Path = SERIES) -> pd.DataFrame:
    """Dataset metadata (``dataset``, ``domain``, ``spectral_quality_proxy_db``) with one added row
    per series: the members' common domain and their mean quality proxy."""
    m = series_map(path)
    rows = []
    for name in sorted(set(m.values())):
        members = meta[meta["dataset"].map(m.get) == name]
        if members.empty:
            continue
        assert members["domain"].nunique() == 1, f"series {name} spans domains {sorted(members['domain'].unique())}"
        rows.append({"dataset": name, "domain": members["domain"].iloc[0],
                     "spectral_quality_proxy_db": float(members["spectral_quality_proxy_db"].mean())})
    return pd.concat([meta, pd.DataFrame(rows)], ignore_index=True)
