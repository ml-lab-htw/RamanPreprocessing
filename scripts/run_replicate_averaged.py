#!/usr/bin/env python
"""Run RamanBench's experiment runner with replicate averaging (Study 3c, option B).

Averages every replicate group of a regression dataset into one row before the k-fold split
(2026-10-23 decision). The grouped splitter keeps each replicate group in one fold, so averaging
over the whole dataset is the same as averaging within each fold: no spectrum from another fold
ever enters an average. Groups come from ``raman_bench.splitting.infer_group_ids_from_targets``
applied to the dataset's FULL target matrix, the same rule and input RamanBench's own grouped
splitter uses.

Fixed 2026-10-24: the first version grouped by the modelled target alone. That key drops zeros, so
real replicates with a zero on that target stayed un-averaged, and different samples sharing one
target value were averaged together. Measured on the 37 Study 3c-i targets: up to 6,543 per-target
groups against 3,400 real ones, and 5.6-8.9% of rows in impure groups on 4 bioprocess_substrates
targets. With the full matrix, no group mixes label values or labelled with unlabelled rows. The
first averaged run (results/replicate_averaging/averaged/) used the old grouping and is kept as is.

RamanBench itself is not modified: this wraps ``load_dataframe`` and then runs its
``scripts/run_experiment.py`` unchanged. Pass the same arguments as ``run_experiment.py``.
Use a separate ``--results-dir`` so averaged results never mix with raw Study 1/5 results.

    python scripts/run_replicate_averaged.py --dataset ... --target-idx ... --model ... \\
        --results-dir results/replicate_averaging/data ...
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def average_replicate_groups(df: pd.DataFrame, target_matrix: np.ndarray) -> pd.DataFrame:
    """Average every replicate group of a regression dataframe into one row.

    The label is the last column (RamanBench's layout). ``target_matrix`` is the dataset's full
    target matrix, row-aligned with ``df``; rows are grouped by exact matches across it. A row with
    no group keeps its own spectrum. Averaged rows keep the group's common label (rows with a
    missing label are skipped in the mean; a group with no label at all is dropped later by the
    runner, like any unlabelled row).
    """
    from raman_bench.splitting import GROUP_COL, infer_group_ids_from_targets

    label_col = df.columns[-1]
    feature_cols = [c for c in df.columns if c not in (label_col, GROUP_COL)]
    targets = df[label_col].to_numpy(dtype=float)
    matrix = np.asarray(target_matrix, dtype=float)
    matrix = matrix[:, None] if matrix.ndim == 1 else matrix
    if len(matrix) != len(df):
        raise ValueError(f"target matrix has {len(matrix)} rows, dataframe {len(df)}")
    groups = infer_group_ids_from_targets(matrix)
    if groups is None:
        return df  # no replicate structure detected: nothing to average
    frame = df[feature_cols].copy()
    frame[label_col] = targets
    frame["_avg_group"] = np.asarray(groups)
    averaged = frame.groupby("_avg_group", sort=True).mean(numeric_only=True).reset_index(drop=True)
    # RamanBench infers groups from the full, un-averaged target matrix when no group column
    # exists, which no longer matches the averaged row count. Each averaged row is already one
    # replicate group, so give every row its own id explicitly (GROUP_COL sits before the label).
    averaged[GROUP_COL] = np.arange(len(averaged))
    return averaged[feature_cols + [GROUP_COL, label_col]]


def _patch_loader() -> None:
    import raman_bench.experiment_utils as eu

    original = eu.load_dataframe

    def load_dataframe_averaged(dataset_name, target_idx, **kwargs):
        dataset, df, sample_idx, problem_type = original(dataset_name, target_idx, **kwargs)
        if problem_type == "regression":
            df = average_replicate_groups(df, dataset.targets)
            sample_idx = None  # rows no longer map one-to-one onto the raw dataset
        return dataset, df, sample_idx, problem_type

    eu.load_dataframe = load_dataframe_averaged


def main() -> None:
    _patch_loader()
    runner = Path(__file__).resolve().parents[1].parent / "RamanBench" / "scripts" / "run_experiment.py"
    if not runner.exists():
        runner = Path(sys.argv[0]).resolve().parent / "run_experiment.py"
    sys.argv = [str(runner)] + sys.argv[1:]
    runpy.run_path(str(runner), run_name="__main__")


if __name__ == "__main__":
    main()
