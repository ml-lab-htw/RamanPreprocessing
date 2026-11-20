"""The benchmark's 104 targets, their outer folds, and the paper's scores.

:func:`load_target` returns the spectra of a target exactly as the paper used them, with the fold of
every spectrum, so a model can be trained and tested on the paper's folds::

    import ramanprep

    t = ramanprep.load_target("sugar_mixtures_low_snr__0")
    for fold in range(3):
        train, test = t.folds != fold, t.folds == fold
        model.fit(t.X[train], t.y[train])
        ...

The spectra are loaded with RamanBench (from the Hugging Face mirror of the RamanBench datasets, cached
in ``cache_dir``). The fold table (:func:`paper_folds`) lists, per target, every spectrum the paper used
(``spectrum_id``: its row in ``raman_data``) and its outer test fold, taken from the paper's fits. The two
largest datasets, ``mlrod`` and ``wheat_lines``, were subsampled to 30,000 spectra, and the table lists
the sample.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from importlib import resources

import numpy as np
import pandas as pd

TASK_TYPES = ("regression", "classification")


def _path(name: str):
    return resources.files("ramanprep").joinpath("data", name)


@cache
def _targets() -> pd.DataFrame:
    with _path("targets.csv").open() as f:
        return pd.read_csv(f)


@cache
def _folds() -> pd.DataFrame:
    with _path("paper_folds.csv.gz").open("rb") as f:
        return pd.read_csv(f, compression="gzip")


@cache
def _scores() -> pd.DataFrame:
    with _path("paper_scores.csv.gz").open("rb") as f:
        return pd.read_csv(f, compression="gzip")


def targets(task_type: str | None = None) -> pd.DataFrame:
    """The benchmark targets: ``task`` (``<dataset>__<target index>``), ``dataset``, ``target_idx``,
    ``task_type``, ``n_spectra`` (spectra used) and ``domain``."""
    t = _targets().copy()
    if task_type is not None:
        if task_type not in TASK_TYPES:
            raise ValueError(f"task_type must be one of {TASK_TYPES}, got {task_type!r}")
        t = t[t["task_type"] == task_type].reset_index(drop=True)
    return t


def paper_folds(task: str | None = None) -> pd.DataFrame:
    """The outer folds: one row per spectrum used, ``task``, ``dataset``, ``target_idx``,
    ``problem_type``, ``spectrum_id`` and ``fold`` (0, 1 or 2, the spectrum's test fold)."""
    f = _folds()
    if task is None:
        return f.copy()
    _check_task(task)
    return f[f["task"] == task].reset_index(drop=True)


def paper_scores(task_type: str | None = None) -> pd.DataFrame:
    """The score of every configuration of the benchmark: ``model``, ``family``, ``recipe``, ``task``,
    ``task_type``, ``metric`` (``rmse`` or ``balanced_accuracy``) and ``score``, the mean of the three
    test folds."""
    s = _scores()
    return (s if task_type is None else s[s["task_type"] == task_type]).reset_index(drop=True)


def _check_task(task: str) -> None:
    if task not in set(_targets()["task"]):
        raise KeyError(f"{task!r} is not a benchmark target; see ramanprep.targets()")


@dataclass
class Target:
    """The spectra of one target as the paper used them.

    ``X``: spectra (rows, indexed by ``spectrum_id``) by Raman shift in cm^-1 (columns); ``y``: the
    target values or class labels; ``folds``: each spectrum's outer test fold (0, 1, 2).
    """

    task: str
    task_type: str
    X: pd.DataFrame
    y: pd.Series
    folds: np.ndarray

    def split(self, fold: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """``(X_train, X_test, y_train, y_test)`` of an outer fold."""
        test = self.folds == fold
        return self.X[~test], self.X[test], self.y[~test], self.y[test]


def load_target(task: str, *, cache_dir: str = ".cache_v1", use_mirror: bool = True) -> Target:
    """Load a target's spectra, restricted to the spectra the paper used, with their folds."""
    from raman_bench.benchmark import RamanBenchmark

    _check_task(task)
    meta = _targets().set_index("task").loc[task]
    bench = RamanBenchmark(dataset_names_classification=[], dataset_names_regression=[], cache_dir=cache_dir,
                           use_mirror=use_mirror)
    # RamanBench's own mirror-first loader of one dataset (as raman_bench.experiment_utils.load_dataframe uses it)
    dataset = bench._load_raman_dataset(meta["dataset"])
    if dataset is None:
        raise RuntimeError(f"could not load dataset {meta['dataset']!r}")
    df = dataset.to_dataframe(int(meta["target_idx"]))
    f = paper_folds(task)
    missing = ~f["spectrum_id"].isin(df.index)
    if missing.any():
        raise RuntimeError(f"{task}: {int(missing.sum())} spectra of the fold table are not in the loaded dataset")
    df = df.loc[f["spectrum_id"].to_numpy()]
    X = df.iloc[:, :-1].astype(float)
    X.columns = X.columns.astype(float)
    X.index.name = "spectrum_id"
    y = df.iloc[:, -1].rename(task)
    if X.isna().any().any() or y.isna().any():
        raise RuntimeError(f"{task}: missing values among the spectra the paper used")
    return Target(task=task, task_type=meta["task_type"], X=X, y=y, folds=f["fold"].to_numpy())
