#!/usr/bin/env python
"""Run RamanBench's experiment runner on cross-instrument averaged spectra (Study 3c-ii).

Design: ``configs/dataset_specific_ablation/cross_instrument_averaging_scaffold.json`` and
docs/studies.md (Study 3). The 8 Lange et al. (2025) ``bioprocess_analytes_*``
datasets measure the same mixtures on 8 spectrometers. A sample is identified across instruments
by its key, the tuple of its non-zero, non-NaN target values (the rule of
``raman_bench.splitting.infer_group_ids_from_targets``).

The jobspec names a virtual dataset instead of a real one; this wrapper builds it and then runs
RamanBench's ``scripts/run_experiment.py`` unchanged (same pattern as
``scripts/run_replicate_averaged.py``):

  xinstr_core_n1   44 samples on all 8 instruments: one row per (instrument, sample)   352 rows
  xinstr_core_n2   mean of 4 fixed canonical instrument pairs per sample                176 rows
  xinstr_core_n4   mean of 2 fixed canonical quads per sample                            88 rows
  xinstr_core_n8   mean of all 8 instruments per sample                                  44 rows
  xinstr_pair_n1   78 samples measured on exactly 2 instruments: one row per instrument 156 rows
  xinstr_pair_n2   mean of those 2 instruments per sample                                78 rows

Steps, identical for every arm, so arms differ only in how many instruments are averaged:
1. Each spectrum is interpolated linearly onto one common Raman-shift grid, the overlap of all 8
   axes at 2 cm^-1 steps.
2. Each instrument's spectra are divided by one scalar, the median L2 norm of that instrument's
   spectra of the core samples (the ones measured on all 8 instruments) on the grid. This removes
   the instrument gain (intensity scales differ by orders of magnitude) but keeps every
   within-instrument intensity difference. It uses no labels.
3. Replicate spectra of one sample on one instrument are averaged first (6 instruments have about
   5 replicates, kaiser and timegate 1), so every (instrument, sample) is one spectrum in every arm.
   Within-instrument averaging is Study 3c-i's mechanism; doing it in every arm keeps it out of the
   3c-ii contrast.
4. Arms then average across instruments as listed above.

Every row carries its sample id as RamanBench's group column, so the grouped 3-fold split keeps all
of a sample's rows in one fold. Group sizes are equal within an arm and the group ids are the same
across the core arms, so ``GroupKFold(shuffle=True, random_state=0)`` assigns each sample to the same
fold in every core arm (checked by ``--check-folds``).

    python scripts/run_cross_instrument_averaged.py --dataset xinstr_core_n2 --target-idx 0 \\
        --model PLS ... --results-dir results/cross_instrument_averaging/data
    python scripts/run_cross_instrument_averaged.py --check-folds   # writes nothing
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

INSTRUMENTS = ["anton_532", "anton_785", "kaiser", "metrohm", "mettler_toledo", "tec5",
               "timegate", "tornado"]  # canonical alphabetical order, fixed in the design
DATASET_PREFIX = "bioprocess_analytes_"
GRID_STEP = 2.0
CORE_GROUPS = {
    1: [[i] for i in INSTRUMENTS],
    2: [INSTRUMENTS[i:i + 2] for i in range(0, 8, 2)],
    4: [INSTRUMENTS[:4], INSTRUMENTS[4:]],
    8: [INSTRUMENTS],
}
ARMS = {f"xinstr_core_n{n}": ("core", n) for n in CORE_GROUPS} | {
    "xinstr_pair_n1": ("pair", 1), "xinstr_pair_n2": ("pair", 2)}


def sample_key(row: np.ndarray) -> tuple:
    row = np.asarray(row, dtype=np.float32)
    return tuple(row[(row != 0) & ~np.isnan(row)].tolist())


def common_grid(axes: list[np.ndarray], step: float = GRID_STEP) -> np.ndarray:
    lo = max(float(np.min(a)) for a in axes)
    hi = min(float(np.max(a)) for a in axes)
    return np.arange(np.ceil(lo / step) * step, np.floor(hi / step) * step + step / 2, step)


def instrument_means(axis: np.ndarray, spectra: np.ndarray, targets: np.ndarray,
                     grid: np.ndarray) -> dict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Key -> (mean spectrum on the grid, target row, L2 norms of its replicate spectra) for one
    instrument, before gain scaling (see :func:`scale_instruments`)."""
    order = np.argsort(axis)
    on_grid = np.vstack([np.interp(grid, axis[order], s[order]) for s in np.asarray(spectra, float)])
    by_key: dict[tuple, list[int]] = {}
    for i, row in enumerate(np.asarray(targets, float)):
        key = sample_key(row)
        if key:  # all-zero / all-NaN rows carry no sample identity
            by_key.setdefault(key, []).append(i)
    out = {}
    for key, idx in by_key.items():
        rows = np.asarray(targets, float)[idx]
        target = np.array([next((v for v in col if not np.isnan(v)), np.nan) for col in rows.T])
        out[key] = (on_grid[idx].mean(axis=0), target, np.linalg.norm(on_grid[idx], axis=1))
    return out


def scale_instruments(per_instrument: dict[str, dict]) -> dict[str, dict]:
    """Divide each instrument's spectra by one gain: the median L2 norm of its replicate spectra
    of the core samples (measured on every instrument). Using the same sample set for every
    instrument keeps the gain from depending on which other samples an instrument measured."""
    core = set.intersection(*(set(v) for v in per_instrument.values()))
    if not core:
        raise ValueError("no sample is measured on every instrument")
    out = {}
    for inst, means in per_instrument.items():
        gain = float(np.median(np.concatenate([means[k][2] for k in core])))
        out[inst] = {k: (spec / gain, target) for k, (spec, target, _) in means.items()}
    return out


def build_arm(arm: str, per_instrument: dict[str, dict], grid: np.ndarray
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """(X, target matrix, sample ids, row labels) of one virtual dataset."""
    tier, n = ARMS[arm]
    present = {k: [i for i in INSTRUMENTS if k in per_instrument[i]]
               for k in set().union(*per_instrument.values())}
    if tier == "core":
        keys = sorted(k for k, inst in present.items() if len(inst) == len(INSTRUMENTS))
        groups_for = lambda key: CORE_GROUPS[n]  # noqa: E731
    else:
        keys = sorted(k for k, inst in present.items() if len(inst) == 2)
        groups_for = (lambda key: [[i] for i in present[key]]) if n == 1 else (lambda key: [present[key]])
    X, T, sid, labels = [], [], [], []
    for s, key in enumerate(keys):
        for group in groups_for(key):
            X.append(np.mean([per_instrument[i][key][0] for i in group], axis=0))
            targets = np.array([per_instrument[i][key][1] for i in group])
            if not np.allclose(targets, targets[0], equal_nan=True):
                raise ValueError(f"sample {key} has different targets across {group}")
            T.append(targets[0])
            sid.append(s)
            labels.append("+".join(group))
    return np.array(X), np.array(T), np.array(sid), labels


def load_instruments(original_loader, cache_dir: str, use_mirror: bool, mirror_repo: str):
    raw = {}
    for inst in INSTRUMENTS:
        ds, _, _, _ = original_loader(DATASET_PREFIX + inst, 0, cache_dir=cache_dir,
                                      use_mirror=use_mirror, mirror_repo=mirror_repo)
        raw[inst] = (np.asarray(ds.raman_shifts, float), np.asarray(ds.spectra, float),
                     np.asarray(ds.targets, float), list(ds.target_names))
    names = {tuple(v[3]) for v in raw.values()}
    if len(names) != 1:
        raise ValueError(f"instruments disagree on target names: {names}")
    grid = common_grid([v[0] for v in raw.values()])
    per_instrument = scale_instruments(
        {i: instrument_means(a, s, t, grid) for i, (a, s, t, _) in raw.items()})
    return per_instrument, grid, list(names.pop())


def arm_dataframe(arm: str, target_idx: int, per_instrument: dict, grid: np.ndarray):
    from raman_bench.splitting import GROUP_COL

    X, T, sid, _ = build_arm(arm, per_instrument, grid)
    df = pd.DataFrame(X, columns=[float(g) for g in grid])
    df[GROUP_COL] = sid
    df["target"] = T[:, target_idx]
    return df, T


def _patch_loader() -> None:
    import raman_bench.experiment_utils as eu

    original = eu.load_dataframe

    def load_dataframe_cross_instrument(dataset_name, target_idx, **kwargs):
        if dataset_name not in ARMS:
            return original(dataset_name, target_idx, **kwargs)
        per_instrument, grid, target_names = load_instruments(
            original, kwargs.get("cache_dir", ".cache_v1"), kwargs.get("use_mirror", True),
            kwargs.get("mirror_repo", "HTW-KI-Werkstatt/RamanBench"))
        df, T = arm_dataframe(dataset_name, target_idx, per_instrument, grid)
        dataset = SimpleNamespace(targets=T, target_names=target_names, name=dataset_name)
        return dataset, df, None, "regression"

    eu.load_dataframe = load_dataframe_cross_instrument


def check_folds(cache_dir: str) -> None:
    """Print each arm's size and confirm the core arms put every sample in the same fold."""
    import raman_bench.experiment_utils as eu
    from sklearn.model_selection import GroupKFold

    per_instrument, grid, names = load_instruments(eu.load_dataframe, cache_dir, True,
                                                   "HTW-KI-Werkstatt/RamanBench")
    print(f"grid {grid[0]:.0f}-{grid[-1]:.0f} cm^-1, {len(grid)} points; targets {names}")
    folds = {}
    for arm in ARMS:
        X, T, sid, _ = build_arm(arm, per_instrument, grid)
        fold_of = {}
        for f, (_, test) in enumerate(GroupKFold(n_splits=3, shuffle=True, random_state=0)
                                       .split(X, T[:, 0], sid)):
            fold_of.update({int(s): f for s in sid[test]})
        folds[arm] = fold_of
        print(f"{arm}: {len(X)} rows, {len(set(sid))} samples, fold sizes "
              f"{np.bincount(list(fold_of.values())).tolist()}")
    ref = folds["xinstr_core_n1"]
    for arm in [a for a in ARMS if a.startswith("xinstr_core")]:
        print(f"{arm} same sample->fold map as core_n1: {folds[arm] == ref}")
    print(f"pair_n2 same map as pair_n1: {folds['xinstr_pair_n2'] == folds['xinstr_pair_n1']}")


def main() -> None:
    if "--check-folds" in sys.argv:
        check_folds(sys.argv[sys.argv.index("--check-folds") + 1]
                    if len(sys.argv) > sys.argv.index("--check-folds") + 1 else
                    os.environ.get("RAMAN_BENCH_CACHE", os.path.expanduser("~/.cache/raman_bench")))
        return
    _patch_loader()
    runner = Path(__file__).resolve().parents[1].parent / "RamanBench" / "scripts" / "run_experiment.py"
    if not runner.exists():
        runner = Path(sys.argv[0]).resolve().parent / "run_experiment.py"
    sys.argv = [str(runner)] + sys.argv[1:]
    runpy.run_path(str(runner), run_name="__main__")


if __name__ == "__main__":
    main()
