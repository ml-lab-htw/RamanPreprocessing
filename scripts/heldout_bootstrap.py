#!/usr/bin/env python
r"""Held-out check of a model's best recipe with a dataset-clustered bootstrap interval.

The held-out check (``analyze_prep_effects_kfold._heldout_fixed_best``) splits the dataset families
of a task type at random into halves, chooses the model's best recipe on one half by the median rule
(``recipe_rule.median_rule``) and records its median change against ``none`` over the targets of the
other half; the point estimate is the median of that held-out median over 200 splits. The 2.5th-97.5th
percentiles across the splits would describe split-to-split spread but no sampling uncertainty, so the
interval is a dataset-clustered bootstrap like every other interval of the paper: each
resample draws the datasets with replacement, keeps whole families on one side of a split, reruns
the 200 splits on the families it drew (a dataset drawn k times weighs k times in every median), and
the 2.5th and 97.5th percentiles of the resampled point estimates form the interval.

The resample-free point estimate reproduces the existing per-split medians of
``heldout_fixed_best_family_splits.csv`` exactly (checked in ``main``).

    python scripts/heldout_bootstrap.py --analysis-dir results/main_grid/analysis

Output: ``<analysis-dir>/heldout_bootstrap.csv`` (one row per task type and model).
"""
from __future__ import annotations

import argparse
import binascii
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from select_recipe_from_descriptors import _family  # noqa: E402
from sweep_best_median import weighted_median  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
NONE = "none"
STRATA = {"classification": True, "regression": False}   # task -> higher is better
SEED_BASE = {"classification": 20261019 + 1000, "regression": 20261019 + 2000}


def effects(cells: pd.DataFrame, higher_better: bool) -> dict:
    """Per model: (targets x recipes) internal effects against ``none`` (negative = better; log RMSE
    ratio or minus the balanced-accuracy difference), the recipe names (alphabetical, ``none``
    included with effect 0) and each target's dataset."""
    out = {}
    for model, sub in cells.groupby("model"):
        w = sub.pivot_table(index=["dataset", "key"], columns="recipe", values="score")
        ref = w[NONE]
        E = -(w.sub(ref, axis=0)) if higher_better else np.log(w.div(ref, axis=0))
        E = E[sorted(E.columns)]
        out[model] = (E.to_numpy(dtype=float), list(E.columns), E.index.get_level_values("dataset").to_numpy())
    return out


def nan_weighted_median(x: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Weighted median per row of ``W`` over the non-NaN entries of ``x``; NaN where no weight is left."""
    ok = ~np.isnan(x)
    Wm = W * ok
    res = np.full(W.shape[0], np.nan)
    has = Wm.sum(axis=1) > 0
    if has.any():
        res[has] = weighted_median(np.where(ok, x, 0.0), Wm[has])
    return res


def choose(E: np.ndarray, recipes: list[str], W: np.ndarray) -> np.ndarray:
    """Median rule per row of the weight matrix ``W`` (splits x targets): the recipe with the lowest
    weighted median effect, ``none`` at 0; an exact tie goes to ``none``, else to the alphabetically
    first recipe (``recipes`` is sorted). Returns recipe indices."""
    med = np.column_stack([np.zeros(W.shape[0]) if r == NONE else nan_weighted_median(E[:, j], W)
                           for j, r in enumerate(recipes)])
    med = np.where(np.isnan(med), np.inf, med)
    tied = med == med.min(axis=1, keepdims=True)
    i_none = recipes.index(NONE)
    return np.where(tied[:, i_none], i_none, tied.argmax(axis=1))


def heldout(E: np.ndarray, recipes: list[str], W_sel: np.ndarray, W_eval: np.ndarray) -> np.ndarray:
    """Held-out median effect per split: recipe chosen on the selection weights, its weighted median
    over the evaluation weights (``none`` = 0)."""
    pick = choose(E, recipes, W_sel)
    out = np.full(len(pick), np.nan)
    for j in np.unique(pick):
        rows = pick == j
        out[rows] = 0.0 if recipes[j] == NONE else nan_weighted_median(E[:, j], W_eval[rows])
    return out


def split_weights(counts: np.ndarray, unit_of_ds: np.ndarray, n_units: int, rng, n_splits: int):
    """Selection and evaluation weights per dataset (splits x datasets) for random halves of the
    families present in the resample (dataset multiplicities ``counts``), as in ``_heldout_fixed_best``."""
    present = np.unique(unit_of_ds[counts > 0]) if counts is not None else np.arange(n_units)
    m = len(present)
    sel = np.zeros((n_splits, len(unit_of_ds)), dtype=bool)
    for s in range(n_splits):
        first = present[rng.permutation(m)[: m // 2]]
        sel[s] = np.isin(unit_of_ds, first)
    c = np.ones(len(unit_of_ds)) if counts is None else counts.astype(float)
    return sel * c, (~sel) * c


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis-dir", type=Path, default=REPO_ROOT / "results/main_grid/analysis")
    ap.add_argument("--splits", type=int, default=200)
    ap.add_argument("--n-bootstrap", type=int, default=2000)
    args = ap.parse_args()

    cells = pd.read_csv(args.analysis_dir / "within_cell_ranks.csv")
    old = pd.read_csv(args.analysis_dir / "heldout_fixed_best_family_splits.csv")
    rows, t0 = [], time.time()
    for task, higher_better in STRATA.items():
        c = cells[cells["task_type"] == task]
        eff = effects(c, higher_better)
        datasets = np.array(sorted(c["dataset"].unique()))
        units = np.array(sorted({_family(d) for d in datasets}))
        unit_of_ds = np.array([np.searchsorted(units, _family(d)) for d in datasets])
        ds_idx = {d: i for i, d in enumerate(datasets)}
        tgt_ds = {m: np.array([ds_idx[d] for d in v[2]]) for m, v in eff.items()}

        # point estimate: the original split sequence (seed and permutation of all families)
        rng = np.random.default_rng(SEED_BASE[task] + 850)
        perms = [rng.permutation(len(units)) for _ in range(args.splits)]
        sel = np.array([np.isin(unit_of_ds, units.searchsorted(units[p[: len(units) // 2]])) for p in perms])
        Ws, We = sel.astype(float), (~sel).astype(float)
        point = {}
        for m, (E, recipes, _) in eff.items():
            h = heldout(E, recipes, Ws[:, tgt_ds[m]], We[:, tgt_ds[m]])
            ref = old[(old.task_type == task) & (old.model == m)].sort_values("split")["heldout_native_median"].to_numpy()
            assert np.allclose(h, ref, equal_nan=True), f"{task} {m}: per-split held-out medians not reproduced"
            point[m] = float(np.nanmedian(h))
        print(f"[{task}] point estimates reproduce the per-split medians of {len(point)} models", flush=True)

        # dataset-clustered bootstrap, the 200 splits rerun in every resample
        rng = np.random.default_rng(binascii.crc32(f"{task}|heldout|bootstrap".encode()))
        draws = {m: [] for m in eff}
        n_d = len(datasets)
        for b in range(args.n_bootstrap):
            counts = np.bincount(rng.integers(0, n_d, n_d), minlength=n_d)
            if len(np.unique(unit_of_ds[counts > 0])) < 2:
                continue
            Ws, We = split_weights(counts, unit_of_ds, len(units), rng, args.splits)
            for m, (E, recipes, _) in eff.items():
                draws[m].append(np.nanmedian(heldout(E, recipes, Ws[:, tgt_ds[m]], We[:, tgt_ds[m]])))
            if (b + 1) % 200 == 0:
                el = time.time() - t0
                print(f"[{task}] {b + 1}/{args.n_bootstrap} resamples, {el:.0f} s", flush=True)
        for m in eff:
            d = np.array(draws[m])
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            rows.append({"task_type": task, "model": m, "heldout_median": point[m], "ci_lo": float(lo), "ci_hi": float(hi),
                         "n_boot": int(np.isfinite(d).sum()), "n_splits": args.splits,
                         "n_datasets": n_d, "n_families": len(units)})
    out = pd.DataFrame(rows)
    path = args.analysis_dir / "heldout_bootstrap.csv"
    out.to_csv(path, index=False)
    for task, g in out.groupby("task_type"):
        gain = g["ci_hi"] < 0   # internal scale: negative = better
        print(f"done [{task}] held-out gain in {int((g.heldout_median < 0).sum())} of {len(g)} models, interval "
              f"excludes zero for {int(gain.sum())}: {sorted(g.loc[gain, 'model'])}", flush=True)
    print(f"-> {path}", flush=True)


if __name__ == "__main__":
    main()
