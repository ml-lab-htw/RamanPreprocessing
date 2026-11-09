#!/usr/bin/env python
r"""The descriptor selectors' label-using descriptors per outer fold, from that fold's training rows only.

The v3/v4 descriptor files compute every descriptor once
per target on all of its spectra, so the label-using ones (the preprocessing probes ``sup_*``,
pymfe's ``general``/``statistical``/``info-theory`` groups of v3 and the ``mfe2_*`` groups of v4)
also saw the labels of the outer fold on which a selector's recipe is later scored. This script
recomputes exactly those descriptors for every (target, outer fold) on the fold's training rows,
with the probes' inner 3-fold CV grouped like the benchmark's folds (replicate groups in
regression, subject ids on the subject-structured datasets). The label-free descriptors stay per
target (``select_recipe_model_aware.py --fold-descriptors``).

The outer folds are read back from the main grid's own fits (``simulation_artifacts``:
``y_test_idx`` and ``y_val_idx`` are positions in the task frame that ``run_experiment.py``
builds with ``load_dataframe`` and ``prepare_task_dataframe``), so they are the analysed folds,
not a reconstruction; the stored ``y_test`` must match the rebuilt frame's labels or the target
fails.

Needs the fitted ``results.pkl`` files (not published) and the ``experiments`` and ``selector``
extras; the output is published as ``results/descriptor_selector/fold_descriptors.csv``:

    python scripts/compute_fold_descriptors.py --cell-scores results/main_grid/fold_scores.csv.gz \
        --fold-roots <fit trees, searched in order> [--fold-sizes <csv>] --out <csv> --workers 8
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import gzip
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import compute_meta_features as v3  # noqa: E402
import compute_meta_features_v4 as v4  # noqa: E402

FOLD_FIT = "PLS_c1_BAG_L1__recipe_none"   # fitted on every main-grid target
SUBSAMPLED = {"mlrod": 30000, "wheat_lines": 30000, "bacteria_identification": 30000}
V3_MAX_SAMPLES, V3_SEED, V3_BINS = 2000, 0, 5   # compute_meta_features.py defaults
V4_MAX_SAMPLES = 2000                            # compute_meta_features_v4._dataset_rows


def _load(path: Path) -> dict:
    with open(path, "rb") as f:
        gz = f.read(2) == b"\x1f\x8b"
    with (gzip.open(path, "rb") if gz else open(path, "rb")) as f:
        return pickle.load(f)["simulation_artifacts"]


def fold_positions(key: str, roots: list[Path]) -> tuple[Path | None, list[dict] | None]:
    """Test/train positions and test labels of repeat 0's three folds, from the first root that
    has all three fits of ``key``; (None, None) if none has."""
    for root in roots:
        paths = [root / FOLD_FIT / key / f"0_{f}" / "results.pkl" for f in range(3)]
        if all(p.exists() for p in paths):
            out = []
            for p in paths:
                sa = _load(p)
                y_test = np.asarray(sa["y_test"])
                labels = sa.get("ordered_class_labels")
                if labels is not None and np.issubdtype(y_test.dtype, np.integer):
                    y_test = np.asarray(labels)[y_test]   # AutoGluon stores encoded classes
                out.append(dict(test=np.asarray(sa["y_test_idx"]), train=np.asarray(sa["y_val_idx"]),
                                y_test=y_test))
            return root, out
    return None, None


def rebuilt_folds(df: pd.DataFrame, problem_type: str, sizes: pd.DataFrame) -> list[dict]:
    """Repeat 0's folds rebuilt with RamanBench's seeded splitter (repeat-0 folds do not depend
    on n_repeats), for targets whose fits are not available locally; each fold's test and training
    sizes must match those recorded with the fits (``--fold-sizes``)."""
    from raman_bench.splitting import GROUP_COL, _repeated_kfold_splits

    splits = _repeated_kfold_splits(df, label_col=df.columns[-1], problem_type=problem_type, n_repeats=1,
                                    n_splits=3, group_col=GROUP_COL if GROUP_COL in df.columns else None)
    out = [dict(train=np.asarray(tr), test=np.asarray(te), y_test=df.iloc[np.asarray(te), -1].to_numpy())
           for tr, te in splits]
    got = [(len(f["test"]), len(f["train"])) for f in out]
    want = list(sizes.sort_values("fold")[["n_test", "n_val"]].itertuples(index=False, name=None))
    assert got == want, f"rebuilt fold sizes {got} != fitted {want}"
    return out


def task_frame(dataset: str, target_idx: int, use_mirror: bool) -> tuple[pd.DataFrame, str]:
    from raman_bench.experiment_utils import load_dataframe, prepare_task_dataframe

    ds, df, sample_idx, problem_type = load_dataframe(
        dataset, target_idx, max_train_samples=SUBSAMPLED.get(dataset), use_mirror=use_mirror,
        cache_dir=os.environ.get("RB_CACHE_DIR", ".cache_v1"))
    df = prepare_task_dataframe(dataset_name=dataset, target_idx=target_idx, df=df,
                                raw_targets=ds.targets, problem_type=problem_type,
                                sample_idx=sample_idx, min_samples_per_class=9)
    return df, problem_type


def _aligned(df: pd.DataFrame, folds: list[dict]) -> bool:
    if sum(len(f["test"]) for f in folds) != len(df) or any(len(f["test"]) + len(f["train"]) != len(df)
                                                          for f in folds):
        return False
    y = df.iloc[:, -1].to_numpy()
    for f in folds:
        a, b = y[f["test"]], f["y_test"]
        same = (np.allclose(a.astype(float), b.astype(float)) if np.issubdtype(np.asarray(a).dtype, np.number)
                and np.issubdtype(b.dtype, np.number) else (a.astype(str) == b.astype(str)).all())
        if not same:
            return False
    return True


def target_rows(key: str, dataset: str, target_idx: int, task_type: str, roots: list[Path],
                sizes: pd.DataFrame | None) -> list[dict]:
    from raman_bench.splitting import GROUP_COL

    t0 = time.time()
    root, folds = fold_positions(key, roots)
    df, problem_type = task_frame(dataset, target_idx, use_mirror=True)
    mirror = True
    if folds is None:
        assert sizes is not None and key in set(sizes["key"]), f"{key}: no stored folds and no --fold-sizes"
        folds, root = rebuilt_folds(df, problem_type, sizes[sizes["key"] == key]), "rebuilt"
    if not _aligned(df, folds):  # the subject-grouped refits read the original sources
        df, problem_type = task_frame(dataset, target_idx, use_mirror=False)
        mirror = False
    assert _aligned(df, folds), f"{key}: rebuilt task frame does not match the stored folds ({root})"
    assert (problem_type == "regression") == (task_type == "regression"), key
    regression = task_type == "regression"
    groups_all = df[GROUP_COL].to_numpy() if GROUP_COL in df.columns else None
    X_all = df.drop(columns=[c for c in [GROUP_COL] if c in df.columns]).iloc[:, :-1].to_numpy(dtype=float)
    y_all = df.iloc[:, -1].to_numpy()
    rows = []
    for f, fold in enumerate(folds):
        X, y = X_all[fold["train"]], y_all[fold["train"]]
        g = None if groups_all is None else groups_all[fold["train"]]
        feat = {}
        # v3 pymfe (general, statistical, info-theory) as compute_meta_features._dataset_rows
        i3 = (np.sort(np.random.RandomState(V3_SEED).permutation(len(X))[:V3_MAX_SAMPLES])
              if len(X) > V3_MAX_SAMPLES else np.arange(len(X)))
        y3 = y[i3]
        if regression:
            y3 = pd.qcut(pd.Series(y3.astype(float)), q=V3_BINS, labels=False, duplicates="drop").to_numpy()
        feat.update(v3._pymfe_features(X[i3], y3))
        # v4 mfe2 and probes as compute_meta_features_v4._dataset_rows, probes grouped
        i4 = v4._subsample(len(X), V4_MAX_SAMPLES)
        X4, y4 = X[i4], y[i4]
        g4 = None if g is None else g[i4]
        y_cls = (pd.qcut(pd.Series(y4.astype(float)), q=5, labels=False, duplicates="drop").to_numpy()
                 if regression else pd.factorize(y4)[0])
        feat.update(v4._mfe2_features(X4, y_cls))
        feat.update(v4._probe_features(X4, y4.astype(float) if regression else y_cls, regression, groups=g4))
        rows.append(dict(key=key, fold=f, n_train=len(X), grouped=g is not None, mirror=mirror,
                         fold_root=str(root), **feat))
    print(f"[{key}] {len(rows)} folds, {len(rows[0])} columns, {time.time() - t0:.0f}s", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell-scores", required=True)
    ap.add_argument("--fold-roots", nargs="+", required=True, help="Searched in order per target")
    ap.add_argument("--keys", nargs="*", default=None, help="Only these targets (smoke test)")
    ap.add_argument("--fold-sizes", default=None,
                    help="CSV key, fold, n_test, n_val of fits not available locally (PLS/none rows of a "
                         "prediction-metrics extract); their folds are rebuilt and checked against it")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    c = pd.read_csv(args.cell_scores, usecols=["key", "dataset", "target_idx", "task_type"]).drop_duplicates("key")
    if args.keys:
        c = c[c["key"].isin(args.keys)]
    todo = list(c.itertuples(index=False))
    sizes = pd.read_csv(args.fold_sizes) if args.fold_sizes else None
    print(f"{len(todo)} targets x 3 folds, {args.workers} workers", flush=True)
    t0 = time.time()
    res = Parallel(n_jobs=args.workers, verbose=5)(
        delayed(target_rows)(r.key, r.dataset, int(r.target_idx), r.task_type, [Path(p) for p in args.fold_roots],
                             sizes)
        for r in todo)
    out = pd.DataFrame([row for rows in res for row in rows])
    out.to_csv(args.out, index=False)
    print(f"done: {out['key'].nunique()} targets, {len(out)} (target, fold) rows, "
          f"{out.shape[1]} columns, {(time.time() - t0) / 60:.1f} min -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
