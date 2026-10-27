#!/usr/bin/env python
"""Extract Study 3c-i (replicate averaging) cell scores from the raw and averaged result trees.

Runs on HTW, where the pickles and RamanBench's dataset loader are; writes one small CSV that
``scripts/analyze_replicate_averaging.py`` reads locally. Read-only on both trees.

Why the pickles and not just ``metric_error``: the two arms score different units. The averaged
arm (``scripts/run_replicate_averaged.py``) scores one averaged spectrum per replicate group; the
raw arm scores every spectrum. The fold assignments differ too, because the averaged arm splits
averaged rows while the raw arm splits grouped spectra. So per cell (model, recipe, target), the 3
folds' out-of-fold test predictions are pooled, covering every row or group exactly once, and
three RMSEs are computed:

  rmse_raw_spectrum   raw arm, per spectrum (the usual Pipeline-B unit)
  rmse_raw_groupmean  raw arm, predictions averaged within each replicate group, scored per group:
                      the same unit and the same set of groups as the averaged arm
  rmse_averaged       averaged arm, per averaged spectrum (one row per group)

Groups are rebuilt exactly as the wrapper builds them: ``infer_group_ids_from_targets`` on the
dataset's full target matrix (``--grouping full_matrix``, the wrapper since its 2026-10-24 fix) or
on the modelled target alone (``--grouping target``, the first averaged run in
``results/replicate_averaging/averaged/``), computed over all rows (the wrapper averages before the
runner drops unlabelled rows), then restricted to the labelled rows. The raw arm's
``y_test_idx`` indexes the labelled rows positionally. Both facts were verified on 2026-10-24: the
stored ``y_test`` matches those positions, and the raw arm's group count equals the averaged arm's
row count with identical target values. The script re-checks both for every cell and records a
failure in ``err``.

    python scripts/extract_replicate_averaging_scores.py \\
        --raw-root results/replicate_averaging/raw/data \\
        --averaged-root results/replicate_averaging/averaged/data \\
        --out results/replicate_averaging/study3c_i_scores.csv --workers 4
"""
from __future__ import annotations

import argparse
import csv
import gzip
import os
import pickle
import re
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_kfold_fold_scores import _constant_prediction, _time_limit  # noqa: E402

_RUN_DIR_RE = re.compile(r"^(?P<framework>.+)_c\d+_BAG_L\d+__recipe_(?P<recipe>.+)$")
N_FOLDS = 3
COLUMNS = ["framework", "recipe", "key", "n_folds", "n_spectra", "n_groups",
           "n_groups_full_matrix", "n_rows_impure",
           "rmse_raw_spectrum", "rmse_raw_groupmean", "rmse_averaged",
           "rmse_raw_fold_mean", "rmse_averaged_fold_mean",
           "constant_raw", "constant_averaged", "n_bag_folds_raw", "n_bag_folds_averaged",
           "time_limit_raw", "time_limit_averaged", "err"]


def _cells(root: Path) -> dict[tuple[str, str, str], list[Path]]:
    """(framework, recipe, key) -> repeat-0 result files."""
    out: dict[tuple[str, str, str], list[Path]] = defaultdict(list)
    for run_dir in sorted(os.listdir(root)):
        m = _RUN_DIR_RE.match(run_dir)
        if not m:
            continue
        for key in sorted(os.listdir(root / run_dir)):
            for rf in sorted(os.listdir(root / run_dir / key)):
                path = root / run_dir / key / rf / "results.pkl"
                if rf.startswith("0_") and path.is_file():
                    out[(m.group("framework"), m.group("recipe"), key)].append(path)
    return out


def _pooled(paths: list[Path]) -> tuple[dict, list[dict]]:
    results = []
    for p in sorted(paths):
        with gzip.open(p, "rb") as f:
            results.append(pickle.load(f))
    sa = [r["simulation_artifacts"] for r in results]
    pooled = {
        "idx": np.concatenate([np.asarray(a["y_test_idx"]) for a in sa]),
        "y": np.concatenate([np.asarray(a["y_test"], dtype=float) for a in sa]),
        "pred": np.concatenate([np.asarray(next(iter(a["pred_proba_dict_test"].values())), dtype=float)
                                for a in sa]),
    }
    return pooled, results


def _rmse(pred: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - y) ** 2)))


def _meta(results: list[dict]) -> dict:
    bags = {len(((r.get("simulation_artifacts") or {}).get("bag_info") or {}).get("val_idx_per_child") or [])
            for r in results}
    limits = {_time_limit(r.get("method_metadata") or {}) for r in results}
    return {"constant": any(_constant_prediction(r) for r in results),
            "bags": "/".join(str(b) for b in sorted(bags)),
            "limit": "/".join(str(x) for x in sorted(limits, key=str)),
            "fold_mean": float(np.mean([float(r["metric_error"]) for r in results]))}


def _groups(key: str, cache_dir: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Labels, wrapper group ids and full-target-matrix group ids of the labelled rows, in the
    runner's row order.

    The wrapper groups by the modelled target alone; the 3c design (and RamanBench's own grouped
    splitter) groups by an exact match on the dataset's full target matrix. Measured 2026-10-24:
    per-target groups are often finer (zero-valued entries stay singletons, so real replicates go
    un-averaged) and, on 4 bioprocess_substrates targets, merge 5.6-8.9% of rows from different
    full-matrix groups. Both are returned so the analysis can report the averaging dose and
    purity per target."""
    import raman_bench.experiment_utils as eu
    from raman_bench.splitting import infer_group_ids_from_targets

    dataset, target = key.rsplit("__", 1)
    ds, df, _, _ = eu.load_dataframe(dataset, int(target), cache_dir=cache_dir, use_mirror=True)
    y_full = df[df.columns[-1]].to_numpy(dtype=float)
    groups = infer_group_ids_from_targets(y_full)
    g_target = np.arange(len(y_full)) if groups is None else np.asarray(groups)
    matrix = np.asarray(ds.targets, dtype=float)
    matrix = matrix[:, None] if matrix.ndim == 1 else matrix
    if len(matrix) != len(y_full):
        raise ValueError(f"target matrix has {len(matrix)} rows, dataframe {len(y_full)}")
    groups = infer_group_ids_from_targets(matrix)
    g_matrix = np.arange(len(y_full)) if groups is None else np.asarray(groups)
    keep = ~np.isnan(y_full)
    return y_full[keep], g_target[keep], g_matrix[keep]


def extract_key(args: tuple[str, dict, dict, str, str]) -> list[dict]:
    key, raw_cells, avg_cells, cache_dir, grouping = args
    try:
        y, g_target, g_matrix = _groups(key, cache_dir)
        g = g_matrix if grouping == "full_matrix" else g_target
        # Rows of groups (of the grouping in use) that merge more than one full-matrix group;
        # always 0 for full_matrix.
        purity = pd.DataFrame({"g": g, "gm": g_matrix})
        n_matrix_per_group = purity.groupby("g")["gm"].nunique()
        impure = n_matrix_per_group[n_matrix_per_group > 1].index
        key_info = {"n_groups_full_matrix": int(purity["gm"].nunique()),
                    "n_rows_impure": int(purity["g"].isin(impure).sum())}
    except Exception as exc:  # noqa: BLE001 -- recorded per cell
        return [{"framework": fw, "recipe": rc, "key": key, "err": f"groups: {exc!r}"[:160]}
                for (fw, rc) in raw_cells]
    rows = []
    for (fw, rc), raw_paths in sorted(raw_cells.items()):
        row = {"framework": fw, "recipe": rc, "key": key, **key_info}
        avg_paths = avg_cells.get((fw, rc), [])
        row["n_folds"] = min(len(raw_paths), len(avg_paths))
        if len(raw_paths) != N_FOLDS or len(avg_paths) != N_FOLDS:
            row["err"] = f"folds raw={len(raw_paths)} averaged={len(avg_paths)}"
            rows.append(row)
            continue
        try:
            raw, raw_res = _pooled(raw_paths)
            avg, avg_res = _pooled(avg_paths)
            errs = []
            if len(np.unique(raw["idx"])) != len(y) or len(raw["idx"]) != len(y):
                errs.append(f"raw covers {len(np.unique(raw['idx']))}/{len(y)} rows")
            if not np.allclose(y[raw["idx"]], raw["y"]):
                errs.append("raw y_test does not match labels at y_test_idx")
            per_group = (pd.DataFrame({"g": g[raw["idx"]], "y": raw["y"], "p": raw["pred"]})
                         .groupby("g").mean())
            if len(per_group) != len(avg["y"]):
                errs.append(f"groups {len(per_group)} != averaged rows {len(avg['y'])}")
            elif not np.allclose(np.sort(per_group["y"].to_numpy()), np.sort(avg["y"])):
                errs.append("group targets differ from averaged-arm targets")
            mr, ma = _meta(raw_res), _meta(avg_res)
            row.update({
                "n_spectra": len(raw["y"]), "n_groups": len(per_group),
                "rmse_raw_spectrum": _rmse(raw["pred"], raw["y"]),
                "rmse_raw_groupmean": _rmse(per_group["p"].to_numpy(), per_group["y"].to_numpy()),
                "rmse_averaged": _rmse(avg["pred"], avg["y"]),
                "rmse_raw_fold_mean": mr["fold_mean"], "rmse_averaged_fold_mean": ma["fold_mean"],
                "constant_raw": mr["constant"], "constant_averaged": ma["constant"],
                "n_bag_folds_raw": mr["bags"], "n_bag_folds_averaged": ma["bags"],
                "time_limit_raw": mr["limit"], "time_limit_averaged": ma["limit"],
                "err": "; ".join(errs) or None,
            })
        except Exception as exc:  # noqa: BLE001 -- recorded, analysis decides
            row["err"] = repr(exc)[:160]
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-root", required=True)
    ap.add_argument("--averaged-root", required=True)
    ap.add_argument("--cache-dir", default=os.environ.get("RAMAN_BENCH_CACHE", os.path.expanduser("~/.cache/raman_bench")),
                    help="RamanBench dataset cache (the one the 3c-i jobs used)")
    ap.add_argument("--grouping", choices=["full_matrix", "target"], default="full_matrix",
                    help="grouping the averaged arm used (see module docstring)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    raw, avg = _cells(Path(args.raw_root)), _cells(Path(args.averaged_root))
    by_key: dict[str, tuple[dict, dict]] = defaultdict(lambda: ({}, {}))
    for (fw, rc, key), paths in raw.items():
        by_key[key][0][(fw, rc)] = paths
    for (fw, rc, key), paths in avg.items():
        by_key[key][1][(fw, rc)] = paths
    only_avg = sorted(set(avg) - set(raw))
    print(f"{len(raw)} raw cells, {len(avg)} averaged cells, {len(by_key)} targets; "
          f"{len(only_avg)} averaged-only cells (ignored)", flush=True)
    tasks = [(key, cells[0], cells[1], args.cache_dir, args.grouping)
             for key, cells in sorted(by_key.items())]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out + ".partial"
    n = 0
    with Pool(args.workers) as pool, open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for rows in pool.imap_unordered(extract_key, tasks):
            for row in rows:
                w.writerow(row)
            n += len(rows)
            print(f"{n} cells", flush=True)
    os.replace(tmp, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
