#!/usr/bin/env python
"""Extract Study 3c-ii (cross-instrument averaging) cell scores from its result tree.

Runs on the cluster, where the pickles and the 8 ``bioprocess_analytes_*`` datasets are; writes one small
CSV that ``scripts/analyze_cross_instrument_averaging.py`` reads locally. Read-only on the tree.

The arms score different units (``xinstr_core_n1`` has 8 rows per sample, ``xinstr_core_n8`` one),
so per cell (model, recipe, arm, target) the 3 folds' out-of-fold test predictions are pooled and
scored three ways (design: docs/studies.md (Study 3), analysis plan):

  rmse_rows        per row, the arm's own unit
  rmse_sample      predictions averaged per sample, scored per sample: the same unit and the same
                   44 (or 78) samples in every arm of a tier
  rmse_predavg_N   N = 1 arms only: predictions averaged within each canonical N-group of
                   instruments (``CORE_GROUPS[N]``; for the pair tier, the sample's 2 instruments),
                   scored per group. Averaging predictions instead of spectra at the same dose.

Row identity (sample id, instrument group) comes from rebuilding the arm exactly as
``scripts/run_cross_instrument_averaged.py`` builds it. The arm loader returns the frame unfiltered
and every arm target is labelled, so ``y_test_idx`` indexes the arm's rows directly. The script
re-checks per cell that the pooled folds cover every row once and that the stored ``y_test``
matches the rebuilt target at ``y_test_idx``, and records a failure in ``err``. ``fold_map`` (the
fold of each sample, in sample-id order) lets the analysis confirm that the arms of a tier are
compared on the same test samples.

    python scripts/extract_cross_instrument_scores.py \\
        --root results/cross_instrument_averaging/data \\
        --out results/cross_instrument_averaging/study3c_ii_scores.csv --workers 4
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_cross_instrument_averaged as xi  # noqa: E402
from extract_replicate_averaging_scores import _meta, _pooled, _rmse  # noqa: E402

_RUN_DIR_RE = re.compile(r"^(?P<framework>.+)_c\d+_BAG_L\d+__recipe_(?P<recipe>.+)$")
N_FOLDS = 3
PREDAVG_N = (2, 4, 8)
COLUMNS = (["framework", "recipe", "arm", "tier", "n_instruments", "target_idx", "n_folds",
            "n_rows", "n_samples", "rmse_rows", "rmse_sample"]
           + [f"rmse_predavg_{n}" for n in PREDAVG_N]
           + ["rmse_fold_mean", "constant", "n_bag_folds", "time_limit", "fold_map", "err"])

_ARMS: dict[str, tuple[np.ndarray, np.ndarray, list[str]]] = {}  # arm -> (T, sid, labels)


def _cells(root: Path) -> dict[tuple[str, str, str], list[Path]]:
    """(framework, recipe, '<arm>__<target_idx>') -> repeat-0 result files."""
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


def _group_of(labels: list[str], n: int, pair_tier: bool, sid: np.ndarray) -> np.ndarray | None:
    """Per N = 1 row, the id of the N-group of instruments it averages into (None if N does not
    apply to the tier)."""
    if pair_tier:
        return sid if n == 2 else None
    member = {inst: g for g, group in enumerate(xi.CORE_GROUPS[n]) for inst in group}
    return np.array([s * 100 + member[lab] for s, lab in zip(sid, labels)])


def score_cell(args: tuple[str, str, str, list[Path]]) -> dict:
    fw, rc, key, paths = args
    arm, target = key.rsplit("__", 1)
    tier, n = xi.ARMS[arm]
    row = {"framework": fw, "recipe": rc, "arm": arm, "tier": tier, "n_instruments": n,
           "target_idx": int(target), "n_folds": len(paths)}
    if len(paths) != N_FOLDS:
        row["err"] = f"folds {len(paths)}"
        return row
    try:
        T, sid, labels = _ARMS[arm]
        y_all = T[:, int(target)]
        pooled, results = _pooled(paths)
        idx, pred = pooled["idx"].astype(int), pooled["pred"]
        errs = []
        if len(idx) != len(y_all) or len(np.unique(idx)) != len(y_all):
            errs.append(f"covers {len(np.unique(idx))}/{len(y_all)} rows")
        if not np.allclose(y_all[idx], pooled["y"]):
            errs.append("y_test does not match the rebuilt target at y_test_idx")
        frame = pd.DataFrame({"sid": sid[idx], "y": pooled["y"], "p": pred})
        per_sample = frame.groupby("sid")[["y", "p"]].mean()
        fold_of = np.full(sid.max() + 1, -1)
        start = 0
        for f, r in enumerate(results):
            size = len(r["simulation_artifacts"]["y_test_idx"])
            fold_of[sid[idx[start:start + size]]] = f
            start += size
        row.update({
            "n_rows": len(idx), "n_samples": len(per_sample),
            "rmse_rows": _rmse(pred, pooled["y"]),
            "rmse_sample": _rmse(per_sample["p"].to_numpy(), per_sample["y"].to_numpy()),
            "fold_map": "".join(str(f) for f in fold_of),
        })
        if n == 1:
            lab = [labels[i] for i in idx]
            for m in PREDAVG_N:
                g = _group_of(lab, m, tier == "pair", sid[idx])
                if g is not None:
                    per_group = frame.assign(g=g).groupby("g")[["y", "p"]].mean()
                    row[f"rmse_predavg_{m}"] = _rmse(per_group["p"].to_numpy(), per_group["y"].to_numpy())
        meta = _meta(results)
        row.update({"rmse_fold_mean": meta["fold_mean"], "constant": meta["constant"],
                    "n_bag_folds": meta["bags"], "time_limit": meta["limit"],
                    "err": "; ".join(errs) or None})
    except Exception as exc:  # noqa: BLE001 -- recorded, analysis decides
        row["err"] = repr(exc)[:160]
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--cache-dir", default=os.environ.get("RAMAN_BENCH_CACHE", os.path.expanduser("~/.cache/raman_bench")),
                    help="RamanBench dataset cache (the one the 3c-ii jobs used)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    import raman_bench.experiment_utils as eu

    per_instrument, grid, names = xi.load_instruments(eu.load_dataframe, args.cache_dir, True,
                                                      "HTW-KI-Werkstatt/RamanBench")
    for arm in xi.ARMS:
        _, T, sid, labels = xi.build_arm(arm, per_instrument, grid)
        _ARMS[arm] = (T, sid, labels)  # inherited by the forked workers
    print(f"targets {names}; arms " + ", ".join(f"{a} {len(v[1])} rows" for a, v in _ARMS.items()),
          flush=True)

    cells = _cells(Path(args.root))
    print(f"{len(cells)} cells", flush=True)
    tasks = [(fw, rc, key, paths) for (fw, rc, key), paths in sorted(cells.items())]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out + ".partial"
    with Pool(args.workers) as pool, open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for i, row in enumerate(pool.imap_unordered(score_cell, tasks, chunksize=16), 1):
            w.writerow(row)
            if i % 500 == 0:
                print(f"{i} cells", flush=True)
    os.replace(tmp, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
