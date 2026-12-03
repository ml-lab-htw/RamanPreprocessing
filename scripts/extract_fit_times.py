#!/usr/bin/env python
"""Scan Pipeline-B result trees for each fit's training and inference time (compute accounting).

Runs on the cluster, where the complete trees are; writes one CSV per call that
the compute summaries are built from. Read-only on the trees.

The per-study fold-score CSVs (``extract_kfold_fold_scores.py``) keep ``time_train_s`` only; this
scan adds ``time_infer_s`` (both top-level keys of every ``results.pkl``; for bagged models they
cover all bag folds) and records every fit present, so the collector can assign fits to studies
by jobspec. It also records the training and test rows (``n_train``: AutoGluon's
``num_samples``; ``n_test``: stored test labels), the CPU budget (``usable_cpus``) and whether the fit
initialized CUDA (``cuda``), for time per 1,000 spectra and a device check; older pickles leave them empty.

    python scripts/extract_fit_times.py --root results/kfold/study5_bag3/data \\
        --label study5_bag3 --out fit_times_study5_bag3.csv --workers 8
"""
from __future__ import annotations

import argparse
import csv
import gzip
import os
import pickle
import re
from multiprocessing import Pool
from pathlib import Path

_RUN_DIR_RE = re.compile(r"^(?P<framework>.+)_c\d+_BAG_L\d+__recipe_(?P<recipe>.+)$")
COLUMNS = ["tree", "rel_path", "framework", "recipe", "key", "rf", "n_bag_folds",
           "time_train_s", "time_infer_s", "n_train", "n_test", "usable_cpus", "cuda", "err"]


def _paths(root: Path, keys: set[str] | None = None, rf_prefix: str = "") -> list[tuple[str, str, str, str, str]]:
    out = []
    for run_dir in sorted(os.listdir(root)):
        m = _RUN_DIR_RE.match(run_dir)
        if not m or not (root / run_dir).is_dir():
            continue
        for key in sorted(os.listdir(root / run_dir)):
            if keys is not None and key not in keys:
                continue
            for rf in sorted(os.listdir(root / run_dir / key)):
                if not rf.startswith(rf_prefix):
                    continue
                if (root / run_dir / key / rf / "results.pkl").is_file():
                    out.append((f"{run_dir}/{key}/{rf}/results.pkl", m.group("framework"),
                                m.group("recipe"), key, rf))
    return out


def _read(args: tuple[str, str, tuple]) -> dict:
    root, tree, (rel, fw, recipe, key, rf) = args
    row = {"tree": tree, "rel_path": rel, "framework": fw, "recipe": recipe, "key": key, "rf": rf}
    try:
        with gzip.open(Path(root) / rel, "rb") as f:
            r = pickle.load(f)
        bag = ((r.get("simulation_artifacts") or {}).get("bag_info") or {}).get("val_idx_per_child")
        sim = r.get("simulation_artifacts") or {}
        em = r.get("experiment_metadata") or {}
        fit_audit = (em.get("timing_audit") or {}).get("fit") or {}
        row.update(time_train_s=r.get("time_train_s"), time_infer_s=r.get("time_infer_s"),
                   n_bag_folds=len(bag) if bag else None,
                   n_train=((r.get("method_metadata") or {}).get("info") or {}).get("num_samples"),
                   n_test=None if sim.get("y_test") is None else len(sim["y_test"]),
                   usable_cpus=(em.get("cpu_thread_info") or {}).get("usable_cpus"),
                   cuda=fit_audit.get("cuda_initialized_after"))
    except Exception as exc:  # noqa: BLE001 -- recorded per fit
        row["err"] = repr(exc)[:160]
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--label", required=True, help="tree name stored in the 'tree' column")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--keys", nargs="+", help="only these targets (dataset__idx), e.g. the 15 small-data targets")
    ap.add_argument("--rf-prefix", default="", help="only fold dirs starting with this, e.g. '0_' for repeat 0")
    args = ap.parse_args()

    paths = _paths(Path(args.root), set(args.keys) if args.keys else None, args.rf_prefix)
    print(f"{args.label}: {len(paths)} fits", flush=True)
    tmp = args.out + ".partial"
    with Pool(args.workers) as pool, open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        tasks = [(args.root, args.label, p) for p in paths]
        for i, row in enumerate(pool.imap_unordered(_read, tasks, chunksize=64), 1):
            w.writerow(row)
            if i % 20000 == 0:
                print(f"{i} fits", flush=True)
    os.replace(tmp, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
