#!/usr/bin/env python3
"""Main-grid cells with the 15 small-data targets merged in.

The 15 regression targets with fewer than 50 labeled spectra (``results/benchmark_funnel/tiny.json``)
join the main benchmark (``benchmark.json``): 118 targets, 106 regression on 34 datasets. Their fits
are the small-data ones (``results/small_data/analysis/cell_scores.csv.gz``: 14 models x 26 recipes x
3 folds, repeat 0, the 11 failed DeepCNN/ReZeroNet ``gcu`` fits scored as the model's ``none`` fit). Their
outer folds are those of the benchmark protocol.

Writes
  - the merged scope lists ``configs/datasets/regression_bench_merged.json`` and its ``.targets.json``
    sidecar (target restriction), derived from benchmark.json and tiny.json, so
    ``analyze_prep_effects_kfold.py --dataset-lists`` expects exactly the merged cells;
  - ``--out``: the main-grid cells plus the small-data cells, with the main grid's extra columns filled
    (``target_idx``, ``task_name`` = key, ``native_metric``/``native_score`` = rmse/score; ``mtime``,
    ``source_rel_path`` and ``time_infer_s`` left empty), checked against
    ``analyze_prep_effects_kfold._expected_cells`` of the merged scope (every model, primary recipe,
    target, fold exactly once);
  - ``--val-out`` (with ``--val`` and ``--spread``): the small-data validation scores
    (``results/small_data/validation_scores.csv.gz``) with ``n_test`` from the test-target spread
    (``results/main_grid/target_spread.csv``), the last ``--pred-metrics`` file of the native analysis, so
    per-task CV and the size groups cover the 15 targets.

    python scripts/merge_small_data_targets.py --cells <main-grid cells of the other 103 targets> \\
        --small results/small_data/analysis/cell_scores.csv.gz --out <merged cells>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from analyze_prep_effects_kfold import _expected_cells  # noqa: E402

FOLD = ["model", "recipe", "key", "repeat", "fold"]
FUNNEL = REPO_ROOT / "results/benchmark_funnel"
CLS_LIST = REPO_ROOT / "configs/datasets/classification_bench_v1.json"
REG_LIST = REPO_ROOT / "configs/datasets/regression_bench_merged.json"


def merged_regression_targets(bench: dict, tiny: dict) -> dict[str, list[int]]:
    """Regression dataset -> sorted target indices of the merged benchmark."""
    out: dict[str, set[int]] = {}
    for part in (bench, tiny):
        for d, idx in part["regression"].items():
            out.setdefault(d, set()).update(idx)
    assert not tiny["classification"], "small-data classification targets would need a merged classification list"
    return {d: sorted(v) for d, v in sorted(out.items())}


def write_scope(targets: dict[str, list[int]], meta: dict) -> None:
    """Dataset list plus a sidecar restricting the datasets whose merged targets are not all of theirs."""
    REG_LIST.write_text(json.dumps(sorted(targets), indent=2) + "\n")
    restrict = {d: idx for d, idx in targets.items() if idx != list(range(meta[d]["n_targets"]))}
    sidecar = {"_comment": "Target restriction of regression_bench_merged.json (build_kfold_jobspecs_study1."
                           "dataset_targets), written by scripts/merge_small_data_targets.py from "
                           "results/benchmark_funnel/{benchmark,tiny}.json: the main benchmark with the 15 "
                           "small-data targets merged in.",
               "targets": restrict}
    REG_LIST.with_suffix(".targets.json").write_text(json.dumps(sidecar, indent=2) + "\n")


def small_cells(small: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Small-data cells in the main grid's columns."""
    s = small[small["repeat"] == 0].copy()
    assert (s["task_type"] == "regression").all() and (s["metric"] == "rmse").all()
    s["target_idx"] = s["key"].str.rsplit("__", n=1).str[1].astype(int)
    s["task_name"] = s["key"]
    s["native_metric"], s["native_score"] = s["metric"], s["score"]
    for c in ("mtime", "source_rel_path", "time_infer_s"):
        s[c] = float("nan")
    missing = sorted(set(columns) - set(s.columns))
    assert not missing, missing
    return s[columns]


def merge(cells: pd.DataFrame, small: pd.DataFrame, expected: pd.DataFrame) -> pd.DataFrame:
    new = small_cells(small, list(cells.columns))
    assert not set(new["key"]) & set(cells["key"]), "a small-data target is already in the main-grid cells"
    out = pd.concat([cells, new], ignore_index=True)
    assert not out.duplicated(FOLD).any(), "duplicate (model, recipe, key, repeat, fold) cells"
    have = out[FOLD].merge(expected[FOLD], on=FOLD, how="outer", indicator=True)
    extra, missing = (have["_merge"] == "left_only").sum(), (have["_merge"] == "right_only").sum()
    assert extra == 0 and missing == 0, f"{extra} cells outside the merged scope, {missing} expected cells missing"
    return out


def val_with_sizes(val: pd.DataFrame, spread: pd.DataFrame) -> pd.DataFrame:
    """Small-data validation rows with the test-fold size of their (key, fold)."""
    v = val[val["repeat"] == 0].merge(spread[["key", "fold", "n_test"]], on=["key", "fold"], how="left",
                                      validate="many_to_one")
    assert v["n_test"].notna().all(), sorted(v.loc[v["n_test"].isna(), "key"].unique())
    return v


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", type=Path, required=True, help="main-grid cells (103 targets)")
    ap.add_argument("--small", type=Path, required=True, help="small-data cells (15 targets)")
    ap.add_argument("--models", type=Path, default=REPO_ROOT / "configs/models/study1_active.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--val", type=Path, help="small-data validation scores (bench_v1_inputs/val_scores.csv)")
    ap.add_argument("--spread", type=Path, help="test-target spread of the 15 targets (target_spread.py)")
    ap.add_argument("--val-out", type=Path, help="validation scores with n_test, for --pred-metrics")
    a = ap.parse_args()

    bench = json.loads((FUNNEL / "benchmark.json").read_text())
    tiny = json.loads((FUNNEL / "tiny.json").read_text())
    meta = json.loads((REPO_ROOT / "configs/dataset_metadata.json").read_text())
    targets = merged_regression_targets(bench, tiny)
    write_scope(targets, meta)
    n_reg = sum(map(len, targets.values()))
    print(f"merged scope: {len(targets)} regression datasets, {n_reg} regression targets -> {REG_LIST.name}",
          flush=True)

    cells = pd.read_csv(a.cells, low_memory=False)
    cells = cells[cells["repeat"] == 0]
    small = pd.read_csv(a.small, low_memory=False)
    expected = _expected_cells(json.loads(a.models.read_text()), meta, [str(CLS_LIST), str(REG_LIST)])
    out = merge(cells, small, expected)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"done: {len(cells):,} main-grid rows + {len(out) - len(cells):,} small-data rows = {len(out):,} rows, "
          f"{out['key'].nunique()} targets ({(out.drop_duplicates('key')['task_type'] == 'regression').sum()} "
          f"regression), {out['dataset'].nunique()} datasets -> {a.out}", flush=True)
    if a.val_out:
        v = val_with_sizes(pd.read_csv(a.val, low_memory=False), pd.read_csv(a.spread))
        assert v["key"].nunique() == 15, v["key"].nunique()
        v.to_csv(a.val_out, index=False)
        print(f"validation scores with n_test: {len(v):,} rows, {v['key'].nunique()} targets -> {a.val_out}", flush=True)


if __name__ == "__main__":
    main()
