#!/usr/bin/env python
"""Study 3c-ii: does averaging spectra of one sample across spectrometers improve prediction, and
does the gain grow with the number of instruments averaged (N = 1, 2, 4, 8)?

Reads the cell CSV of ``scripts/extract_cross_instrument_scores.py`` (extracted where the fits are). Design and
analysis plan: docs/studies.md (Study 3). Per (model, recipe, target), every measure
is oriented so that positive = averaging the spectra helps:

  dose_N            log(rmse_sample[N=1] / rmse_sample[N]), N = 2, 4, 8 (core tier). Every arm
                    scored per sample, on the same 44 samples and the same folds: the headline
                    dose response.
  dose_slope        slope of -log(rmse_sample) on log2(N) over N = 1, 2, 4, 8: the gain per
                    doubling of the number of instruments.
  spec_vs_pred_N    log(rmse_predavg_N / rmse_rows[N]): averaging the N spectra before modelling
                    against averaging the N = 1 model's predictions over the same instrument
                    groups, both scored per group.
  pred_avg_gain_N   log(rmse_rows[N=1] / rmse_predavg_N), what averaging the single-instrument
                    predictions alone gains (descriptive, unit-mismatched).
  benefit_norm_N    norm(N) - norm(N=1), RamanBench normalised score (best 1, median 0, clipped)
                    of rmse_sample within a (model, target) pool of the 4 core arms x 26 recipes.
  pair_dose         pair tier (78 samples on exactly 2 instruments, which differ by sample):
                    log(rmse_sample[pair N=1] / rmse_sample[pair N=2]). Here spec_vs_pred equals
                    pair_dose, since the pair N=2 arm has one row per sample. Never pooled with
                    the core ladder.
  pair_benefit_norm the same normalised contrast in a (model, target) pool of 2 arms x 26 recipes.

Aggregation: mean over recipes and models within each target, then equal weight per target. With
3 targets on one mixture design there is no bootstrap and no verdict; the summary reports the
per-target means, whether all 3 agree in sign, and the share of positive (model, target) cells
(recipe-averaged). Breakdowns by model family, model and recipe. A sensitivity run drops every
(model, recipe, target) with a constant-prediction fit in any arm.

Outputs in ``--out-dir``: cells.csv, summary.csv, by_target.csv, by_model_family.csv, by_model.csv,
by_recipe.csv, checks.json.

    python scripts/analyze_cross_instrument_averaging.py \\
        --scores results/spectral_quality/cross_instrument_averaging/scores.csv.gz \\
                 results/spectral_quality/cross_instrument_averaging/scores_gpu.csv.gz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from analyze_prep_effects import _rank_and_norm  # noqa: E402
from analyze_replicate_averaging import FRAMEWORK_TO_MODEL  # noqa: E402

CORE_N = (1, 2, 4, 8)
ARM_ROWS = {"xinstr_core_n1": 352, "xinstr_core_n2": 176, "xinstr_core_n4": 88, "xinstr_core_n8": 44,
            "xinstr_pair_n1": 156, "xinstr_pair_n2": 78}
EXPECTED_CELLS = 6552  # 6 arms x 3 targets x 26 recipes x 14 models: 8 CPU models (23 recipes from
# study3c_ii_shuffled.txt, 3 pooling recipes from a later side check) and 6 GPU models; fits / 3 folds
MEASURES = ([f"dose_{n}" for n in CORE_N[1:]] + ["dose_slope"]
            + [f"spec_vs_pred_{n}" for n in CORE_N[1:]] + [f"pred_avg_gain_{n}" for n in CORE_N[1:]]
            + [f"benefit_norm_{n}" for n in CORE_N[1:]] + ["pair_dose", "pair_benefit_norm"])
CELL = ["model", "recipe", "target_idx"]


def load_cells(scores: list[Path], model_meta: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.concat([pd.read_csv(p) for p in scores], ignore_index=True)
    assert not raw.duplicated(["framework", "recipe", "arm", "target_idx"]).any(), "a cell appears in two score files"
    bad = raw[raw["err"].notna()]
    cells = raw[raw["err"].isna()].copy()
    cells["model"] = cells["framework"].map(FRAMEWORK_TO_MODEL)
    if cells["model"].isna().any():
        raise ValueError(f"unknown frameworks {sorted(cells.loc[cells.model.isna(), 'framework'].unique())}")
    cells["model_family"] = cells["model"].map(lambda m: model_meta[m]["family"])
    return cells, bad


def wide(cells: pd.DataFrame) -> pd.DataFrame:
    """One row per (model, recipe, target): every arm's scores side by side."""
    cols = {}
    for arm, sub in cells.groupby("arm"):
        tag = arm.replace("xinstr_", "")
        keep = ["rmse_rows", "rmse_sample", "constant"] + (
            [f"rmse_predavg_{n}" for n in CORE_N[1:]] if arm.endswith("_n1") else [])
        cols[arm] = sub.set_index(CELL)[keep].add_prefix(f"{tag}__")
    out = pd.concat(cols.values(), axis=1).reset_index()
    out["model_family"] = out["model"].map(cells.drop_duplicates("model").set_index("model")["model_family"])
    return out


def _norm_within(frame: pd.DataFrame, value_cols: dict[str, str]) -> pd.DataFrame:
    """Normalised score of each arm's rmse_sample within a (model, target) pool of every arm x
    recipe in ``value_cols`` (arm label -> column)."""
    out = pd.DataFrame(index=frame.index, columns=list(value_cols), dtype=float)
    for _, sub in frame.groupby(["model", "target_idx"]):
        pool = pd.concat([sub[c] for c in value_cols.values()], ignore_index=True).dropna()
        for i, row in sub.iterrows():
            for label, col in value_cols.items():
                if pd.notna(row[col]):
                    out.at[i, label] = _rank_and_norm(pool, row[col], higher_better=False)[1]
    return out


def add_measures(w: pd.DataFrame) -> pd.DataFrame:
    w = w.copy()
    s = {n: w[f"core_n{n}__rmse_sample"] for n in CORE_N}
    for n in CORE_N[1:]:
        w[f"dose_{n}"] = np.log(s[1] / s[n])
        w[f"spec_vs_pred_{n}"] = np.log(w[f"core_n1__rmse_predavg_{n}"] / w[f"core_n{n}__rmse_rows"])
        w[f"pred_avg_gain_{n}"] = np.log(w["core_n1__rmse_rows"] / w[f"core_n1__rmse_predavg_{n}"])
    x = np.log2(np.array(CORE_N, dtype=float))
    y = -np.log(np.column_stack([s[n] for n in CORE_N]))
    w["dose_slope"] = ((y - y.mean(axis=1, keepdims=True)) @ (x - x.mean())) / ((x - x.mean()) ** 2).sum()
    norm = _norm_within(w, {n: f"core_n{n}__rmse_sample" for n in CORE_N})
    for n in CORE_N:
        w[f"norm_core_n{n}"] = norm[n]
    for n in CORE_N[1:]:
        w[f"benefit_norm_{n}"] = norm[n] - norm[1]
    w["pair_dose"] = np.log(w["pair_n1__rmse_sample"] / w["pair_n2__rmse_sample"])
    pnorm = _norm_within(w, {1: "pair_n1__rmse_sample", 2: "pair_n2__rmse_sample"})
    w["pair_benefit_norm"] = pnorm[2] - pnorm[1]
    const = [c for c in w.columns if c.endswith("__constant")]
    w["collapsed"] = w[const].eq(True).any(axis=1)
    return w


def _aggregate(frame: pd.DataFrame, measure: str) -> dict:
    per_target = frame.groupby("target_idx")[measure].mean().dropna()
    per_cell = frame.groupby(["model", "target_idx"])[measure].mean().dropna()
    signs = np.sign(per_target)
    # medians over the (model, recipe, target) cells (the paper's summary);
    # the mean over targets and the per-target means stay for audit
    per_target_med = frame.groupby("target_idx")[measure].median().dropna()
    return {"median": float(frame[measure].median()) if frame[measure].notna().any() else np.nan,
            **{f"target_{int(t)}_median": float(v) for t, v in per_target_med.items()},
            "share_cells_positive": float((frame[measure].dropna() > 0).mean()) if frame[measure].notna().any() else np.nan,
            "mean": float(per_target.mean()) if len(per_target) else np.nan,
            **{f"target_{int(t)}": float(v) for t, v in per_target.items()},
            "targets_agree_in_sign": bool(len(per_target) and (signs == signs.iloc[0]).all() and signs.iloc[0] != 0),
            "n_targets": len(per_target), "n_model_target_cells": len(per_cell),
            "share_model_target_positive": float((per_cell > 0).mean()) if len(per_cell) else np.nan,
            "n_cells": int(frame[measure].notna().sum())}


def summary(w: pd.DataFrame, label: str) -> pd.DataFrame:
    rows = [{"run": label, "measure": m, **_aggregate(w, m)} for m in MEASURES]
    return pd.DataFrame(rows)


def breakdown(w: pd.DataFrame, by: str) -> pd.DataFrame:
    rows = []
    for level, sub in w.groupby(by):
        for m in MEASURES:
            rows.append({by: level, "measure": m, **_aggregate(sub, m)})
    return pd.DataFrame(rows)


def checks(cells: pd.DataFrame, bad: pd.DataFrame) -> dict:
    rows_ok = cells.apply(lambda r: r["n_rows"] == ARM_ROWS[r["arm"]], axis=1)
    folds = {}
    for (t, tier), sub in cells.groupby(["target_idx", "tier"]):
        folds[f"target_{int(t)}_{tier}"] = int(sub["fold_map"].nunique())
    return {
        "complete": {"status": "pass" if len(cells) == EXPECTED_CELLS and bad.empty else "fail",
                     "valid_cells": len(cells), "expected_cells": EXPECTED_CELLS,
                     "cells_with_errors": len(bad), "error_examples": bad["err"].head(5).tolist()},
        "arm_row_counts": {"status": "pass" if rows_ok.all() else "fail",
                           "bad_cells": int((~rows_ok).sum())},
        "same_folds_within_tier": {"status": "pass" if all(v == 1 for v in folds.values()) else "fail",
                                   "distinct_fold_maps": folds},
        "constant_prediction_cells": int(cells["constant"].eq(True).sum()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", required=True, nargs="+", help="CSVs from extract_cross_instrument_scores.py (CPU and GPU fits)")
    ap.add_argument("--model-metadata", default=str(REPO_ROOT / "configs" / "models" / "model_metadata.json"))
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="analyse even if cells are missing or failed (otherwise abort)")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "results" / "spectral_quality" / "cross_instrument_averaging" / "analysis"))
    args = ap.parse_args()

    model_meta = json.loads(Path(args.model_metadata).read_text())
    cells, bad = load_cells([Path(p) for p in args.scores], model_meta)
    report = checks(cells, bad)
    failed = [k for k, v in report.items() if isinstance(v, dict) and v["status"] == "fail"]
    if failed and not args.allow_incomplete:
        sys.exit(f"checks failed: {failed} ({report['complete']}); rerun after the array finishes "
                 "or pass --allow-incomplete")
    w = add_measures(wide(cells))
    if args.allow_incomplete:
        w = w.dropna(subset=[c for c in w.columns if c.endswith("__rmse_sample")], how="all")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summ = pd.concat([summary(w, "main"), summary(w[~w["collapsed"]], "exclude_collapsed")],
                     ignore_index=True)
    tables = {"cells": w, "summary": summ, "by_target": breakdown(w, "target_idx"),
              "by_model_family": breakdown(w, "model_family"), "by_model": breakdown(w, "model"),
              "by_recipe": breakdown(w, "recipe")}
    for name, table in tables.items():
        table.to_csv(out_dir / f"{name}.csv", index=False)
    report["collapsed_model_recipe_targets"] = int(w["collapsed"].sum())
    (out_dir / "checks.json").write_text(json.dumps(report, indent=1))
    head = summ[summ["run"] == "main"]
    print(head[["measure", "median", "mean", "targets_agree_in_sign", "share_model_target_positive", "n_cells"]]
          .round(4).to_string(index=False))
    print(f"wrote {out_dir} ({len(w)} model-recipe-target rows; checks failed: {failed or 'none'})")


if __name__ == "__main__":
    main()
