#!/usr/bin/env python3
"""Main-grid per-fold scores with one design check's fits swapped in.

``scripts/analyze_prep_effects_kfold.py`` reads per-fold scores in ``cell_scores.csv`` form
(``--extra-cell-scores``). This script takes the main grid's file, replaces the cells a revision
arm refitted with that arm's scores (from ``scripts/extract_kfold_fold_scores.py`` on the cluster), and
writes a new file for the unchanged analysis to read. Which cells are replaced:

G  subject-grouped folds: every cell of the targets in the G extraction (six subject-structured
   classification datasets, all models and recipes). This becomes the primary grid.
A  tuned models: every cell of the tuned models (PLS, PCR, ridge, PCA-LDA with inner-CV
   components or penalty; SVM by random search over configs ``r1``-``r10``). For the SVM, each
   (recipe, target, fold) takes the config with the best bagged validation score on the training
   fold (``val_score``; ties go to the lowest config index) and reports its test score.
B  physical-unit preprocessing parameters: the arm's recipes on its datasets, replaced per
   (model, target) only where the arm holds every one of its recipes with all folds, so a model's
   recipes on one target are never compared across the two parameter conventions. GPU models
   were refitted on target 0 only (a scope decision), so their other targets keep the defaults.

A and B were run with the per-spectrum splits on the six subject-structured datasets, so they
are applied to the per-spectrum main grid, not to the G grid: their comparison partner is
``results/design_checks/per_spectrum_split``.

A replaced cell takes its path in the main grid (``<framework>_c1_BAG_L1__recipe_<recipe>/...``),
so the analysis finds it as the expected cell; the arm's own path is kept in ``source_rel_path``.

    python scripts/build_revision_cell_scores.py --arm A \
        --fold-scores results/design_checks/tuned_models/arm_fold_scores.csv.gz \
        --out /tmp/tuned_models_fold_scores.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from analyze_prep_effects_kfold import FRAMEWORK_BY_MODEL  # noqa: E402

MODEL_BY_FRAMEWORK = {fw: model for model, fw in FRAMEWORK_BY_MODEL.items()}
HIGHER_BETTER = {"roc_auc": True, "log_loss": False, "rmse": False}
CELL = ["model", "recipe", "key"]


def _cell_rows(folds: pd.DataFrame) -> pd.DataFrame:
    """Fold-score rows (extract_kfold_fold_scores.py) -> cell_scores.csv rows."""
    if folds["err"].notna().any():
        bad = folds[folds["err"].notna()].iloc[0]
        raise ValueError(f"{int(folds['err'].notna().sum())} unreadable fold result(s), "
                         f"e.g. {bad['rel_path']}: {bad['err']}")
    unknown = sorted(set(folds["framework"]) - set(MODEL_BY_FRAMEWORK))
    if unknown:
        raise ValueError(f"No model key for framework(s) {unknown}")
    out = pd.DataFrame({
        "model": folds["framework"].map(MODEL_BY_FRAMEWORK),
        "recipe": folds["recipe"],
        "dataset": folds["key"].str.rsplit("__", n=1).str[0],
        "target_idx": folds["key"].str.rsplit("__", n=1).str[1].astype(int),
        "key": folds["key"],
        "repeat": folds["repeat"].astype(int),
        "fold": folds["fold"].astype(int),
        "mtime": folds["mtime"],
        "task_type": folds["problem_type"],
        "metric": folds["metric"],
        "score": folds["score"].astype(float),
        "n_bag_folds": folds["n_bag_folds"],
        "time_train_s": folds["time_train_s"],
        "time_infer_s": np.nan,
        "constant_prediction": folds["constant_prediction"].astype(bool),
        # The extraction already checked the stored task name against the path key (err above).
        "task_name": folds["key"],
        "source_rel_path": folds["rel_path"],
    })
    out["rel_path"] = [f"{FRAMEWORK_BY_MODEL[m]}_c1_BAG_L1__recipe_{r}/{k}/{rep}_{f}/results.pkl"
                       for m, r, k, rep, f in zip(out["model"], out["recipe"], out["key"],
                                                  out["repeat"], out["fold"])]
    return out


def _select_random_search(folds: pd.DataFrame) -> pd.DataFrame:
    """Per (framework, recipe, key, repeat, fold), keep the random-search config (``r<i>``) with
    the best validation score; frameworks fitted with their default config only pass through."""
    rs = folds["config"].str.fullmatch(r"r\d+")
    if not rs.any():
        return folds
    tuned = folds[rs].copy()
    if tuned["val_score"].isna().any():
        raise ValueError(f"{int(tuned['val_score'].isna().sum())} random-search fit(s) without a "
                         "validation score")
    sign = np.where(tuned["metric"].map(HIGHER_BETTER).astype(bool), -1.0, 1.0)
    tuned["_key"] = tuned["val_score"].to_numpy() * sign
    tuned["_cfg"] = tuned["config"].str[1:].astype(int)
    tuned = tuned.sort_values(["_key", "_cfg"], kind="stable")
    chosen = tuned.drop_duplicates(["framework", "recipe", "key", "repeat", "fold"], keep="first")
    return pd.concat([folds[~rs], chosen.drop(columns=["_key", "_cfg"])], ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, choices=["A", "B", "G"])
    ap.add_argument("--fold-scores", required=True, help="Arm extraction (extract_kfold_fold_scores.py)")
    ap.add_argument("--base", default=str(REPO_ROOT / "results/design_checks/per_spectrum_split/fold_scores.csv.gz"),
                    help="Main-grid cell scores the arm's cells replace")
    ap.add_argument("--n-folds", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    base = pd.read_csv(args.base)
    folds = pd.read_csv(args.fold_scores)
    if args.arm == "A":
        folds = _select_random_search(folds)
    elif (folds["config"] != "c1").any():
        raise ValueError(f"Arm {args.arm} holds non-default configs: {sorted(folds['config'].unique())}")
    arm = _cell_rows(folds)
    if arm.duplicated("rel_path").any():
        raise ValueError("Arm holds two fold results for one main-grid path")

    # Only complete cells (every fold) of cells the main grid expects are candidates.
    n = arm.groupby(CELL)["fold"].transform("nunique")
    arm = arm[n == args.n_folds]
    base_cells = base[CELL].drop_duplicates()
    arm = arm.merge(base_cells, on=CELL, how="inner")

    if args.arm == "B":
        # Whole (model, target) groups only: every arm recipe present for that model and target.
        recipes = set(arm["recipe"])
        per_group = arm.groupby(["model", "key"])["recipe"].nunique()
        full = per_group[per_group == len(recipes)].reset_index()[["model", "key"]]
        dropped = len(per_group) - len(full)
        arm = arm.merge(full, on=["model", "key"], how="inner")
        print(f"arm B: {len(full)} complete (model, target) groups, {dropped} partial groups left at defaults")

    # Every replaced cell must have the main grid's task type and metric.
    check = arm[CELL + ["task_type", "metric"]].drop_duplicates().merge(
        base[CELL + ["task_type", "metric"]].drop_duplicates(), on=CELL, suffixes=("", "_base"))
    bad = check[(check["task_type"] != check["task_type_base"]) | (check["metric"] != check["metric_base"])]
    if not bad.empty:
        raise ValueError(f"{len(bad)} cell(s) whose task type or metric differs from the main grid, "
                         f"e.g. {bad.iloc[0].to_dict()}")

    replaced = arm[CELL].drop_duplicates()
    keep = base.merge(replaced.assign(_r=True), on=CELL, how="left")
    keep = keep[keep["_r"].isna()].drop(columns="_r")
    out = pd.concat([keep, arm[base.columns.tolist() + ["source_rel_path"]]], ignore_index=True)
    if len(out) != len(base):
        raise ValueError(f"row count changed: {len(base)} -> {len(out)}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    report = (replaced.merge(base[["model", "recipe", "key", "task_type"]].drop_duplicates(), on=CELL)
              .groupby(["model", "task_type"]).size().rename("cells_replaced").reset_index())
    report.to_csv(out_path.with_name(out_path.stem + "_replaced.csv"), index=False)
    print(f"arm {args.arm}: replaced {len(replaced)} of {len(base[CELL].drop_duplicates())} cells "
          f"({len(arm)} fold rows) -> {out_path}")
    print(report.pivot(index="model", columns="task_type", values="cells_replaced").fillna(0).astype(int).to_string())


if __name__ == "__main__":
    main()
