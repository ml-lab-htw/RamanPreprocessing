#!/usr/bin/env python
r"""Recipe-ranking significance layer on top of ``analyze_prep_effects.py``'s output.

Adds two pieces of methodology borrowed from SelectArena (Erickson et al.'s TabArena-based
feature-selection benchmark, ``literature/SelectArena.pdf``, Appendix D.2), applied here to this
study's 23 primary-analysis preprocessing recipes instead of their 15 feature-selection methods.
(A third borrowed idea, critical-difference diagrams, is NOT implemented here: this repo already
has a working, house-styled Demsar/Nemenyi implementation --
``scripts/plot_prep_effects.py::plot_cd_diagram`` -- so nothing new was needed there; do not
add a second one.)

  1. **Bradley-Terry "Elo" rating per recipe**, fit by direct MLE on every pairwise
     (recipe_i, recipe_j) comparison within the same (model, target) cell, with a dataset-
     clustered bootstrap for 95% CIs (reuses ``analyze_prep_effects._dataset_cluster_resample``
     -- the same clustering already used for this script's other bootstrap CIs, not a new scheme).
     Anchored so the ``none`` recipe (this study's USED_RECIPE baseline) sits at 1000, mirroring
     SelectArena anchoring Random at 1000.
  2. **SANet-collapse sensitivity ablation**: if both a default (clean) and a
     ``--include-sanet-collapse`` run's ``within_cell_ranks.csv`` are given, reports the Elo-rating
     Delta per recipe between the two -- quantifying how much of the ranking is an artifact of the
     DUMMY-collapse exclusion policy (docs/studies.md (Analysis conventions)'s SANet caveat), the same way SelectArena's Table
     D.3 quantifies how much of SBE's rank is an artifact of its random-fallback policy.

Classification and regression are never pooled (this study's binding rule, docs/studies.md (Analysis conventions)) -- every
piece here runs once per ``task_type`` found in the input CSV(s).

Input: ``within_cell_ranks.csv`` as written by ``analyze_prep_effects.py`` (needs its ``score``,
``dataset``, ``key``, ``higher_better`` columns -- run that script first, or against an existing
``results/analysis`` directory).

Standalone:
    python scripts/analyze_recipe_significance.py --results-root results
    # Sensitivity ablation (needs a second analyze_prep_effects.py run first):
    #   python scripts/analyze_prep_effects.py --out-dir results/analysis_sanet_included \
    #       --include-sanet-collapse
    python scripts/analyze_recipe_significance.py --results-root results \
        --compare-cell-ranks results/analysis_sanet_included/within_cell_ranks.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from analyze_prep_effects import USED_RECIPE, _dataset_cluster_resample  # noqa: E402

ELO_ANCHOR = 1000.0
ELO_SCALE = 400.0 / np.log(10.0)  # matches SelectArena eq. (1)/(2): 150pp gap ~= 70% win prob
BT_L2_REG = 1.0  # ridge penalty keeping beta identified without fixing an explicit reference


def _pairwise_matches(cells: pd.DataFrame) -> pd.DataFrame:
    """One row per (model, key) x every unordered recipe pair present for that cell.

    ``outcome`` is the match result for ``recipe_a`` vs ``recipe_b``: 1.0 (a wins), 0.0 (b wins),
    0.5 (tie). Direction (higher/lower better) is resolved here so downstream code just compares
    ``outcome`` to 0.5, mirroring how SelectArena forms "matches" within one (dataset, budget,
    model) setting (Appendix D.2, Elo Rating).
    """
    rows = []
    higher_better = bool(cells["higher_better"].iloc[0]) if len(cells) else True
    for (_model, _key), sub in cells.groupby(["model", "key"], sort=False):
        recipes = sub["recipe"].to_numpy()
        scores = sub["score"].to_numpy()
        dataset = sub["dataset"].iloc[0]
        n = len(recipes)
        for i in range(n):
            for j in range(i + 1, n):
                si, sj = scores[i], scores[j]
                if si == sj:
                    outcome = 0.5
                elif (si > sj) == higher_better:
                    outcome = 1.0
                else:
                    outcome = 0.0
                rows.append((recipes[i], recipes[j], outcome, dataset))
    return pd.DataFrame(rows, columns=["recipe_a", "recipe_b", "outcome", "dataset"])


def _bt_fit(matches: pd.DataFrame, items: list[str]) -> pd.Series:
    """Bradley-Terry beta (natural log-odds strength) per item via L2-regularized MLE.

    Standard direct-MLE formulation (e.g. the approach used by Chatbot Arena, cited in
    SelectArena's own Elo section): p(a beats b) = sigmoid(beta_a - beta_b). The L2 penalty
    (BT_L2_REG) keeps beta identified (Bradley-Terry strengths are only defined up to an additive
    constant) without needing to fix one item's beta to exactly 0.
    """
    idx = {r: i for i, r in enumerate(items)}
    a = matches["recipe_a"].map(idx).to_numpy()
    b = matches["recipe_b"].map(idx).to_numpy()
    y = matches["outcome"].to_numpy()
    n = len(items)

    def nll(beta):
        diff = beta[a] - beta[b]
        # log(1+exp(-|diff|)) form for numerical stability, standard logistic-loss trick.
        log_p = -np.logaddexp(0.0, -diff)      # log sigmoid(diff)
        log_1mp = -np.logaddexp(0.0, diff)     # log sigmoid(-diff)
        loss = -(y * log_p + (1 - y) * log_1mp).sum()
        return loss + BT_L2_REG * np.sum(beta ** 2)

    res = minimize(nll, x0=np.zeros(n), method="L-BFGS-B")
    return pd.Series(res.x, index=items)


def _elo_from_beta(beta: pd.Series, anchor_item: str) -> pd.Series:
    anchor = beta.get(anchor_item, 0.0)
    return (beta - anchor) * ELO_SCALE + ELO_ANCHOR


def bradley_terry_elo(cells: pd.DataFrame, n_bootstrap: int, seed: int) -> pd.DataFrame:
    """Recipe-level Elo rating (pooled over models/targets) with dataset-clustered bootstrap CI.

    ``cells``: one row per (model, recipe, key) with ``score``/``dataset``/``higher_better``
    (i.e. one task_type's slice of ``within_cell_ranks.csv``).
    """
    items = sorted(cells["recipe"].unique())
    matches = _pairwise_matches(cells)
    point_beta = _bt_fit(matches, items)
    point = _elo_from_beta(point_beta, USED_RECIPE).rename("elo").reset_index()
    point = point.rename(columns={"index": "recipe"})
    point["elo_ci_low"] = np.nan
    point["elo_ci_high"] = np.nan
    if n_bootstrap <= 0:
        return point

    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_bootstrap):
        boot_cells = _dataset_cluster_resample(cells, rng)
        boot_matches = _pairwise_matches(boot_cells)
        boot_beta = _bt_fit(boot_matches, items)
        draws.append(_elo_from_beta(boot_beta, USED_RECIPE).reindex(items).to_numpy())
    stacked = np.vstack(draws)
    point = point.set_index("recipe").reindex(items)
    point["elo_ci_low"] = np.nanpercentile(stacked, 2.5, axis=0)
    point["elo_ci_high"] = np.nanpercentile(stacked, 97.5, axis=0)
    return point.reset_index()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", default=str(REPO_ROOT / "results"))
    ap.add_argument("--cell-ranks", default=None,
                     help="Path to within_cell_ranks.csv (default: <results-root>/analysis/"
                          "within_cell_ranks.csv, i.e. analyze_prep_effects.py's default output)")
    ap.add_argument("--compare-cell-ranks", default=None,
                     help="Optional second within_cell_ranks.csv, from an "
                          "--include-sanet-collapse run, to report the Elo Delta between "
                          "the default (clean) and SANet-included rankings per recipe.")
    ap.add_argument("--bootstrap", type=int, default=1000,
                     help="Dataset-clustered bootstrap repetitions for Elo 95%% CIs. 0 disables.")
    ap.add_argument("--out-dir", default=None, help="Default: <results-root>/analysis")
    args = ap.parse_args()

    results_root = Path(args.results_root)
    out_dir = Path(args.out_dir) if args.out_dir else results_root / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    cell_ranks_path = Path(args.cell_ranks) if args.cell_ranks else out_dir / "within_cell_ranks.csv"
    if not cell_ranks_path.is_file():
        raise SystemExit(f"{cell_ranks_path} not found -- run analyze_prep_effects.py first.")
    cells = pd.read_csv(cell_ranks_path)

    compare_cells = None
    if args.compare_cell_ranks:
        compare_path = Path(args.compare_cell_ranks)
        if not compare_path.is_file():
            raise SystemExit(f"{compare_path} not found.")
        compare_cells = pd.read_csv(compare_path)

    elo_frames, sensitivity_frames = [], []
    for task_idx, task_name in enumerate(sorted(cells["task_type"].unique())):
        sub = cells[cells["task_type"] == task_name]
        print(f"\n[{task_name}] Bradley-Terry Elo ({len(sub)} (model,recipe,target) rows, "
              f"{sub['recipe'].nunique()} recipes)...")
        elo = bradley_terry_elo(sub, args.bootstrap, seed=20270101 + 1000 * task_idx)
        elo["task_type"] = task_name
        elo_frames.append(elo)
        for _, row in elo.sort_values("elo", ascending=False).iterrows():
            ci = (f"[{row['elo_ci_low']:.0f}, {row['elo_ci_high']:.0f}]"
                  if pd.notna(row["elo_ci_low"]) else "n/a")
            print(f"    {row['recipe']:24s} {row['elo']:7.1f}  {ci}")

        if compare_cells is not None:
            comp_sub = compare_cells[compare_cells["task_type"] == task_name]
            if comp_sub.empty:
                print(f"  [skip] no {task_name} rows in --compare-cell-ranks")
                continue
            comp_elo = bradley_terry_elo(comp_sub, 0, seed=0)  # point estimate only for the diff
            merged = elo[["recipe", "elo"]].merge(
                comp_elo[["recipe", "elo"]], on="recipe", suffixes=("_clean", "_sanet_included"))
            merged["delta"] = merged["elo_sanet_included"] - merged["elo_clean"]
            merged["task_type"] = task_name
            sensitivity_frames.append(merged)
            print(f"[{task_name}] SANet-collapse sensitivity (Elo delta, sanet_included - clean):")
            for _, row in merged.reindex(
                    merged["delta"].abs().sort_values(ascending=False).index).iterrows():
                print(f"    {row['recipe']:24s} {row['delta']:+6.1f}")

    if elo_frames:
        elo_all = pd.concat(elo_frames, ignore_index=True)
        elo_all.to_csv(out_dir / "recipe_elo.csv", index=False)
        print(f"\nWritten: {out_dir / 'recipe_elo.csv'}")

    if sensitivity_frames:
        sens_all = pd.concat(sensitivity_frames, ignore_index=True)
        sens_all.to_csv(out_dir / "recipe_elo_sanet_sensitivity.csv", index=False)
        print(f"Written: {out_dir / 'recipe_elo_sanet_sensitivity.csv'}")


if __name__ == "__main__":
    main()
