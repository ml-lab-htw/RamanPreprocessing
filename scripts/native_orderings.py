#!/usr/bin/env python3
"""Recipe orderings of the benchmark in the native change against ``none``.

Since the paper's primary measure is the change against ``none`` (% RMSE via the log ratio, pp of
balanced accuracy), the robustness orderings of the ESI are computed in it as well:

  - subsets (median change over (model, target) pairs, the order of tab:study1_recipe_ranks):
    all cells; without configurations with constant predictions (the ``--exclude-collapsed``
    analysis' cells); without the SERS datasets; without the two largest datasets;
  - weighting (mean change): targets, datasets or domains weighted equally.

A pair enters only where both the recipe and ``none`` hold a score.

``--compare REF OTHER`` instead compares the median-change orderings of two analysis directories
(the tuned-model and physical-unit checks: ``study1_base_26`` against ``study1_A_26`` /
``study1_B_26``), optionally without ``--drop-recipes``, and writes ``--out`` (CSV).

Outputs (``--out-dir``):
  native_orderings.csv   task_type, ordering, recipe, value (lower = better), rank
  native_orderings_summary.csv   per ordering: Spearman with its reference, place of none,
                                 first recipe, number of recipes better than none

    python scripts/native_orderings.py --analysis-dir results/main_grid/analysis \\
        --collapsed-dir results/main_grid/analysis_exclude_collapsed
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
LARGEST = ("mlrod", "wheat_lines")  # subsampled to 30,000 spectra (paper, sec:datasets)


def pair_effects(cells: pd.DataFrame) -> pd.DataFrame:
    """One row per (task, model, target, recipe != none): effect, lower = better (log RMSE ratio,
    minus the balanced-accuracy change as a fraction)."""
    out = []
    for task, sub in cells.groupby("task_type"):
        W = sub.pivot_table(index=["model", "dataset", "domain", "key"], columns="recipe", values="score")
        E = np.log(W.div(W["none"], axis=0)) if task == "regression" else -(W.sub(W["none"], axis=0))
        E = E.drop(columns="none").stack().rename("effect").reset_index()
        out.append(E.assign(task_type=task))
    return pd.concat(out, ignore_index=True)


def ordering(E: pd.DataFrame, how: str) -> pd.Series:
    """Per recipe: ``median`` over pairs, or the mean with ``target``/``dataset``/``domain`` units
    weighted equally (pairs averaged within a target first)."""
    if how == "median":
        return E.groupby("recipe")["effect"].median()
    t = E.groupby(["recipe", "domain", "dataset", "key"])["effect"].mean().reset_index()
    if how == "target":
        return t.groupby("recipe")["effect"].mean()
    d = t.groupby(["recipe", "domain", "dataset"])["effect"].mean().reset_index()
    if how == "dataset":
        return d.groupby("recipe")["effect"].mean()
    if how == "domain":
        return d.groupby(["recipe", "domain"])["effect"].mean().groupby("recipe").mean()
    raise ValueError(how)


def summarise(v: pd.Series, ref: pd.Series) -> dict:
    v = v.sort_values()
    return {"spearman_vs_reference": float(spearmanr(v, ref.reindex(v.index)).correlation),
            "place_of_none": int((v < 0).sum()) + 1, "n_better_than_none": int((v < 0).sum()),
            "first": v.index[0], "second": v.index[1], "n_recipes": len(v)}


def _full_order(e: pd.DataFrame) -> pd.Series:
    """Median-change ordering with ``none`` (change 0) included, best first."""
    return pd.concat([ordering(e, "median"), pd.Series({"none": 0.0})]).sort_values(kind="stable")


def compare(ref_dir: Path, other_dir: Path, drop: list[str], common_models: bool = False,
            n_boot: int = 0, seed: int = 0) -> pd.DataFrame:
    """Per task type: Spearman of the two median-change orderings, and both ranks of every recipe
    (rank 1 = largest gain; ``none`` gets the place behind the recipes that beat it).
    ``common_models``: both sides restricted to the models present in both. ``n_boot``: interval of
    the Spearman correlation from a bootstrap over the OTHER side's datasets (the small-data
    ablation's convention), the reference held fixed."""
    E = {n: pair_effects(pd.read_csv(d / "within_cell_ranks.csv")) for n, d in (("ref", ref_dir), ("other", other_dir))}
    rows = []
    rng = np.random.default_rng(seed)
    for task in ["regression", "classification"]:
        e = {n: x[(x.task_type == task) & ~x.recipe.isin(drop)] for n, x in E.items()}
        if any(x.empty for x in e.values()):
            continue
        if common_models:
            keep = set(e["ref"].model) & set(e["other"].model)
            e = {n: x[x.model.isin(keep)] for n, x in e.items()}
        o = {n: _full_order(x) for n, x in e.items()}
        rho = float(spearmanr(o["ref"], o["other"].reindex(o["ref"].index)).correlation)
        lo = hi = np.nan
        if n_boot:
            groups = {d: g for d, g in e["other"].groupby("dataset")}
            names = list(groups)
            draws = []
            for _ in range(n_boot):
                b = pd.concat([groups[d] for d in rng.choice(names, len(names))])
                draws.append(spearmanr(o["ref"], _full_order(b).reindex(o["ref"].index)).correlation)
            lo, hi = np.nanpercentile(draws, [2.5, 97.5])
        rank = {n: pd.Series(np.arange(1, len(v) + 1), index=v.index) for n, v in o.items()}
        for r in o["ref"].index:
            rows.append({"task_type": task, "recipe": r, "rank_ref": int(rank["ref"][r]), "rank_other": int(rank["other"][r]),
                         "median_ref": o["ref"][r], "median_other": o["other"][r], "spearman": rho,
                         "spearman_lo": lo, "spearman_hi": hi,
                         "n_models": e["other"].model.nunique(),
                         "n_targets_ref": e["ref"].key.nunique(), "n_targets_other": e["other"].key.nunique()})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis-dir", type=Path)
    ap.add_argument("--collapsed-dir", type=Path)
    ap.add_argument("--compare", type=Path, nargs=2, metavar=("REF", "OTHER"))
    ap.add_argument("--drop-recipes", nargs="*", default=[])
    ap.add_argument("--common-models", action="store_true")
    ap.add_argument("--bootstrap", type=int, default=0)
    ap.add_argument("--out", type=Path, help="CSV for --compare")
    ap.add_argument("--sers", type=Path, default=REPO_ROOT / "configs/datasets/sers_study1.json")
    ap.add_argument("--out-dir", type=Path, default=None, help="default: the native_effects folder next to <analysis-dir>")
    a = ap.parse_args()
    if a.compare:
        c = compare(*a.compare, a.drop_recipes, a.common_models, a.bootstrap)
        c.to_csv(a.out, index=False)
        for task, g in c.groupby("task_type", sort=False):
            g = g.sort_values("rank_other")
            print(f"{task}: Spearman {g.spearman.iloc[0]:.3f} [{g.spearman_lo.iloc[0]:.2f}, {g.spearman_hi.iloc[0]:.2f}] "
                  f"({g.n_models.iloc[0]} models, {g.n_targets_ref.iloc[0]} / {g.n_targets_other.iloc[0]} targets); "
                  f"other order: " + ", ".join(f"{r.recipe}({r.rank_ref})" for r in g.head(8).itertuples())
                  + f"; none {int(g[g.recipe == 'none'].rank_ref.iloc[0])} -> {int(g[g.recipe == 'none'].rank_other.iloc[0])}", flush=True)
        print(f"-> {a.out}", flush=True)
        return
    out = a.out_dir or a.analysis_dir.parent / "native_effects"
    out.mkdir(parents=True, exist_ok=True)
    sers = set(json.loads(a.sers.read_text())["datasets"])
    E = pair_effects(pd.read_csv(a.analysis_dir / "within_cell_ranks.csv"))
    Ec = pair_effects(pd.read_csv(a.collapsed_dir / "within_cell_ranks.csv"))
    missing = (set(LARGEST) | sers) - set(E["dataset"])
    if missing:
        raise SystemExit(f"datasets not in the benchmark cells: {sorted(missing)}")
    rows, summ = [], []
    for task in ["regression", "classification"]:
        e, ec = E[E.task_type == task], Ec[Ec.task_type == task]
        ref_med, ref_mean = ordering(e, "median"), ordering(e, "target")
        variants = {"median_all": (ordering(e, "median"), ref_med),
                    "median_no_constant": (ordering(ec, "median"), ref_med),
                    "median_no_sers": (ordering(e[~e.dataset.isin(sers)], "median"), ref_med),
                    "median_sers_only": (ordering(e[e.dataset.isin(sers)], "median"), ref_med),
                    "median_no_largest": (ordering(e[~e.dataset.isin(LARGEST)], "median"), ref_med),
                    "mean_target": (ref_mean, ref_mean),
                    "mean_dataset": (ordering(e, "dataset"), ref_mean),
                    "mean_domain": (ordering(e, "domain"), ref_mean)}
        for name, (v, ref) in variants.items():
            if v.empty:
                continue
            s = v.sort_values()
            rows.append(pd.DataFrame({"task_type": task, "ordering": name, "recipe": s.index, "value": s.to_numpy(),
                                      "rank": np.arange(1, len(s) + 1)}))
            summ.append({"task_type": task, "ordering": name, **summarise(v, ref)})
    pd.concat(rows).to_csv(out / "native_orderings.csv", index=False)
    S = pd.DataFrame(summ)
    S.to_csv(out / "native_orderings_summary.csv", index=False)
    print(S.round(3).to_string(index=False), flush=True)
    print(f"-> {out}/native_orderings*.csv", flush=True)


if __name__ == "__main__":
    main()
