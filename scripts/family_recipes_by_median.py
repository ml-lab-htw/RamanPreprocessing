#!/usr/bin/env python3
"""Regression recipe per model family chosen by median RMSE change (tab:family_recipes).

The family recipe is the recipe with the lowest median change in RMSE
against ``none`` over the family's (model, target) pairs, not the highest mean within-model
normalised score (that score is floored at 0, so it rewards recipes that are often the best and
ignores how much worse they are elsewhere; for the deep networks it picked ``gcu``, worse than
``none`` on 45% of pairs).

Tie rule (``recipe_rule.TIE_PTS``): recipes within 1 percentage point of the best median
tie, and ``snv`` wins a tie it is part of, else the cheapest (median training-time multiplier).

Per family it reports the chosen recipe, its median change and share of pairs worse than
``none``, the same for ``snv``, the mean within-model score under ``none`` and under the recipe,
how often the same recipe is chosen when one of the regression dataset families is left out
(``select_recipe_from_descriptors._family``, the two gasoline spectrometers as one family), and the models
whose own median-best recipe differs.

    python scripts/family_recipes_by_median.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_study1_native_effects as ne  # noqa: E402
from recipe_rule import median_rule  # noqa: E402
from select_recipe_from_descriptors import _family  # noqa: E402

FAMILY_ORDER = ["Chemometric", "Kernel methods", "Tree ensembles", "Deep learning", "Tabular foundation"]


def best_by_median(E: pd.DataFrame, cost: pd.Series | None = None) -> str:
    """The median rule (``recipe_rule.median_rule``) on regression pairs."""
    return median_rule(E, "regression", cost)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis-dir", type=Path, default=ne.REPO_ROOT / "results/main_grid/analysis")
    ap.add_argument("--cells", type=Path, default=ne.REPO_ROOT / "results/main_grid/fold_scores.csv.gz")
    ap.add_argument("--native-dir", type=Path, default=ne.REPO_ROOT / "results/main_grid/native_effects")
    ap.add_argument("--out", type=Path, default=None, help="CSV (default: <native-dir>/family_recipes_by_median.csv)")
    args = ap.parse_args()

    cells, cfg, _ = ne.load(args.analysis_dir, args.cells)
    E = ne.effect_matrix(cfg, "regression")                    # (model, dataset, key) x recipe
    model_fam = pd.Series(E.index.get_level_values("model")).map(ne.FAMILY).to_numpy()
    dfam = pd.Series(E.index.get_level_values("dataset")).map(_family).to_numpy()
    units = sorted(set(dfam))
    print(f"{len(E)} regression (model, target) pairs, {E.shape[1]} recipes, {len(units)} dataset families", flush=True)

    eff = pd.read_csv(args.native_dir / "recipe_effects.csv")
    cost = eff[eff.task_type == "regression"].set_index("recipe").time_multiplier
    long = pd.read_csv(args.analysis_dir / "within_cell_ranks.csv")
    long = long[long.task_type == "regression"]

    rows = []
    for fam in FAMILY_ORDER:
        Ef = E[model_fam == fam]
        r = best_by_median(Ef, cost)
        held = sum(best_by_median(Ef[dfam[model_fam == fam] != u], cost) == r for u in units)
        models = sorted(set(Ef.index.get_level_values("model")))
        other = {m: best_by_median(Ef.xs(m, level="model"), cost) for m in models}
        sc = long[long.model.isin(models)].groupby("recipe").within_norm_score.mean()
        row = {"family": fam, "recipe": r, "lowest_median_recipe": Ef.median().idxmin(), "score_none": sc["none"], "score_recipe": sc[r],
               "median_pct": ne.pct(Ef[r].median()), "worse_pct": 100 * float((Ef[r] > 0).mean()),
               "snv_median_pct": ne.pct(Ef["snv"].median()), "snv_worse_pct": 100 * float((Ef["snv"] > 0).mean()),
               "held_out": f"{held}/{len(units)}", "n_pairs": len(Ef),
               "models_preferring_other": "; ".join(f"{m}: {o}" for m, o in other.items() if o != r) or "-"}
        rows.append(row)
        print(f"{fam:20s} {r:18s} median {row['median_pct']:+.1f}% worse {row['worse_pct']:.0f}% | snv "
              f"{row['snv_median_pct']:+.1f}% {row['snv_worse_pct']:.0f}% | score {row['score_none']:.2f}->"
              f"{row['score_recipe']:.2f} | held out {row['held_out']} | other: {row['models_preferring_other']}",
              flush=True)
    out = args.out or args.native_dir / "family_recipes_by_median.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
