#!/usr/bin/env python
"""Microgel fingerprint-region check on the benchmark protocol (ESI ``sec:results_microgel_fp``;
in place of an earlier 80-20 holdout run).

The fingerprint variant ``microgel_size_raw_fingerprint`` was fitted with the main-grid protocol
(first repeat of 3-fold CV, 3 bag folds, 18,000 s, the 14 regression models of study1_active, 26
recipes; PLS with centring only). The global variant ``microgel_size_raw_global`` is a benchmark
target, so its scores come from the main grid's cell file. Both variants have the same 235 rows,
and the folds are checked to be identical (``fold_index_hashes.py --cell-map``).

Per (model, recipe): the fold RMSEs are averaged per variant, as in the main grid, and the change is
the RMSE of the fingerprint input against the global input, in % via the log ratio (negative = the
fingerprint input is better). With one dataset there is no resampling unit for an interval; the
summaries are medians and the number of configurations in which the fingerprint input has the lower RMSE.

Outputs in ``--out-dir``: effects.csv (per model and recipe), by_model.csv, by_recipe.csv, summary.csv.

    python scripts/analyze_microgel_fp_kfold.py \\
        --fp-scores results/region_and_family_checks/microgel_region/fingerprint_{,pls_}fold_scores.csv.gz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GLOBAL, FP = "microgel_size_raw_global__0", "microgel_size_raw_fingerprint__0"
N_MODELS, N_RECIPES, N_FOLDS = 14, 26, 3


def framework_to_model(cells: Path) -> dict[str, str]:
    """Framework name (prefix of the result path, as in the extracted fold scores) -> model key, from the
    main grid's cell file, which has both."""
    c = pd.read_csv(cells, usecols=["model", "rel_path"], low_memory=False).drop_duplicates("model")
    m = dict(zip(c["rel_path"].str.split("/").str[0].str.split("_c1_BAG_L1").str[0], c["model"]))
    assert len(set(m.values())) == len(m), m
    return m


def load(paths: list[Path], key: str, fw_map: dict[str, str] | None = None) -> pd.DataFrame:
    d = pd.concat([pd.read_csv(p, low_memory=False) for p in paths], ignore_index=True)
    if "model" not in d:
        assert set(d["framework"]) <= set(fw_map), set(d["framework"]) - set(fw_map)
        d["model"] = d["framework"].map(fw_map)
    if "err" in d:
        assert d["err"].isna().all(), d.loc[d["err"].notna(), ["model", "recipe", "fold", "err"]]
    d = d[(d["key"] == key) & (d["repeat"] == 0)][["model", "recipe", "fold", "score"]]
    assert not d.duplicated(["model", "recipe", "fold"]).any(), f"duplicate fits for {key}"
    assert d["score"].notna().all(), f"missing scores for {key}"
    return d


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--global-cells", type=Path,
                    default=ROOT / "results/main_grid/fold_scores.csv.gz")
    ap.add_argument("--fp-scores", type=Path, nargs="+", required=True)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results/region_and_family_checks/microgel_region/analysis")
    a = ap.parse_args()

    g = load([a.global_cells], GLOBAL)
    f = load(a.fp_scores, FP, framework_to_model(a.global_cells))
    for name, d in (("global", g), ("fingerprint", f)):
        n = d.groupby(["model", "recipe"]).size()
        assert len(n) == N_MODELS * N_RECIPES and n.eq(N_FOLDS).all(), \
            f"{name}: {len(n)} (model, recipe) cells, fold counts {sorted(n.unique())}"
    assert set(g.model) == set(f.model) and set(g.recipe) == set(f.recipe), \
        (set(g.model) ^ set(f.model), set(g.recipe) ^ set(f.recipe))
    print(f"{len(g)} global and {len(f)} fingerprint fold scores, {g.model.nunique()} models x {g.recipe.nunique()} recipes",
          flush=True)

    j = g.merge(f, on=["model", "recipe", "fold"], suffixes=("_global", "_fp"))
    eff = j.groupby(["model", "recipe"]).agg(rmse_global=("score_global", "mean"),
                                             rmse_fp=("score_fp", "mean")).reset_index()
    eff["log_ratio"] = np.log(eff["rmse_fp"] / eff["rmse_global"])
    eff["chg_pct"] = 100.0 * (np.exp(eff["log_ratio"]) - 1.0)

    def summarise(d: pd.DataFrame) -> pd.Series:
        return pd.Series({"median_chg_pct": 100.0 * (np.exp(d["log_ratio"].median()) - 1.0),
                          "n_configs": len(d), "n_fp_better": int((d.log_ratio < 0).sum())})

    a.out_dir.mkdir(parents=True, exist_ok=True)
    eff.sort_values(["model", "recipe"]).to_csv(a.out_dir / "effects.csv", index=False)
    by_model = eff.groupby("model").apply(summarise, include_groups=False).sort_values("median_chg_pct")
    by_recipe = eff.groupby("recipe").apply(summarise, include_groups=False).sort_values("median_chg_pct")
    by_model.to_csv(a.out_dir / "by_model.csv")
    by_recipe.to_csv(a.out_dir / "by_recipe.csv")
    overall = summarise(eff)
    overall.to_frame("all").T.to_csv(a.out_dir / "summary.csv", index=False)
    print(by_model.round(1).to_string(), flush=True)
    print(f"Overall: median change {overall.median_chg_pct:+.1f}% RMSE over {int(overall.n_configs)} configurations; "
          f"fingerprint input better in {int(overall.n_fp_better)} -> {a.out_dir}", flush=True)


if __name__ == "__main__":
    main()
