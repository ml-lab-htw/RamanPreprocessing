"""Study 1 recipe ordering with and without the datasets the provider had already preprocessed.

For twelve main-grid datasets (``configs/datasets/sample_series.json`` -> ``source_processed``)
``none`` means the provider's preprocessing, not the raw spectrum. Within-model normalised scores
are computed per (model, target) pool, so dropping whole datasets leaves every remaining cell's
score unchanged; the ordering check only re-averages them (as ``sers_sensitivity_study1.py``).
The recipe choices are recomputed on the remaining (model, target) pairs with the lowest-median
rule of the paper (``recipe_rule.median_rule``), training-time multipliers from the full grid.

Outputs (``--out-dir``):
  recipe_means.csv     mean within-model score per task type, subset and recipe
  summary.csv          per task type: dataset/target counts, Spearman of the ordering without the
                       provider-preprocessed datasets against the full one, place of ``none``,
                       top recipe, the six leading recipes and the global recipe per subset
  family_recipes.csv   regression family recipe on all datasets and without them
  repeated_steps.csv   per provider-preprocessed dataset: the median change over the models when a
                       single-step recipe repeats one of the provider's steps (``repeated_by`` in
                       ``--provider``), and the same recipe's median on the other datasets

    python scripts/provider_preprocessed_sensitivity_study1.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_study1_native_effects as ne  # noqa: E402
from family_recipes_by_median import FAMILY_ORDER  # noqa: E402
from recipe_rule import median_rule, points  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
SUBSETS = ["all", "not_preprocessed", "preprocessed"]


def subset(df: pd.DataFrame, name: str, pre: set[str], col: str = "dataset") -> pd.DataFrame:
    ds = df[col] if col in df.columns else df.index.get_level_values(col).to_series(index=df.index)
    return {"all": df, "not_preprocessed": df[~ds.isin(pre)], "preprocessed": df[ds.isin(pre)]}[name]


def latex_table(R: pd.DataFrame) -> str:
    """Tabular of tab:provider_preprocessing: one row per dataset, the repeated recipes and their median change."""
    def tt(x: str) -> str:
        return "\\texttt{" + x.replace("_", "\\_") + "}"

    def fmt(v: float, task: str) -> str:
        v = 0.0 if abs(v) < 0.05 else v
        num = "0.0" if v == 0 else f"{v:+.1f}".replace("-", "$-$")
        return num + ("\\%" if task == "regression" else "~pp")

    lines = []
    for (task, d), g in R.groupby(["task_type", "dataset"], sort=False):
        steps = (g["provider_steps"].iloc[0].replace("cm^-1", "cm$^{-1}$").replace("850-1800", "850--1800")
                 .replace("382-1792", "382--1792").replace("Savitzky-Golay", "\\acrshort{sg}")
                 .replace("SNV", "\\acrshort{snv}").replace("AsLS", "\\acrshort{asls}")
                 .replace("[0, 1]", "$[0, 1]$").replace("lambda 1e5, p 0.01", "$\\lambda = 10^5$, $p = 0.01$"))
        eff = "; ".join(f"{tt(r.recipe)} {fmt(r.median_change, task)}" for r in g.itertuples())
        lines.append(f"{tt(d)} & {steps} & {eff} \\\\")
    head = ("\\begin{tabularx}{\\textwidth}{@{}l>{\\raggedright\\arraybackslash}Xl@{}}\n\\toprule\n"
            "Dataset & Provider preprocessing & Repeated step: median change \\\\\n\\midrule\n")
    return head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabularx}\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis-dir", type=Path, default=REPO_ROOT / "results/main_grid/analysis")
    ap.add_argument("--cells", type=Path, default=REPO_ROOT / "results/main_grid/fold_scores.csv.gz")
    ap.add_argument("--native-dir", type=Path, default=REPO_ROOT / "results/main_grid/native_effects")
    ap.add_argument("--series", type=Path, default=REPO_ROOT / "configs/datasets/sample_series.json")
    ap.add_argument("--provider", type=Path, default=REPO_ROOT / "configs/datasets/provider_preprocessing.json")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results/main_grid/provider_preprocessed_sensitivity")
    ap.add_argument("--table", type=Path, default=None,
                    help="Also write the LaTeX table of the provider steps and repeated-step effects here")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)

    pre = set(json.loads(a.series.read_text())["source_processed"])
    provider = json.loads(a.provider.read_text())["datasets"]
    assert set(provider) == pre, "provider_preprocessing.json and sample_series.json list different datasets"
    long = pd.read_csv(a.analysis_dir / "within_cell_ranks.csv")
    _, cfg, _ = ne.load(a.analysis_dir, a.cells)
    eff = pd.read_csv(a.native_dir / "recipe_effects.csv")
    assert pre <= set(long["dataset"]), f"not in the grid: {sorted(pre - set(long['dataset']))}"

    means, summary = [], []
    for task, sub in long.groupby("task_type"):
        cost = eff[eff.task_type == task].set_index("recipe").time_multiplier
        E = ne.effect_matrix(cfg, task)
        m = {k: subset(sub, k, pre).groupby("recipe")["within_norm_score"].mean() for k in SUBSETS}
        rec = {"task_type": task}
        for k in SUBSETS:
            s = subset(sub, k, pre)
            means.append(m[k].rename("mean_within_norm").reset_index().assign(task_type=task, subset=k))
            order = m[k].sort_values(ascending=False)
            rec |= {f"n_datasets_{k}": s["dataset"].nunique(), f"n_targets_{k}": s["key"].nunique(),
                    f"none_place_{k}": int((m[k] > m[k]["none"]).sum()) + 1, f"top_recipe_{k}": order.index[0],
                    f"top6_{k}": " ".join(order.index[:6]),
                    f"global_recipe_{k}": median_rule(subset(E, k, pre), task, cost)}
        rec["spearman_all_vs_not_preprocessed"] = spearmanr(
            m["all"], m["not_preprocessed"].reindex(m["all"].index)).correlation
        rec["top6_shared"] = len(set(rec["top6_all"].split()) & set(rec["top6_not_preprocessed"].split()))
        summary.append(rec)

    E = ne.effect_matrix(cfg, "regression")
    cost = eff[eff.task_type == "regression"].set_index("recipe").time_multiplier
    fam = pd.Series(E.index.get_level_values("model")).map(ne.FAMILY).to_numpy()
    fam_rows = [{"family": f, **{k: median_rule(subset(E[fam == f], k, pre), "regression", cost)
                                 for k in ["all", "not_preprocessed"]}} for f in FAMILY_ORDER]

    rep = []
    for task in ["regression", "classification"]:
        E = ne.effect_matrix(cfg, task)
        P = pd.DataFrame(points(E.to_numpy(), task), index=E.index, columns=E.columns)
        P = P if task == "regression" else -P  # % RMSE (lower better) or pp balanced accuracy (higher better)
        ds = P.index.get_level_values("dataset")
        for d in sorted(set(ds) & pre):
            for r in provider[d]["repeated_by"]:
                x = P.loc[ds == d, r]
                rep.append({"task_type": task, "dataset": d, "provider_steps": provider[d]["steps"], "recipe": r,
                            "median_change": x.median(), "n_models": len(x),
                            "n_models_within_0_1": int((x.abs() < 0.1).sum()),  # % RMSE or pp; rounding-level change
                            "median_change_not_preprocessed": P.loc[~ds.isin(pre), r].median()})
    R = pd.DataFrame(rep)
    R.to_csv(a.out_dir / "repeated_steps.csv", index=False)
    if a.table is not None:
        a.table.write_text(latex_table(R))
        print(f"-> {a.table}", flush=True)

    pd.concat(means).to_csv(a.out_dir / "recipe_means.csv", index=False)
    S = pd.DataFrame(summary)
    S.to_csv(a.out_dir / "summary.csv", index=False)
    F = pd.DataFrame(fam_rows)
    F.to_csv(a.out_dir / "family_recipes.csv", index=False)
    print(S.T.to_string())
    print(F.to_string(index=False))
    print(R.drop(columns="provider_steps").round(2).to_string(index=False))
    print(f"-> {a.out_dir}", flush=True)


if __name__ == "__main__":
    main()
