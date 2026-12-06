#!/usr/bin/env python3
"""tab:family_recipes (main text): the regression recipe per model family, next to the other
rules of the paper: the family recipe beside its performance, with the rule names used everywhere
else.

Rules, all as change in RMSE against no preprocessing, median over (model, target) pairs, and the
share of pairs worse than no preprocessing (with the dataset-clustered 95% bootstrap
interval of each median, as in Tables 4 and S4/S5, gray where it includes zero; Worse in %):
  global recipe   one recipe for every model: the median rule's (``recipe_rule``) choice over all
                  models and datasets (``native/global_recipe.csv``; ``selection_pairs_regression.csv``
                  column ``global``)
  family recipe   the same rule over the family's models, chosen on the other datasets (``family``);
                  the recipe shown is the choice on all datasets (``family_recipes_by_median.csv``)
  per-task CV     chosen per target inside each training fold (``nested``)
  oracle          best recipe per (model, target), in-sample (``oracle``)
The leave-one-family-out stability (``held_out``) is quoted in the Results text, not in the table.
Reads ``<analysis-dir>/native/``; writes ``tables/family_recipes.tex`` of the paper.

    python scripts/write_family_recipe_table.py --analysis-dir results/main_grid/analysis
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_study1_native_effects as ne  # noqa: E402
from table_align import ALIGN, aligned, span  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

FAMILIES = [("Chemometric", "Chemometric"), ("Kernel methods", r"\acrshort{svm}"),
            ("Tree ensembles", "Tree ensembles"), ("Deep learning", "Deep networks"),
            ("Tabular foundation", r"\acrshortpl{tfm}")]
RULES = ["global", "family", "nested", "oracle"]
MODEL_TEX = {"KNN": r"\acrshort{knn}", "RIDGE": "ridge", "GBM": r"\acrshort{gbm}", "DEEPCNN": "DeepCNN",
             "TABICLV2": "TabICLv2", "PLS": r"\acrshort{pls}", "PCR": r"\acrshort{pcr}", "RF": r"\acrshort{rf}",
             "XGB": r"\acrshort{xgb}", "REZERONET": "ReZeroNet", "TABPFN-V3.5": "TabPFN-3.5",
             "KUMO-TABULAR": "Kumo", "RAMANPFN": "RamanPFN", "SVM": r"\acrshort{svm}"}


def tt(r: str) -> str:
    return r"\texttt{" + r.replace("_", r"\_") + "}"


BOOT = ne.Boot(2000, 20261101)  # as the native analysis (analyze_study1_native_effects defaults)


def med(x: pd.Series) -> float:
    return float(ne.pct(np.nanmedian(x)))


def f1(v: float) -> str:
    return f"{v:+.1f}" if abs(v) >= 0.05 else "0.0"


def num(g: pd.DataFrame, rule: str, bold: bool = False) -> str:
    """Median change in % with its dataset-clustered 95% interval as subscript; gray where the
    interval includes zero, the median in bold if ``bold``."""
    m, lo, hi = ne._conv_ci(np.nanmedian(g[rule]), *BOOT.median(g, rule), "regression")
    return aligned(f1(m), f"[{f1(lo)},\\,{f1(hi)}]", gray=lo <= 0 <= hi, bold=bold)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis-dir", type=Path, default=REPO_ROOT / "results/main_grid/analysis")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results/paper_tables/family_recipes.tex")
    args = ap.parse_args()
    nat = args.analysis_dir.parent / "native_effects"
    P = pd.read_csv(nat / "selection_pairs_regression.csv")
    P["fam"] = P["model"].map(ne.FAMILY)
    fr = pd.read_csv(nat / "family_recipes_by_median.csv").set_index("family")
    assert P[RULES].notna().all().all(), P[RULES].isna().sum()

    def cells(g: pd.DataFrame) -> list[str]:
        deploy = {r: med(g[r]) for r in ("global", "family", "nested")}
        best = min(deploy.values())
        out = []
        for r in ("global", "family", "nested"):
            out += [num(g, r, bold=round(deploy[r], 1) == round(best, 1)), f"{100 * (g[r] > 1e-12).mean():.0f}"]
        return out + [num(g, "oracle")]

    rows, others, deploy = [], [], {}
    for fam, label in FAMILIES:
        g, f = P[P["fam"] == fam], fr.loc[fam]
        deploy[fam] = {r: med(g[r]) for r in ("global", "family", "nested")}
        n = g["model"].nunique()
        c = cells(g)
        rows.append(" & ".join([f"{label} ({n})", *c[:2], tt(f["recipe"]), *c[2:]]) + r" \\")
        if f["models_preferring_other"] != "-":
            for part in f["models_preferring_other"].split("; "):
                m, r = part.split(": ")
                others.append(f"{MODEL_TEX[m]} {tt(r)}")
    # All models: the pooled rows of the selection table (native/selection_rules.csv), so the interval is the one quoted in the Results and the selection table (a
    # bootstrap here would draw another stream: Boot seeds on the values, which the CSV round trip
    # changes in the last bits)
    # The pooled row of each task type closes its block, classification as its own block with the pooled row only
    sel_all = pd.read_csv(nat / "selection_rules.csv")  # holds the nested row too

    def pooled_row(task: str, n_models: int) -> str:
        sel = sel_all[sel_all["task_type"] == task].set_index("rule")
        sign = -1 if task == "regression" else 1  # bold: the largest gain (lowest RMSE change, highest BA change)

        def pooled(rule: str, bold: bool = False) -> str:
            x = sel.loc[rule]
            if task == "regression":
                assert abs(x["median_pct"] - med(P[rule])) < 1e-9, (rule, x["median_pct"], med(P[rule]))
            lo, hi = x["median_lo_pct"], x["median_hi_pct"]
            return aligned(f1(x["median_pct"]), f"[{f1(lo)},\\,{f1(hi)}]", gray=lo <= 0 <= hi, bold=bold)

        pm = {r: sign * round(sel.loc[r, "median_pct"], 1) for r in ("global", "family", "nested")}
        c = []
        for r in ("global", "family", "nested"):
            c += [pooled(r, bold=pm[r] == max(pm.values())), f"{100 * sel.loc[r, 'share_worse_than_none']:.0f}"]
        c.append(pooled("oracle"))
        return " & ".join([f"All models ({n_models})", *c[:2], r"\emph{per family}", *c[2:]]) + r" \\"

    PC = pd.read_csv(nat / "selection_pairs_classification.csv")
    rows += [r"\midrule", pooled_row("regression", P["model"].nunique())]

    g0 = fr["recipe"]
    gr = pd.read_csv(nat / "global_recipe.csv").set_index("task_type")["recipe"]
    glob, glob_cls = tt(gr["regression"]), tt(gr["classification"])
    head = lambda t: r"\multicolumn{17}{@{}l}{\emph{" + t + r"}} \\[0.1em]"  # noqa: E731
    rows = [head(r"Regression: \acrshort{rmse} (\%) $\downarrow$; global recipe " + glob), *rows,
            r"\midrule", head(r"Classification: \acrshort{ba} (pp) $\uparrow$; global recipe " + glob_cls),
            pooled_row("classification", PC["model"].nunique())]
    # per-task CV against the family recipe on the same pairs (from the former selection table's caption)
    vf = pd.read_csv(nat / "rules_vs_family.csv").set_index(["task_type", "rule"])
    vr, vc = vf.loc[("regression", "nested")], vf.loc[("classification", "nested")]
    paired = (r"Per-task \acrshort{cv} against the family recipe on the same pairs: a median of "
              f"{-vr.median_pct:.1f}\\% lower \\acrshort{{rmse}} ({-vr.median_hi_pct:.1f} to {-vr.median_lo_pct:.1f}) and "
              f"{vc.median_pct:.1f}~pp higher \\acrshort{{ba}} ({vc.median_lo_pct:.1f} to {vc.median_hi_pct:.1f}), "
              f"better on {100 * vr.share_better_than_family:.0f}\\% and {100 * vc.share_better_than_family:.0f}\\% of the pairs.")
    cls = sel_all[sel_all["task_type"] == "classification"].set_index("rule")["median_pct"]
    assert cls["nested"] > max(cls["global"], cls["family"]), cls  # the headline says so
    prose = {"Chemometric": "the chemometric models", "Kernel methods": r"the \acrshort{svm}",
             "Tree ensembles": "the tree ensembles", "Deep learning": "the deep networks",
             "Tabular foundation": r"the \acrshortpl{tfm}"}

    def join(xs):
        return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]
    # Per-task CV against the better fixed rule per family; families where a fixed rule does better
    # are named (the deep networks under bc_snv_avgpool).
    exceptions = [f for f, _ in FAMILIES if deploy[f]["nested"] >= min(deploy[f]["global"], deploy[f]["family"])]
    if not exceptions:
        cv = "choosing per task by \\acrshort{cv} beats both the family and the global recipe in every family"
    else:
        parts = [prose[f] + (f", where the global recipe ({glob}) does better" if deploy[f]["global"] <= deploy[f]["family"]
                             else ", where the family recipe does better") for f in exceptions]
        cv = "choosing per task by \\acrshort{cv} beats both the family and the global recipe in every family except " + join(parts)
    if not exceptions:
        headline = (r"Choosing per task by \acrshort{cv} beats both the family and the global recipe in every regression family "
                    r"and over all models in classification.")
    else:
        headline = rf"In regression {cv}; over all models it leads in classification too."
    # models whose own best recipe differs from the family recipe: named in the Results text
    print("models whose best recipe differs from the family recipe: " + ", ".join(others), flush=True)
    tex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\footnotesize",
        r"\caption{\textbf{" + headline + "}",
        r"Rules as in \cref{sec:outcomes}.",
        r"Family recipe: the recipe shown is chosen on all datasets; each dataset is scored with the choice on all other datasets.",
        r"Median: change against no preprocessing, in \% of \acrshort{rmse} or pp of \acrshort{ba}, median over the (model, target) pairs of the family or of all models with its 95\% bootstrap interval; gray where the interval includes zero; bold: the largest gain among the three rules left of the oracle, an upper bound chosen on the test folds.",
        r"Worse: share of pairs worse than no preprocessing.",
        paired + "}",
        r"\label{tab:family_recipes}",
        r"\setlength{\tabcolsep}{4pt}",
        # extra space between the rules; medians in decimal-aligned columns (scripts/table_align.py)
        rf"\begin{{tabular}}{{@{{}}l !{{\hspace{{8pt}}}} {ALIGN}r !{{\hspace{{8pt}}}} l {ALIGN}r !{{\hspace{{8pt}}}} {ALIGN}r !{{\hspace{{8pt}}}} {ALIGN}@{{}}}}",
        r"\toprule",
        r" & \multicolumn{4}{c}{Global recipe} & \multicolumn{5}{c}{Family recipe} & \multicolumn{4}{c}{Per-task \acrshort{cv}} & \multicolumn{3}{c}{Oracle} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-10}\cmidrule(lr){11-14}\cmidrule(lr){15-17}",
        "Family (models) & " + span("Median") + r" & Worse (\%) & Recipe & " + span("Median") + r" & Worse (\%) & "
        + span("Median") + r" & Worse (\%) & " + span("Median") + r" \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
        "",
    ]
    args.out.write_text("\n".join(tex))
    print("\n".join(rows))
    print(f"wrote {args.out}; family recipes: {g0.to_dict()}")


if __name__ == "__main__":
    main()
