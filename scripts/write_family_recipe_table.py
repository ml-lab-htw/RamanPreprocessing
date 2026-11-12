#!/usr/bin/env python3
"""tab:family_recipes (main text): the regression recipe per model family, next to the other
rules of the paper.

Rules, all as change in RMSE against no preprocessing, median over (model, target) pairs, and the
share of pairs worse than no preprocessing:
  global recipe   one recipe for every model: the median rule's (``recipe_rule``) choice over all
                  models and datasets (``native_effects/global_recipe.csv``; ``selection_pairs_regression.csv``
                  column ``global``)
  family recipe   the same rule over the family's models, chosen on the other datasets (``family``);
                  the recipe shown is the choice on all datasets (``family_recipes_by_median.csv``)
  per-task CV     chosen per target inside each training fold (``nested``)
  oracle          best recipe per (model, target), in-sample (``oracle``)
Stable: how often the family's choice stays the same when one of the dataset families
(``select_recipe_from_descriptors._family``) is left out. Reads ``results/main_grid/native_effects/``.

    python scripts/write_family_recipe_table.py --out <new file>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_study1_native_effects as ne  # noqa: E402
from recipe_rule import TIE_PTS  # noqa: E402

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


def med(x: pd.Series) -> float:
    return float(ne.pct(np.nanmedian(x)))


def num(v: float, bold: bool = False) -> str:
    s = f"{v:+.1f}".replace("-", "$-$").replace("+", "$+$") if abs(v) >= 0.05 else "0.0"
    return rf"\textbf{{{s}}}" if bold else s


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
            out += [num(deploy[r], bold=deploy[r] <= best + TIE_PTS), f"{int((g[r] > 1e-12).sum())}\\,/\\,{len(g)}"]
        return out + [num(med(g["oracle"]))]

    rows, others, deploy = [], [], {}
    for fam, label in FAMILIES:
        g, f = P[P["fam"] == fam], fr.loc[fam]
        deploy[fam] = {r: med(g[r]) for r in ("global", "family", "nested")}
        n = g["model"].nunique()
        c = cells(g)
        rows.append(" & ".join([f"{label} ({n})", *c[:2], tt(f["recipe"]), *c[2:], f["held_out"].replace("/", r"\,/\,")]) + r" \\")
        if f["models_preferring_other"] != "-":
            for part in f["models_preferring_other"].split("; "):
                m, r = part.split(": ")
                others.append(f"{MODEL_TEX[m]} {tt(r)}")
    c = cells(P)
    rows += [r"\midrule", " & ".join([f"All models ({P['model'].nunique()})", *c[:2], r"\emph{per family}", *c[2:], ""]) + r" \\"]

    g0 = fr["recipe"]
    glob = tt(pd.read_csv(nat / "global_recipe.csv").set_index("task_type").loc["regression", "recipe"])
    n_fam = {int(h.split("/")[1]) for h in fr["held_out"]}
    assert len(n_fam) == 1, n_fam
    n_fam = n_fam.pop()
    # The caption's headline, from the numbers (negative = better).
    prose = {"Chemometric": "the chemometric models", "Kernel methods": r"the \acrshort{svm}",
             "Tree ensembles": "the tree ensembles", "Deep learning": "the deep networks",
             "Tabular foundation": r"the \acrshortpl{tfm}"}
    fam_wins = [prose[f] for f, _ in FAMILIES if deploy[f]["family"] < deploy[f]["global"]]
    assert fam_wins, "the family recipe beats the global recipe in no family"
    fam_wins = fam_wins[0] if len(fam_wins) == 1 else ", ".join(fam_wins[:-1]) + " and " + fam_wins[-1]
    if not all(d["nested"] < min(d["global"], d["family"]) for d in deploy.values()):
        raise SystemExit(f"per-task CV does not beat both fixed rules in every family: {deploy}")
    small = max(-min(deploy[f]["global"], deploy[f]["family"]) for f in ("Deep learning", "Tabular foundation"))
    headline = (rf"In regression the family recipe beats the global recipe for {fam_wins}, choosing per task by "
                rf"cross-validation beats both in every family, and for the deep networks and the \acrshortpl{{tfm}} "
                rf"no fixed recipe lowers the error by more than about {round(small):d}\%.")
    tex = [
        r"\begin{table*}[tbp]",
        r"\centering",
        r"\footnotesize",
        r"\caption{\textbf{" + headline + "}",
        r"Rules as in \cref{sec:outcomes}.",
        rf"Global recipe: {glob} for every model, chosen over all models and datasets.",
        r"Family recipe: chosen over the family's models, scored on each dataset after being chosen on all other datasets (leave one dataset out, so variants of the same sample set stay in the choosing set; on all datasets it is the recipe shown).",
        r"Per-task \acrshort{cv}: chosen per target inside each training fold.",
        r"Oracle: best recipe per (model, target), chosen in-sample, the ceiling.",
        r"$\Delta$\acrshort{rmse}: relative change in \acrshort{rmse} against no preprocessing in \%, median over the (model, target) pairs (negative = better; bold: best usable rule and any within one point of it).",
        r"Worse: (model, target) pairs with higher \acrshort{rmse} than no preprocessing, of all pairs of the family.",
        rf"Stable: runs, of {n_fam} that each leave one dataset family out, that choose the same family recipe.",
        "Models whose own choice differs: " + ", ".join(others) + ".}",
        r"\label{tab:family_recipes}",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}l rr l rr rr r r@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Global recipe (" + glob + r")} & \multicolumn{3}{c}{Family recipe} & \multicolumn{2}{c}{Per-task \acrshort{cv}} & Oracle & \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-8}\cmidrule(lr){9-9}",
        r"Family (models) & $\Delta$\acrshort{rmse} & Worse & Recipe & $\Delta$\acrshort{rmse} & Worse & $\Delta$\acrshort{rmse} & Worse & $\Delta$\acrshort{rmse} & Stable \\",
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
