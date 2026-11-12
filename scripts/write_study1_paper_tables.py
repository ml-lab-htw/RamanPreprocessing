#!/usr/bin/env python3
r"""Main-grid LaTeX tables of the paper from one ``analyze_prep_effects_kfold.py`` output directory.

Writes, into ``results/paper_tables/`` (or ``--out-dir``):

  study1_recipe_ranks.tex             recipe summary, regression and classification: normalised
                                      score and native-unit change (needs ``<analysis>/native``)
  oracle_vs_used_regression.tex       selection tiers per model, regression
  oracle_vs_used_classification.tex   selection tiers per model, classification (balanced accuracy)

The bodies come entirely from ``recipe_summary.csv``, ``oracle_vs_used.csv``,
``heldout_fixed_best.csv`` and ``within_model_summary.csv``; the captions are fixed text with the
computed parts (runner-up recipes, held-out split sizes, the unit of the bootstrap) filled in.
``--unit series`` words the captions for a run with ``--series-map`` (sample series as the
independence unit), ``--unit dataset`` for one without.

    python scripts/write_study1_paper_tables.py \
        --analysis-dir results/main_grid/analysis --unit dataset
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from recipe_rule import TIE_PTS, median_points  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

MODEL_ORDER = ["PLS", "PCR", "RIDGE", "KNN", "PCALDA", "SVM", "RF", "GBM", "XGB", "DEEPCNN", "REZERONET",
               "TABPFN-V3.5", "TABICLV2", "KUMO-TABULAR", "RAMANPFN"]
FAMILY_LABEL = {"Chemometric": "Chemometric", "Kernel methods": "Kernel", "Tree ensembles": "Tree ensembles",
                "Deep learning": "Deep learning", "Tabular foundation": r"\acrshort{tfm}"}
EXTRA_FAMILIES = {"TABPFN-V3.5": "Tabular foundation", "KUMO-TABULAR": "Tabular foundation",
                  "TABICLV2": "Tabular foundation"}


def _tt(recipe: str) -> str:
    return r"\texttt{" + recipe.replace("_", r"\_") + "}"


def _num(x: float, nd: int = 2) -> str:
    # A lower bound of -0.00 keeps its sign (as in the paper): it marks an interval reaching zero.
    return f"{x:.{nd}f}"


def _ci(point: float, lo: float, hi: float, nd: int = 2, bold: bool = False, mark: str = "") -> str:
    p = _num(point, nd)
    p = r"\mathbf{" + p + "}" if bold else p
    if pd.isna(lo) or pd.isna(hi):
        return f"${p}{mark}$" if mark else (r"\textbf{" + _num(point, nd) + "}" if bold else _num(point, nd))
    return f"${p}_{{[{_num(lo, nd)},\\,{_num(hi, nd)}]}}{mark}$"


def _plain(x: float, nd: int, bold: bool) -> str:
    s = _num(x, nd) if nd else f"{x:.0f}"
    return r"\textbf{" + s + "}" if bold else s


def _is_best(values: pd.Series, higher: bool, nd: int) -> pd.Series:
    r = values.round(nd)
    return r == (r.max() if higher else r.min())


def _top_group(analysis: Path, task: str) -> set[str]:
    """Recipes not separated from the best-ranked one (Nemenyi, (model, target) blocks)."""
    cd = pd.read_csv(analysis / "cd_friedman_nemenyi.csv")
    row = cd[(cd["task_type"] == task) & (cd["blocking"] == "model_target")].iloc[0]
    return set(str(row["top_group"]).split(";"))


def _pct(x: float) -> str:
    # Signed whole percent; a bound that rounds to zero keeps its sign (-0 / +0), as elsewhere.
    return f"{x:+.0f}"


def _pp(x: float) -> str:
    # Signed percentage points of balanced accuracy, one decimal.
    return f"{x:+.1f}"


FMT = {"regression": _pct, "classification": _pp}


def recipe_table(analysis: Path, unit: str) -> str:
    """Main-text recipe summary, regression and classification: normalised score (headline) and the
    native-unit change against none from ``native_effects/recipe_effects.csv``."""
    r = pd.read_csv(analysis / "recipe_summary.csv")
    r = r[r["agg_level"] == "target"].set_index(["task_type", "recipe"])
    nat = pd.read_csv(analysis.parent / "native_effects" / "recipe_effects.csv").set_index(["task_type", "recipe"])
    strata = ["regression", "classification"]
    order = r.loc["regression"].sort_values("within_norm_score", ascending=False).index.tolist()
    top = {t: _top_group(analysis, t) for t in strata}
    rows = []
    for rec in order:
        cells = [_tt(rec)]
        for t in strata:
            s = r.loc[(t, rec)]
            mark = r"^{*}" if rec in top[t] else ""
            cells.append(_ci(s["within_norm_score"], s["within_norm_score_ci_low"],
                             s["within_norm_score_ci_high"], 2, False, mark))
            if rec == "none":
                cells += ["--", "--", "--"]
                continue
            n, f = nat.loc[(t, rec)], FMT[t]
            cells.append(f"${f(n['dsw_pct'])}_{{[{f(n['dsw_lo_pct'])},\\,{f(n['dsw_hi_pct'])}]}}$")
            cells.append(f"${f(n['median_pct'])}$")
            cells.append(f"{100 * n['share_5pct_better']:.0f}/{100 * n['share_5pct_worse']:.0f}")
        rows.append(" & ".join(cells) + r" \\")
    return "\n".join([
        r"\begin{table*}[tbp]",
        r"\centering",
        r"\renewcommand{\baselinestretch}{1}\footnotesize",
        r"\caption{\textbf{In regression nine recipes score clearly above no preprocessing, led by five with overlapping intervals; in classification no recipe's interval lies entirely above that of no preprocessing; in neither task type does one recipe stand out as best.}",
        r"Recipes ending in \acrshort{snv} lead in both task types; training times relative to \texttt{none} are in \cref{fig:effect_map}.",
        r"Score: mean within-model normalised score (\cref{sec:outcomes}); $^{*}$: not separated from the best-ranked recipe by the Nemenyi test; $\Delta$: change against \texttt{none}, mean over targets; Med.: median over (model, target) pairs; $\pm$: share of pairs at least 5\% or 2\,pp better / worse than \texttt{none}; subscripts: 95\% bootstrap intervals; rows sorted by regression score.}",
        r"\label{tab:study1_recipe_ranks}",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}lllll@{\hspace{18pt}}llll@{}}",
        r"\toprule",
        r" & \multicolumn{4}{c}{Regression (\acrshort{rmse})} & \multicolumn{4}{c}{Classification (balanced accuracy)} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        r"Recipe & Score $\uparrow$ & $\Delta$ (\%) $\downarrow$ & Med. & $\pm5\%$ & Score $\uparrow$ & $\Delta$ (pp) $\uparrow$ & Med. & $\pm2$\,pp \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
        "",
    ])


def _runner_ups(analysis: Path, task: str, tiers: pd.DataFrame, names: dict) -> tuple[set, str]:
    """Models whose best recipe (median rule) has a runner-up within ``TIE_PTS`` points of its
    median change against ``none``; the closest such runner-up per model."""
    w = pd.read_csv(analysis / "within_cell_ranks.csv")
    w = w[w["task_type"] == task]
    marked, parts = set(), {}
    for _, row in tiers.iterrows():
        W = w[w["model"] == row["model"]].pivot_table(index="key", columns="recipe", values="score")
        E = (-(W.sub(W["none"], axis=0)) if task != "regression" else np.log(W.div(W["none"], axis=0)))
        med = median_points(E.drop(columns="none"), task)
        chosen = row["fixed_best_recipe"]
        close = med.drop(chosen)
        close = close[(close - med[chosen]).abs() <= TIE_PTS + 1e-12].sort_values()
        if len(close):
            marked.add(row["model"])
            parts.setdefault(close.index[0], []).append("ridge" if row["model"] == "RIDGE" else names[row["model"]])
    text = ", ".join(f"{_tt(r)} for {' and '.join(ms) if len(ms) <= 2 else ', '.join(ms[:-1]) + ' and ' + ms[-1]}"
                     for r, ms in parts.items())
    return marked, text


def tier_table(analysis: Path, task: str, unit: str) -> str:
    names = {k: v for k, v in json.loads((REPO_ROOT / "configs" / "model_display_names.json").read_text()).items()
             if not k.startswith("_")}
    names.update(SHORT_MODEL)  # LaTeX labels: abbreviations through the glossaries package
    fams = {k: v["family"] for k, v in json.loads((REPO_ROOT / "configs/models/model_metadata.json").read_text()).items()}
    fams.update(EXTRA_FAMILIES)
    o = pd.read_csv(analysis / "oracle_vs_used.csv")
    o = o[o["task_type"] == task].set_index("model")
    # Halves of whole dataset families.
    h = pd.read_csv(analysis / "heldout_fixed_best_family.csv")
    h = h[(h["task_type"] == task) & (h["model"] != "__mean_over_models__")].set_index("model")
    models = [m for m in MODEL_ORDER if m in o.index]
    o = o.loc[models].reset_index()
    o = o.join(h[["heldout_gain_global_norm_mean", "heldout_gain_global_norm_p2.5",
                  "heldout_gain_global_norm_p97.5", "n_select_datasets", "n_units"]], on="model")
    marked, runner_text = _runner_ups(analysis, task, o, names)
    cols = {"used_within_norm": 2, "fixed_best_within_norm": 2, "used_global_norm": 2, "fixed_best_global_norm": 2,
            "oracle_global_norm": 2, "gain_global_norm": 2, "heldout_gain_global_norm_mean": 2}
    best = {c: _is_best(o[c], True, nd) for c, nd in cols.items()}
    rows, last_family = [], None
    for i, r in o.iterrows():
        fam = FAMILY_LABEL[fams[r["model"]]]
        cells = [fam if fam != last_family else "", names[r["model"]],
                 _tt(r["fixed_best_recipe"]) + (r"$^{\dagger}$" if r["model"] in marked else ""),
                 _plain(r["used_within_norm"], 2, best["used_within_norm"][i]),
                 _plain(r["fixed_best_within_norm"], 2, best["fixed_best_within_norm"][i])]
        for c in ["used_global_norm", "fixed_best_global_norm", "oracle_global_norm"]:
            cells.append(_ci(r[c], r[f"{c}_ci_low"], r[f"{c}_ci_high"], 2, best[c][i]))
        cells.append(_ci(r["gain_global_norm"], r["gain_global_norm_ci_low"], r["gain_global_norm_ci_high"], 2,
                         best["gain_global_norm"][i]))
        cells.append(_ci(r["heldout_gain_global_norm_mean"], r["heldout_gain_global_norm_p2.5"],
                         r["heldout_gain_global_norm_p97.5"], 2, best["heldout_gain_global_norm_mean"][i]))
        rows.append(" & ".join(cells) + r" \\")
        last_family = fam
    n_units = int(o["n_units"].iloc[0])
    n_sel, n_eval = n_units // 2, n_units - n_units // 2
    n_sel_ds = float(o["n_select_datasets"].iloc[0])
    word = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}
    sel = word.get(n_sel, str(n_sel))
    ev = word.get(n_eval, str(n_eval))
    u = f"dataset families ({n_sel_ds:.0f} datasets on average)"
    # Held-out lower percentiles printed as 0.00: say which are slightly positive, not exactly zero.
    p25 = o.set_index("model")["heldout_gain_global_norm_p2.5"]
    # The headline lists come from the data (a hand-written list went stale once).
    stable = [names[m] for m in models if p25[m] > 0]
    gain_lo = o.set_index("model")["gain_global_norm_ci_low"]
    insample_clear = [names[m] for m in models if gain_lo[m] > 0]
    def _join(xs: list[str]) -> str:
        return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]
    shown_zero = p25[p25.round(2).abs() == 0]
    pos = [f"{names[m]} ({v:.3f})" for m, v in shown_zero.items() if v > 0]
    near_zero = (" A held-out lower percentile printed as 0.00 is exactly zero except for "
                 + ", ".join(pos) + "." if pos and len(pos) < len(shown_zero) else "")
    if task == "regression":
        runner = (f"$^{{\\dagger}}$Runner-up within one point of the chosen recipe in median change against no preprocessing in \\% \\acrshort{{rmse}}: {runner_text}.\n" if runner_text
                  else "No model's best recipe has a runner-up within one point.\n")
        caption = [
            (r"\caption{\textbf{In regression a fixed recipe improves on no preprocessing for most models, but on datasets not used to choose it the gain in global score stays clearly positive only for "
             + _join(stable) + ".}" if stable else
             r"\caption{\textbf{In regression a fixed recipe improves on no preprocessing for most models, but on datasets not used to choose it no model keeps a clearly positive gain in global score.}"),
            r"Choosing the recipe per target (oracle) would gain much more, but this tier is chosen with hindsight and measures the room for adaptation, not a usable rule.",
            r"Used: \texttt{none}; model's best (the recipe chosen for the model on all datasets, in-sample) and oracle as in \cref{sec:outcomes}; Within, Global: within-model and global normalised scores; Gain: model's best minus used global score, negative where the median change in the model's own metric and the global score disagree.",
            f"Held-out: gain when the recipe is chosen on {sel} random {u} and scored on the other {ev} families (mean over 200 splits; subscripts: 2.5th--97.5th percentiles); other subscripts: 95\\% bootstrap intervals, which need not contain the point estimate.{near_zero}",
            r"Bold: best value per column.",
            runner.rstrip("\n").rstrip(".") + ".}",
        ]
    else:
        runner = (f"$^{{\\dagger}}$Runner-up within one point of the chosen recipe in median change against no preprocessing in percentage points of balanced accuracy: {runner_text}" if runner_text
                  else "No model's best recipe has a runner-up within one point")
        caption = [
            (r"\caption{\textbf{In classification a fixed recipe raises the global score of most models in-sample, but on datasets not used to choose it "
             + (f"only {_join(stable)} keep" + ("s" if len(stable) == 1 else "") + " a clearly positive gain.}" if stable
                else "no model keeps a clearly positive gain.}")),
            (r"With \numStudyOneClsDatasets{} datasets the in-sample gain intervals of all models but "
             + _join(insample_clear) + " reach zero." if insample_clear else
             r"With \numStudyOneClsDatasets{} datasets the in-sample gain interval of every model reaches zero."),
            f"Columns and markers as in \\cref{{tab:oracle_vs_used_regression}}, with {sel} of {n_units} dataset families ({n_sel_ds:.1f} datasets on average) on the selection side of the held-out check.{near_zero}",
            runner.rstrip(".") + ".}",
        ]
    return "\n".join([
        r"\begin{table*}[tbp]",
        r"\centering",
        r"\renewcommand{\baselinestretch}{1}\footnotesize",
        *caption,
        rf"\label{{tab:oracle_vs_used_{'regression' if task == 'regression' else 'classification'}}}",
        r"\setlength{\tabcolsep}{3pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}llllllllll@{}}",
        r"\toprule",
        r" & & & \multicolumn{2}{c}{Within} & \multicolumn{3}{c}{Global} & & \\",
        r"\cmidrule(lr){4-5}\cmidrule(lr){6-8}",
        r"Family & Model & Model's best recipe & Used $\uparrow$ & Best $\uparrow$ & Used $\uparrow$ & Best $\uparrow$ & Oracle $\uparrow$ & Gain $\uparrow$ & Held-out $\uparrow$ \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
        "",
    ])

SHORT_MODEL = {"TABPFN-V3.5": "TabPFN-3.5", "TABICLV2": "TabICLv2", "KUMO-TABULAR": "Kumo",
               "RAMANPFN": "RamanPFN", "DEEPCNN": "DeepCNN", "REZERONET": "ReZeroNet", "PCALDA": "PCA-LDA",
               "RIDGE": "Ridge", "KNN": r"\acrshort{knn}", "PLS": r"\acrshort{pls}", "PCR": r"\acrshort{pcr}",
               "SVM": r"\acrshort{svm}", "RF": r"\acrshort{rf}", "GBM": r"\acrshort{gbm}", "XGB": r"\acrshort{xgb}"}
SHORT_MODEL["PCALDA"] = r"\acrshort{pcalda}"


def _pci(row, prefix: str, f=_pct) -> str:
    return (f"${f(row[prefix + 'dsw_pct'])}_{{[{f(row[prefix + 'dsw_lo_pct'])},\\,"
            f"{f(row[prefix + 'dsw_hi_pct'])}]}}$")


def _global_recipes(analysis: Path) -> dict[str, str]:
    """The paper's global recipe per task type (``native_effects/global_recipe.csv``, the median rule)."""
    return pd.read_csv(analysis.parent / "native_effects" / "global_recipe.csv").set_index("task_type")["recipe"].to_dict()


def native_model_table(analysis: Path) -> str:
    """ESI: per-model change against none in native units under six selection rules."""
    g = pd.read_csv(analysis.parent / "native_effects" / "model_gains.csv")
    glob = _global_recipes(analysis)
    out = []
    for task, unit in [("regression", r"\acrshort{rmse}, \%"), ("classification", "balanced accuracy, pp")]:
        t = g[(g["task_type"] == task) & ~g["model"].str.startswith("[")].set_index("model")
        rows, f = [], FMT[task]
        for m in [x for x in MODEL_ORDER if x in t.index]:
            r = t.loc[m]
            fb = r["fixed_best_recipe"]
            med = lambda rule: f"${f(r[rule + '_median_pct'])}$"  # noqa: E731
            # Usable rules first, then the optimistic ones (in-sample or fold overlap;
            # a median for every rule, two folds grouped with the oracle).
            rows.append(" & ".join([SHORT_MODEL[m], med("global"), _pci(r, "global_", f),
                                    med("family"), _pci(r, "family_", f), med("transferred"), _pci(r, "transferred_", f),
                                    med("nested"), _pci(r, "nested_", f),
                                    _tt(fb), med("fixed_best"), _pci(r, "fixed_best_", f),
                                    med("per_task"), med("oracle")]) + r" \\")
        out.append((task, rf"{unit}; global recipe {_tt(glob[task])}", rows))
    reg_nested = g[g["task_type"] == "regression"].set_index("model")["nested_median_pct"]
    lines = [r"\begin{table*}[tbp]", r"\centering",
             r"\renewcommand{\baselinestretch}{1}\footnotesize",
             (r"\caption{\textbf{Preprocessing helps the classical models far more than the strongest \acrshortpl{tfm}: chosen per task by cross-validation, a recipe lowers the regression error by a median of "
              + f"{-reg_nested['RF']:.0f}\\% for \\acrshort{{rf}} and {-reg_nested['PLS']:.0f}\\% for \\acrshort{{pls}}, "
              + f"but by at most {math.ceil(max(-reg_nested['KUMO-TABULAR'], -reg_nested['RAMANPFN'])):.0f}\\% for Kumo and RamanPFN.}}"),
             r"In classification the \acrshort{svm} gains most and the deep networks and \acrshortpl{tfm} least; in regression the family recipe, chosen on the other datasets, keeps nearly all of the gain of each model's best recipe chosen in-sample.",
             r"Change against \texttt{none} per model in \acrshort{rmse} (\%, negative = better) or balanced accuracy (percentage points, positive = better) under the rules of \cref{sec:outcomes}: global recipe = chosen over all models and datasets of the task type; model's best = the recipe chosen for the model on all datasets, in-sample; family recipe and per-model recipe = chosen over the family's or the model's pairs on the other datasets; per-task \acrshort{cv} = chosen per target by the bagged validation score inside each training fold, never using the test fold; two folds = chosen on two folds of a target and scored on the third; oracle = best recipe per (model, target), in-sample.",
             r"Model's best, two folds and oracle are optimistic: chosen in-sample or on folds whose models were trained on the scored spectra.",
             r"Med.: median over (model, target) pairs; Mean: mean over targets with 95\% bootstrap interval.}",
             r"\label{tab:native_model_gains}", r"\setlength{\tabcolsep}{3pt}", r"\resizebox{\linewidth}{!}{%",
             r"\begin{tabular}{@{}lllllllll|llllll@{}}", r"\toprule",
             r" & \multicolumn{8}{c|}{Usable} & \multicolumn{5}{c}{Optimistic} \\",
             r" & \multicolumn{2}{c}{Global} & \multicolumn{2}{c}{Family} & \multicolumn{2}{c}{Per-model} & \multicolumn{2}{c|}{Per-task \acrshort{cv}} & \multicolumn{3}{c}{Model's best} & Two folds & Oracle \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-12}\cmidrule(lr){13-13}\cmidrule(l){14-14}",
             r"Model & Med. & Mean & Med. & Mean & Med. & Mean & Med. & Mean & Recipe & Med. & Mean & Med. & Med. \\"]
    for task, unit, rows in out:
        lines += [r"\midrule", rf"\multicolumn{{14}}{{@{{}}l}}{{\emph{{{task.capitalize()} ({unit})}}}} \\", *rows]
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}", ""]
    return "\n".join(lines)


def selection_rules_table(analysis: Path) -> str:
    """ESI: the selection rules pooled over models, with per-task CV (``nested``)."""
    r = pd.read_csv(analysis.parent / "native_effects" / "selection_rules.csv")
    nest = pd.read_csv(analysis.parent / "native_effects" / "nested_selection.csv")
    glob = _global_recipes(analysis)
    names = [("global", f"Global recipe ({_tt(glob['regression'])} / {_tt(glob['classification'])})"),
             ("family", "Family recipe, chosen on the other datasets"),
             ("family_related_out", "Family recipe, related datasets also held out"),
             ("transferred", "Per-model recipe, chosen on the other datasets"),
             ("transferred_related_out", "Per-model recipe, related datasets also held out"),
             ("nested", "Per-task \\acrshort{cv}"),
             None,
             ("fixed_native_insample", "Model's best recipe, in-sample"),
             ("per_task", "Per task, chosen on two folds, scored on the third"),
             ("oracle", "Oracle, in-sample")]
    rows = []
    for item in names:
        if item is None:  # optimistic rules below
            rows += [r"\midrule", r"\multicolumn{7}{@{}l}{\emph{Optimistic: chosen in-sample or on folds whose models were trained on the scored spectra}} \\"]
            continue
        key, label = item
        cells = [label]
        for task in ["regression", "classification"]:
            src = nest if key == "nested" else r
            x = src[(src["task_type"] == task) & (src["rule"] == key)].iloc[0]
            cells += [f"${FMT[task](x['median_pct'])}$", _pci(x, "", FMT[task]),
                      f"{100 * x['share_worse_than_none']:.0f}"]
        rows.append(" & ".join(cells) + r" \\")
    return "\n".join([
        r"\begin{table*}[tbp]", r"\centering",
        r"\footnotesize",
        r"\caption{\textbf{Choosing the recipe per task by cross-validation gains more than any fixed recipe, in regression about 1.6 times as much as the global recipe, and it is worse than \texttt{none} on fewer model--task pairs.}",
        r"The choice on two folds gains a little more in regression, but the models that choose it were trained partly on the spectra of the fold it is scored on.",
        r"Change against \texttt{none}, pooled over models, in \acrshort{rmse} (negative = better) and balanced accuracy (positive = better); rules as in \cref{sec:outcomes}.",
        r"Med.: median over (model, target) pairs; Mean: mean over targets with 95\% bootstrap interval; Worse: share of pairs worse than \texttt{none} (\%); related datasets: instrument, substrate and acquisition variants of one sample set, held out together.}",
        r"\label{tab:selection_rules}", r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}lllrlllr@{}}", r"\toprule",
        r" & \multicolumn{3}{c}{Regression (\%)} & \multicolumn{3}{c}{Classification (pp)} \\",
        r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
        r"Rule & Med. & Mean & Worse & Med. & Mean & Worse \\", r"\midrule", *rows,
        r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])


def many_to_one_table(analysis: Path) -> str:
    """ESI: recipes ranked above none per blocking under three tests."""
    m = pd.read_csv(analysis.parent / "native_effects" / "many_to_one.csv")
    label = {"model_target": "(model, target)", "model_dataset": "(model, dataset)", "dataset": "dataset",
             "family": "dataset family"}
    rows = []
    for task in ["regression", "classification"]:
        for b in ["model_target", "model_dataset", "dataset", "family"]:
            g = m[(m["task_type"] == task) & (m["blocking"] == b)]
            if task != "regression" and b == "model_dataset":
                continue
            core = sorted(g.loc[g.better_nemenyi & g.better_bonferroni_dunn & g.better_holm_wilcoxon, "recipe"])
            extra = sorted(g.loc[(g.better_bonferroni_dunn | g.better_holm_wilcoxon) & ~g.better_nemenyi, "recipe"])
            rows.append(" & ".join([task.capitalize() if b == "model_target" else "", label[b], str(int(g.n_blocks.iloc[0])),
                                    str(int(g.better_nemenyi.sum())), str(int(g.better_bonferroni_dunn.sum())),
                                    str(int(g.better_holm_wilcoxon.sum())), str(int(g.worse_holm_wilcoxon.sum())),
                                    ", ".join(_tt(x) for x in extra) or "--"]) + r" \\")
    # The caption's example sentence is computed; it describes classification with dataset blocks
    # as "only Bonferroni--Dunn separates", so fail loudly if that stops holding.
    d = m[m["blocking"] == "dataset"]
    cnt = {(t, c): int(d.loc[d.task_type == t, c].sum()) for t in ["regression", "classification"]
           for c in ["better_nemenyi", "better_bonferroni_dunn", "better_holm_wilcoxon"]}
    if not (cnt["classification", "better_nemenyi"] == cnt["classification", "better_holm_wilcoxon"] == 0
            < cnt["classification", "better_bonferroni_dunn"]):
        raise SystemExit(f"many_to_one caption: classification dataset-block counts changed: {cnt}")
    added = (m.better_bonferroni_dunn | m.better_holm_wilcoxon) & ~m.better_nemenyi
    if added.groupby([m.task_type, m.blocking]).sum().max() > 4:
        raise SystemExit("many_to_one caption: a many-to-one test adds more than 'a few' recipes")
    words = dict(enumerate(["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]))
    w = lambda k: words.get(k, str(k))  # noqa: E731
    example = (f"With dataset blocks, for example, Nemenyi separates {w(cnt['regression', 'better_nemenyi'])} regression recipes, "
               f"Bonferroni--Dunn {w(cnt['regression', 'better_bonferroni_dunn'])} and Holm-corrected Wilcoxon tests "
               f"{w(cnt['regression', 'better_holm_wilcoxon'])}; in classification only Bonferroni--Dunn separates any recipe "
               f"with dataset blocks ({w(cnt['classification', 'better_bonferroni_dunn'])}).")
    return "\n".join([
        r"\begin{table*}[tbp]", r"\centering",
        r"\footnotesize",
        r"\caption{\textbf{Tests designed for comparisons with a single reference separate at most a few more recipes from no preprocessing than the all-pairs Nemenyi test, without changing which recipes lead.}",
        example,
        r"Recipes ranked significantly above \texttt{none} (5\% level); Nemenyi: the all-pairs test of the main text; B--D: Bonferroni--Dunn; H--W: Holm-corrected Wilcoxon tests (\cref{sec:appendix_native_results}); Worse: recipes ranked significantly below \texttt{none} by H--W; Added: recipes that a many-to-one test separates but Nemenyi does not.}",
        r"\label{tab:many_to_one}", r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabularx}{\linewidth}{@{}llrrrrrX@{}}", r"\toprule",
        r"Stratum & Blocking & Blocks & Nemenyi & B--D & H--W & Worse & Added \\", r"\midrule", *rows,
        r"\bottomrule", r"\end{tabularx}", r"\end{table*}", ""])


def calibration_table(analysis: Path) -> str:
    """ESI: classification recipe effects under balanced accuracy (the analysis metric), raw
    log loss and temperature-scaled log loss."""
    c = pd.read_csv(analysis.parent / "native_effects" / "calibration_check.csv")
    # Balanced-accuracy columns from recipe_effects.csv, so they are identical to Table 3: the
    # calibration check recomputes balanced accuracy from the prediction files, and the bootstrap,
    # seeded by a hash of the resampled values, then draws different resamples.
    e = pd.read_csv(analysis.parent / "native_effects" / "recipe_effects.csv")
    e = e[e["task_type"] == "classification"].set_index("recipe")
    c = c.set_index("recipe")
    c["bacc_dsw_pp"], c["bacc_lo_pp"], c["bacc_hi_pp"], c["bacc_median_pp"] = (
        e["dsw_pct"], e["dsw_lo_pct"], e["dsw_hi_pct"], e["median_pct"])
    c["rank_bacc_dsw_pp"] = c["bacc_dsw_pp"].rank(ascending=False)
    c = c.reset_index().sort_values("rank_bacc_dsw_pp")
    rows = []
    for _, r in c.iterrows():
        cells = [_tt(r["recipe"])]
        for pre, unit_fmt in [("bacc", _pp), ("raw", _pct), ("ts", _pct)]:
            suf = "pp" if pre == "bacc" else "pct"
            cells += [f"${unit_fmt(r[f'{pre}_median_{suf}'])}$",
                      f"${unit_fmt(r[f'{pre}_dsw_{suf}'])}_{{[{unit_fmt(r[f'{pre}_lo_{suf}'])},\\,"
                      f"{unit_fmt(r[f'{pre}_hi_{suf}'])}]}}$", f"{r[f'rank_{pre}_dsw_{suf}']:.0f}"]
        rows.append(" & ".join(cells) + r" \\")
    rho_raw = c["rank_bacc_dsw_pp"].corr(c["rank_raw_dsw_pct"], method="spearman")
    rho_ts = c["rank_bacc_dsw_pp"].corr(c["rank_ts_dsw_pct"], method="spearman")
    leaders = [c.loc[c[col].idxmin(), "recipe"] for col in ("rank_bacc_dsw_pp", "rank_raw_dsw_pct", "rank_ts_dsw_pct")]
    return "\n".join([
        r"\begin{table*}[tbp]", r"\centering",
        r"\footnotesize",
        rf"\caption{{\textbf{{Measured in log loss, which also scores the predicted probabilities, the classification recipes keep roughly their balanced-accuracy order (Spearman {rho_raw:.2f}), "
        + (rf"and {_tt(leaders[0])} is first under all three metrics.}}" if len(set(leaders)) == 1 else
           rf"but the first recipe differs: {_tt(leaders[0])} in balanced accuracy and {_tt(leaders[1])} in log loss, with and without temperature scaling.}}"
           if leaders[1] == leaders[2] else
           rf"but the first recipe differs: {_tt(leaders[0])} in balanced accuracy, {_tt(leaders[1])} in log loss and {_tt(leaders[2])} after temperature scaling.}}"),
        f"Temperature scaling, which removes the miscalibration of the models with softmax scores, makes most log-loss effects larger but changes the order little (Spearman {rho_ts:.2f}).",
        r"Change against \texttt{none}, pooled over models (balanced accuracy: positive = better; log loss: negative = better); temperature-scaled: log loss after dividing each fit's log-probabilities by one temperature, fitted on its out-of-fold training predictions.",
        r"Med.: median over (model, target) pairs; Mean: mean over targets with 95\% bootstrap interval; Rk.: rank of the mean among the \numOtherRecipes{} recipes.}",
        r"\label{tab:calibration_check}", r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}lrlrrlrrlr@{}}", r"\toprule",
        r" & \multicolumn{3}{c}{Balanced accuracy (pp)} & \multicolumn{3}{c}{Log loss (\%)} & \multicolumn{3}{c}{Temperature-scaled (\%)} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}",
        r"Recipe & Med. & Mean & Rk. & Med. & Mean & Rk. & Med. & Mean & Rk. \\", r"\midrule", *rows,
        r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis-dir", default=str(REPO_ROOT / "results/main_grid/analysis"))
    ap.add_argument("--unit", choices=["series", "dataset"], default="dataset",
                    help="Independence unit of the run (with or without --series-map)")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "results/paper_tables"))
    args = ap.parse_args()
    analysis, out = Path(args.analysis_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "study1_recipe_ranks.tex").write_text(recipe_table(analysis, args.unit))
    if (analysis.parent / "native_effects").is_dir():
        (out / "native_model_gains.tex").write_text(native_model_table(analysis))
        (out / "selection_rules.tex").write_text(selection_rules_table(analysis))
        (out / "many_to_one.tex").write_text(many_to_one_table(analysis))
        if (analysis.parent / "native_effects" / "calibration_check.csv").exists():
            (out / "calibration_check.tex").write_text(calibration_table(analysis))
    (out / "oracle_vs_used_regression.tex").write_text(tier_table(analysis, "regression", args.unit))
    (out / "oracle_vs_used_classification.tex").write_text(tier_table(analysis, "classification", args.unit))
    print(f"wrote tables to {out}")


if __name__ == "__main__":
    main()
