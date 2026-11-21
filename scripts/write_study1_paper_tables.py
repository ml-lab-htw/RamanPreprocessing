#!/usr/bin/env python3
r"""Main-grid LaTeX tables of the paper from one ``analyze_prep_effects_kfold.py`` output directory.

Writes, into ``results/paper_tables/`` (or ``--out-dir``):

  study1_recipe_ranks.tex             recipe summary, regression and classification: change against
                                      none in native units (needs ``<analysis>/native``)
  oracle_vs_used_regression.tex       selection tiers per model, regression
  oracle_vs_used_classification.tex   selection tiers per model, classification (balanced accuracy)

The bodies come entirely from ``recipe_summary.csv``, ``oracle_vs_used.csv``,
``heldout_fixed_best.csv`` and ``within_model_summary.csv``; the captions are fixed text with the
computed parts (held-out split sizes, the unit of the bootstrap) filled in.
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
from table_align import ALIGN, aligned, span  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

MODEL_ORDER = ["PLS", "PCR", "RIDGE", "KNN", "PCALDA", "SVM", "RF", "GBM", "XGB", "DEEPCNN", "REZERONET",
               "TABPFN-V3.5", "TABICLV2", "KUMO-TABULAR", "RAMANPFN"]
FAMILY_LABEL = {"Chemometric": "Chemometric", "Kernel methods": "Kernel method", "Tree ensembles": "Tree ensembles",
                "Deep learning": "Deep networks", "Tabular foundation": r"\acrshort{tfm}"}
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


def _pct(x: float) -> str:
    # Signed whole percent; a bound that rounds to zero keeps its sign (-0 / +0), as elsewhere.
    return f"{x:+.0f}"


def _pp(x: float) -> str:
    # Signed percentage points of balanced accuracy, one decimal.
    return f"{x:+.1f}"


FMT = {"regression": _pct, "classification": _pp}


def recipe_table(analysis: Path, unit: str) -> str:
    """Main-text recipe summary from ``<analysis>/native/recipe_effects.csv``: per task type the
    median change over (model, target) pairs with the 25th-75th percentile of the pairs (gray where
    the median's bootstrap interval includes zero), and the share of pairs clearly worse than none."""
    nat = pd.read_csv(analysis.parent / "native_effects" / "recipe_effects.csv").set_index(["task_type", "recipe"])
    strata = ["regression", "classification"]
    order = nat.loc["regression"].sort_values("median_pct").index.tolist()
    rows = []
    for rec in order:
        cells = [_tt(rec)]
        for t in strata:
            n, f = nat.loc[(t, rec)], FMT[t]
            # gray: the median's 95% interval includes zero (not significant); decimal-aligned columns
            cells.append(aligned(f(n['median_pct']), f"\\,{f(n['pair_iqr_lo_pct'])}\\,\\ldots\\,{f(n['pair_iqr_hi_pct'])}",
                                 gray=n["median_lo_pct"] <= 0 <= n["median_hi_pct"]))
            cells.append(f"{100 * n['share_5pct_worse']:.0f}")
        rows.append(" & ".join(cells) + r" \\")
    return "\n".join([
        r"\begin{table}[t]",
        r"\centering",
        r"\renewcommand{\baselinestretch}{1}\footnotesize",
        r"\caption{\textbf{Most recipes lower the regression error significantly, few raise \acrlong{ba}.}" "\n"
        r"$\Delta$\acrshort{rmse}, $\Delta$\acrshort{ba}: median change against \texttt{none} "
        r"over (model, target) pairs, as subscript the 25th--75th percentile of the pairs; gray where the 95\% bootstrap "
        r"interval of the median includes zero (not significant); Worse: "
        r"share of pairs at least 5\% or 2\,pp worse than \texttt{none}; rows sorted by $\Delta$\acrshort{rmse}.}",
        r"\label{tab:study1_recipe_ranks}",
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\columnwidth}{!}{%",
        rf"\begin{{tabular}}{{@{{}}l{ALIGN}r@{{\hspace{{8pt}}}}{ALIGN}r@{{}}}}",
        r"\toprule",
        r" & \multicolumn{4}{c}{Regression} & \multicolumn{4}{c}{Classification} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        "Recipe & " + span(r"$\Delta$\acrshort{rmse} (\%) $\downarrow$") + r" & Worse (\%) & "
        + span(r"$\Delta$\acrshort{ba} (pp) $\uparrow$") + r" & Worse (\%) \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
        "",
    ])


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
    # dataset-clustered bootstrap interval of the held-out median (heldout_bootstrap.py)
    hb = pd.read_csv(analysis / "heldout_bootstrap.csv")
    h = h.join(hb[hb["task_type"] == task].set_index("model")[["ci_lo", "ci_hi"]])
    models = [m for m in MODEL_ORDER if m in o.index]
    o = o.loc[models].reset_index()
    o = o.join(h[["heldout_native_median_med", "ci_lo", "ci_hi",
                  "n_select_datasets", "n_units"]], on="model")
    g = pd.read_csv(analysis.parent / "native_effects" / "model_gains.csv")
    g = g[g["task_type"] == task].set_index("model")
    if not (g.loc[o["model"], "fixed_best_recipe"].to_numpy() == o["fixed_best_recipe"].to_numpy()).all():
        raise SystemExit("model's best recipe differs between oracle_vs_used.csv and native/model_gains.csv")
    o = o.join(g[["fixed_best_median_pct", "fixed_best_median_lo_pct", "fixed_best_median_hi_pct"]], on="model")
    # Distance to the target's best configuration (the paper's cross-model measure).
    gap = pd.read_csv(analysis.parent / "native_effects" / "model_gap.csv")
    gap = gap[gap["task_type"] == task].set_index("model")
    o = o.join(gap[["gap_none_median_pct", "gap_fixed_best_median_pct", "gap_oracle_median_pct"]], on="model")
    # Held-out change in the native metric, stored lower = better (log RMSE ratio, minus the BA change).
    conv = (lambda v: 100 * (np.exp(v) - 1)) if task == "regression" else (lambda v: -100 * v)
    o["ho"] = conv(o["heldout_native_median_med"])
    lo, hi = conv(o["ci_lo"]), conv(o["ci_hi"])
    o["ho_lo"], o["ho_hi"] = np.minimum(lo, hi), np.maximum(lo, hi)
    f = FMT[task]
    reg = task == "regression"
    best = {c: _is_best(o[c], not reg, 1) for c in ["fixed_best_median_pct", "ho"]}
    best.update({c: _is_best(o[c], False, 1) for c in ["gap_none_median_pct", "gap_fixed_best_median_pct",
                                                        "gap_oracle_median_pct"]})
    def _b(x: str, bold: bool) -> str:
        return r"\textbf{" + x + "}" if bold else x
    rows, last_family = [], None
    for i, r in o.iterrows():
        fam = FAMILY_LABEL[fams[r["model"]]]
        cells = [fam if fam != last_family else "", names[r["model"]],
                 _tt(r["fixed_best_recipe"]),
                 f"${f(r['fixed_best_median_pct'])}_{{[{f(r['fixed_best_median_lo_pct'])},\\,{f(r['fixed_best_median_hi_pct'])}]}}$"]
        cells += [_b(f"{r[c]:.1f}", best[c][i]) for c in ["gap_none_median_pct", "gap_fixed_best_median_pct",
                                                           "gap_oracle_median_pct"]]
        cells.append(f"${f(r['ho'])}_{{[{f(r['ho_lo'])},\\,{f(r['ho_hi'])}]}}$")
        rows.append(" & ".join(cells) + r" \\")
        last_family = fam
    n_units = int(o["n_units"].iloc[0])
    n_sel, n_eval = n_units // 2, n_units - n_units // 2
    word = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}
    sel = word.get(n_sel, str(n_sel))
    ev = word.get(n_eval, str(n_eval))
    # The headline lists come from the data (a hand-written list went stale once).
    stable = [names[m] for m, lo_, hi_ in zip(o["model"], o["ho_lo"], o["ho_hi"]) if (hi_ < 0 if reg else lo_ > 0)]
    def _join(xs: list[str]) -> str:
        return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]
    if reg:
        caption = [
            r"\caption{\textbf{In regression the model's best recipe lowers the error of most models, but on datasets not used to choose it the gain stays clear only for "
            + (_join(stable) + ".}" if stable else "no model.}"),
            r"Choosing the recipe per target (oracle) brings every model closer to the target's best configuration.",
            r"Model's best: the recipe chosen for the model on all datasets, in-sample; oracle as in \cref{sec:outcomes}; Change: median change of the model's best recipe against \texttt{none} over the model's targets, in \% \acrshort{rmse} (pp of \acrshort{ba} in \cref{tab:oracle_vs_used_classification}); Distance to best: median \acrshort{rmse} above the best configuration of each target, in \%, without preprocessing, with the model's best recipe and with the oracle (\acrshort{ba} below it, in pp, in \cref{tab:oracle_vs_used_classification}).",
            f"Held-out: change against \\texttt{{none}} when the recipe is chosen on {sel} random dataset families and scored on the other {ev}, median over their targets (median over 200 splits); subscripts: 95\\% bootstrap intervals.",
            r"Bold: best value per column.}",
        ]
    else:
        caption = [
            r"\caption{\textbf{In classification the model's best recipe raises the \acrshort{ba} of most models, and on datasets not used to choose it "
            + (f"{_join(stable)} still gain clearly.}}" if len(stable) > 1 else f"{_join(stable)} still gains clearly.}}" if stable
               else "no model gains clearly.}"),
            f"Columns as in \\cref{{tab:oracle_vs_used_regression}}, with {sel} of {n_units} dataset families on the selection side of the held-out check.}}",
        ]
    arrow = r"$\downarrow$" if reg else r"$\uparrow$"
    return "\n".join([
        r"\begin{table*}[tbp]",
        r"\centering",
        r"\renewcommand{\baselinestretch}{1}\footnotesize",
        *caption,
        rf"\label{{tab:oracle_vs_used_{'regression' if reg else 'classification'}}}",
        r"\setlength{\tabcolsep}{3pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}llllllll@{}}",
        r"\toprule",
        r" & & & & \multicolumn{3}{c}{Distance to best $\downarrow$} & \\",
        r"\cmidrule(lr){5-7}",
        "Family & Model & Model's best recipe & Change " + arrow + " & None & Best & Oracle & Held-out " + arrow + r" \\",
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


def _pmed(row, prefix: str, f=_pct, bold: bool = False) -> str:
    """Median with its dataset-clustered 95% bootstrap interval as subscript; gray where the
    interval includes zero (as in Table 4), the median in bold if ``bold``."""
    lo, hi = row[prefix + "median_lo_pct"], row[prefix + "median_hi_pct"]
    return aligned(f(row[prefix + "median_pct"]), f"[{f(lo)},\\,{f(hi)}]", gray=lo <= 0 <= hi, bold=bold)


def _best(values: dict[str, float], task: str, f=_pct) -> set[str]:
    """Keys with the largest gain against none at the printed precision (lowest % RMSE change,
    highest pp of balanced accuracy); ties all count."""
    shown = {k: float(f(v)) for k, v in values.items()}
    best = (min if task == "regression" else max)(shown.values())
    return {k for k, v in shown.items() if v == best}


def _global_recipes(analysis: Path) -> dict[str, str]:
    """The paper's global recipe per task type (``native/global_recipe.csv``, the median rule)."""
    return pd.read_csv(analysis.parent / "native_effects" / "global_recipe.csv").set_index("task_type")["recipe"].to_dict()


def native_model_table(analysis: Path) -> str:
    """ESI: per-model change against none in native units under the usable rules and the oracle.

    The in-sample model's best recipe (main-text oracle_vs_used table) and the choice on two folds
    (leaky) are not shown: the oracle is the one upper bound."""
    g = pd.read_csv(analysis.parent / "native_effects" / "model_gains.csv")
    glob = _global_recipes(analysis)
    usable = ("global", "family", "transferred", "nested")
    out = []
    for task, unit in [("regression", r"\acrshort{rmse}, \%"), ("classification", r"\acrshort{ba}, pp")]:
        t = g[(g["task_type"] == task) & ~g["model"].str.startswith("[")].set_index("model")
        rows, f = [], FMT[task]
        for m in [x for x in MODEL_ORDER if x in t.index]:
            r = t.loc[m]
            # bold: the largest gain among the usable rules of this model
            best = _best({k: r[k + "_median_pct"] for k in usable}, task, f)
            rows.append(" & ".join([SHORT_MODEL[m], *[_pmed(r, k + "_", f, bold=k in best) for k in usable],
                                    _pmed(r, "oracle_", f)]) + r" \\")
        out.append((task, unit, _tt(glob[task]), rows))
    reg_nested = g[g["task_type"] == "regression"].set_index("model")["nested_median_pct"]
    lines = [r"\begin{table*}[tbp]", r"\centering",
             r"\renewcommand{\baselinestretch}{1}\footnotesize",
             (r"\caption{\textbf{Preprocessing helps the classical models far more than the strongest \acrshortpl{tfm}: chosen per task by \acrshort{cv}, a recipe lowers the regression error by a median of "
              + f"{-reg_nested['RF']:.0f}\\% for \\acrshort{{rf}} and {-reg_nested['PLS']:.0f}\\% for \\acrshort{{pls}}, "
              + f"but by at most {math.ceil(max(-reg_nested['KUMO-TABULAR'], -reg_nested['RAMANPFN'])):.0f}\\% for Kumo and RamanPFN.}}"),
             r"In classification the \acrshort{svm} gains most and the deep networks and \acrshortpl{tfm} least.",
             r"Change against \texttt{none} per model in \acrshort{rmse} (\%, negative = better) or \acrlong{ba} (pp, positive = better); rules as in \cref{sec:outcomes}; per-model recipe = chosen over the model's pairs on the other datasets; oracle = the best recipe per target, chosen in-sample, an upper bound.",
             r"Median over the model's targets with its 95\% bootstrap interval; gray where the interval includes zero; bold: the largest gain among the four rules left of the oracle.}",
             r"\label{tab:native_model_gains}", r"\setlength{\tabcolsep}{4pt}",
             rf"\begin{{tabular}}{{@{{}}l{ALIGN}{ALIGN}{ALIGN}{ALIGN}@{{\hspace{{14pt}}}}{ALIGN}@{{}}}}", r"\toprule",
             "Model & " + " & ".join(span(h, "l") for h in ("Global", "Family", "Per-model", r"Per-task \acrshort{cv}", "Oracle")) + r" \\"]
    for task, unit, recipe, rows in out:  # header layout of the paper's table
        lines += [r"\midrule", rf"\multicolumn{{16}}{{@{{}}l}}{{\emph{{{task.capitalize()}: {unit}; global recipe:}} {recipe}}} \\[0.1em]", *rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    return "\n".join(lines)


def selection_rules_table(analysis: Path) -> str:
    """Main text (single column): the selection rules pooled over
    models, with per-task CV (``nested``); the rule and what it is chosen on in two columns."""
    r = pd.read_csv(analysis.parent / "native_effects" / "selection_rules.csv")
    nest = pd.read_csv(analysis.parent / "native_effects" / "nested_selection.csv")
    rows_spec = [("global", r"Global", "all datasets"),
                 ("family", r"\multirow{2}{*}{Family}", "other datasets"),
                 ("family_related_out", "", "other families"),
                 ("transferred", r"\multirow{2}{*}{Per-model}", "other datasets"),
                 ("transferred_related_out", "", "other families"),
                 ("nested", r"Per-task \acrshort{cv}", "training folds"),
                 None,
                 ("oracle", "Oracle", "test folds")]
    usable = [it[0] for it in rows_spec[:rows_spec.index(None)]]
    best = {}  # bold: the largest gain among the usable rules, per task type
    for task in ["regression", "classification"]:
        vals = {}
        for k in usable:
            src = nest if k == "nested" else r
            vals[k] = src[(src["task_type"] == task) & (src["rule"] == k)]["median_pct"].iloc[0]
        best[task] = _best(vals, task, FMT[task])
    rows = []
    for item in rows_spec:
        if item is None:  # the oracle, an upper bound, below the usable rules
            rows += [r"\midrule"]
            continue
        key, rule, chosen = item
        if key in ("family", "transferred", "nested", "oracle") and rows and rows[-1] != r"\midrule":
            rows.append(r"\addlinespace[2pt]")
        cells = [rule, chosen]
        for task in ["regression", "classification"]:
            src = nest if key == "nested" else r
            x = src[(src["task_type"] == task) & (src["rule"] == key)].iloc[0]
            cells += [_pmed(x, "", FMT[task], bold=key in best[task]), f"{100 * x['share_worse_than_none']:.0f}"]
        rows.append(" & ".join(cells) + r" \\")
    return "\n".join([
        r"\begin{table}[tb]", r"\centering",
        r"\footnotesize",
        r"\caption{\textbf{Per-task \acrshort{cv} gains most among the selection rules and is worse than \texttt{none} on the fewest (model, target) pairs.}",
        r"Change against \texttt{none} pooled over models: median over (model, target) pairs with its 95\% bootstrap interval (\acrshort{rmse}: negative = better), gray where it includes zero; bold: largest gain without the oracle; Worse: pairs worse than \texttt{none} (\%).",
        r"Rules as in \cref{sec:outcomes}; other families: the target's dataset family held out as well.}",
        r"\label{tab:selection_rules}", r"\setlength{\tabcolsep}{3pt}",
        rf"\begin{{tabular}}{{@{{}}ll{ALIGN}r{ALIGN}r@{{}}}}", r"\toprule",
        r" & & \multicolumn{4}{c}{\acrshort{rmse} (\%)} & \multicolumn{4}{c}{\acrshort{ba} (pp)} \\",
        r"\cmidrule(lr){3-6}\cmidrule(l){7-10}",
        "Rule & Chosen on & " + span("Median") + " & Worse & " + span("Median") + r" & Worse \\", r"\midrule", *rows,
        r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])


def many_to_one_table(analysis: Path, all_blockings: bool) -> str:
    """ESI: recipes ranked above none per blocking under three tests. ``all_blockings=False`` keeps
    the (model, target) blocking only: the coarser blockings (ESI rank-test section) are held back
    for reference; the paper shows the (model, target) blocks."""
    m = pd.read_csv(analysis.parent / "native_effects" / "many_to_one.csv")
    label = {"model_target": "(model, target)", "model_dataset": "(model, dataset)", "dataset": "dataset",
             "family": "dataset family"}
    rows = []
    for task in ["regression", "classification"]:
        for b in ["model_target", "model_dataset", "dataset", "family"] if all_blockings else ["model_target"]:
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
    if not all_blockings:
        f = m[m["blocking"] == "model_target"]
        c = {(t, k): int(f.loc[f.task_type == t, k].sum()) for t in ["regression", "classification"]
             for k in ["better_nemenyi", "better_bonferroni_dunn", "better_holm_wilcoxon"]}
        reg = {c["regression", k] for k in ["better_nemenyi", "better_bonferroni_dunn", "better_holm_wilcoxon"]}
        # The sentence below says the three tests agree in regression and that both many-to-one
        # tests add the same number in classification; fail loudly if that stops holding.
        if len(reg) != 1 or c["classification", "better_bonferroni_dunn"] != c["classification", "better_holm_wilcoxon"]:
            raise SystemExit(f"many_to_one caption: (model, target) counts changed: {c}")
        example = (f"In regression the three tests separate the same {w(c['regression', 'better_nemenyi'])} recipes; "
                   f"in classification Bonferroni--Dunn and Holm-corrected Wilcoxon tests add "
                   f"{w(c['classification', 'better_bonferroni_dunn'] - c['classification', 'better_nemenyi'])} "
                   f"to the {w(c['classification', 'better_nemenyi'])} of Nemenyi.")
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
        (out / "many_to_one.tex").write_text(many_to_one_table(analysis, all_blockings=False))
        (out / "many_to_one_all_blockings.tex").write_text(many_to_one_table(analysis, all_blockings=True))
        if (analysis.parent / "native_effects" / "calibration_check.csv").exists():
            (out / "calibration_check.tex").write_text(calibration_table(analysis))
    (out / "oracle_vs_used_regression.tex").write_text(tier_table(analysis, "regression", args.unit))
    (out / "oracle_vs_used_classification.tex").write_text(tier_table(analysis, "classification", args.unit))
    print(f"wrote tables to {out}")


if __name__ == "__main__":
    main()
