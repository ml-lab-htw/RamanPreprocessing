#!/usr/bin/env python3
r"""Main-grid LaTeX tables of the paper from one ``analyze_prep_effects_kfold.py`` output directory.

Writes, into ``results/paper_tables/`` (or ``--out-dir``):

  study1_recipe_ranks.tex             recipe summary, regression and classification: change against
                                      none in native units (needs ``<analysis>/native``)
  oracle_vs_used.tex                  per-model summary (ESI), regression and classification stacked:
                                      typical recipe, recipes better than none, model's best recipe,
                                      distance to the best configuration, held-out gain
  chem_vs_tfm.tex                     PLS against each TFM per rule, and targets won per family (ESI)
  small_data.tex                      selection rules on the small-data ablation against the benchmark (ESI)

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
    # Signed percent with one decimal, as in tab:family_recipes (one precision for the same quantity
    # in every table); a bound that rounds to zero keeps its sign.
    return f"{x:+.1f}"


def _pct0(x: float) -> str:
    # Signed whole percent, for the 25th-75th percentile of the pairs in Table 4 (spread, not estimate).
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
            g = _pct0 if t == "regression" else f  # percentile range of the pairs: whole % in regression
            # gray: the median's 95% interval includes zero (not significant); decimal-aligned columns
            cells.append(aligned(f(n['median_pct']), f"\\,{g(n['pair_iqr_lo_pct'])}\\,\\ldots\\,{g(n['pair_iqr_hi_pct'])}",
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
        r"interval of the median includes zero (not significant); $\geq$5\% and $\geq$2\,pp worse: "
        r"share of pairs at least 5\% or 2\,pp worse than \texttt{none}; rows sorted by $\Delta$\acrshort{rmse}.}",
        r"\label{tab:study1_recipe_ranks}",
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\columnwidth}{!}{%",
        rf"\begin{{tabular}}{{@{{}}l{ALIGN}r@{{\hspace{{8pt}}}}{ALIGN}r@{{}}}}",
        r"\toprule",
        r" & \multicolumn{4}{c}{Regression} & \multicolumn{4}{c}{Classification} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        "Recipe & " + span(r"$\Delta$\acrshort{rmse}$_{\text{IQR}}$ (\%) $\downarrow$") + r" & $\geq$5\% worse (\%) & "
        + span(r"$\Delta$\acrshort{ba}$_{\text{IQR}}$ (pp) $\uparrow$") + r" & $\geq$2\,pp worse (\%) \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
        "",
    ])


def tier_table(analysis: Path, task: str, unit: str) -> dict:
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
    o = o.join(gap[["gap_none_median_pct", "gap_fixed_best_median_pct", "gap_nested_median_pct",
                    "gap_oracle_median_pct", "n_targets_best_config"]], on="model")
    # Typical recipe and recipes better than none, from the model x recipe matrix of the ESI figure
    # (every number the text quotes is in a table).
    from recipe_rule import model_recipe_matrix
    M = model_recipe_matrix(analysis, task).drop(columns="none")
    o["typical"] = o["model"].map(M.median(axis=1))
    o["n_better"] = o["model"].map((M < 0).sum(axis=1) if task == "regression" else (M > 0).sum(axis=1))
    n_recipes = M.shape[1]
    # Held-out change in the native metric, stored lower = better (log RMSE ratio, minus the BA change).
    conv = (lambda v: 100 * (np.exp(v) - 1)) if task == "regression" else (lambda v: -100 * v)
    o["ho"] = conv(o["heldout_native_median_med"])
    lo, hi = conv(o["ci_lo"]), conv(o["ci_hi"])
    o["ho_lo"], o["ho_hi"] = np.minimum(lo, hi), np.maximum(lo, hi)
    f = FMT[task]
    reg = task == "regression"
    best = {c: _is_best(o[c], not reg, 1) for c in ["fixed_best_median_pct", "ho"]}
    gaps = ["gap_none_median_pct", "gap_fixed_best_median_pct", "gap_nested_median_pct", "gap_oracle_median_pct"]
    best.update({c: _is_best(o[c], False, 1) for c in gaps})
    def _b(x: str, bold: bool) -> str:
        return r"\textbf{" + x + "}" if bold else x
    rows, last_family = [], None
    for i, r in o.iterrows():
        fam = FAMILY_LABEL[fams[r["model"]]]
        cells = [fam if fam != last_family else "", names[r["model"]],
                 f"${f(r['typical'])}$", f"{int(r['n_better'])}",
                 _tt(r["fixed_best_recipe"]),
                 f"${f(r['fixed_best_median_pct'])}_{{[{f(r['fixed_best_median_lo_pct'])},\\,{f(r['fixed_best_median_hi_pct'])}]}}$"]
        cells += [_b(f"{r[c]:.1f}", best[c][i]) for c in gaps]
        cells.append(f"${f(r['ho'])}_{{[{f(r['ho_lo'])},\\,{f(r['ho_hi'])}]}}$")
        cells.append(f"{int(r['n_targets_best_config'])}")
        rows.append(" & ".join(cells) + r" \\")
        last_family = fam
    n_units = int(o["n_units"].iloc[0])
    # The headline lists come from the data (a hand-written list went stale once).
    stable = [names[m] for m, lo_, hi_ in zip(o["model"], o["ho_lo"], o["ho_hi"]) if (hi_ < 0 if reg else lo_ > 0)]
    return {"rows": rows, "stable": stable, "n_units": n_units, "n_recipes": n_recipes}


def oracle_vs_used_table(analysis: Path, unit: str) -> str:
    """One ESI table of every model's recipes, regression and classification stacked as two blocks."""
    word = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}
    reg, cls = tier_table(analysis, "regression", unit), tier_table(analysis, "classification", unit)

    def _split(n: int) -> str:
        return f"{word.get(n // 2, str(n // 2))} of {n}"

    splits = (f"{_split(reg['n_units'])} regression and {_split(cls['n_units'])} classification dataset families"
              if reg["n_units"] != cls["n_units"] else f"{_split(reg['n_units'])} dataset families")
    assert reg["n_recipes"] == cls["n_recipes"]
    # the held-out check is defined in the Held-out column only, not in the title
    caption = [
        r"\caption{\textbf{A model's best recipe improves most models.}",
        r"Typical: median of the model's " + f"{reg['n_recipes']}" + r" recipe effects against \texttt{none}; Better: recipes better than \texttt{none}; Model's best: the recipe chosen for the model on all datasets; Change: its median change against \texttt{none}.",
        r"Distance to best: median \acrshort{rmse} above (\acrshort{ba} below) each target's best configuration, under the rules of \cref{sec:outcomes}.",
        f"Held-out: Change when the recipe is chosen on {splits} and scored on the rest (median over 200 random splits); subscripts: 95\\% bootstrap intervals; Wins: targets on which the model has the best configuration; bold: best per column and task type." + "}",
    ]
    return "\n".join([
        r"\begin{table*}[tbp]",
        r"\centering",
        r"\renewcommand{\baselinestretch}{1}\footnotesize",
        *caption,
        r"\label{tab:oracle_vs_used}",
        r"\setlength{\tabcolsep}{3pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}lllrlllllllr@{}}",
        r"\toprule",
        r" & & & & & & \multicolumn{4}{c}{Distance to best $\downarrow$} & & \\",
        r"\cmidrule(lr){7-10}",
        r"Family & Model & Typical & Better & Model's best recipe & Change & None & Best & Per-task \acrshort{cv} & Oracle & Held-out & Wins \\",
        r"\midrule",
        r"\multicolumn{12}{@{}l}{\emph{Regression: \acrshort{rmse} (\%) $\downarrow$}} \\[0.1em]",
        *reg["rows"],
        r"\midrule",
        r"\multicolumn{12}{@{}l}{\emph{Classification: \acrshort{ba} (pp) $\uparrow$}} \\[0.1em]",
        *cls["rows"],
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
    usable = ("global", "family", "nested")
    out = []
    for task, unit in [("regression", r"\acrshort{rmse}, \% $\downarrow$"), ("classification", r"\acrshort{ba}, pp $\uparrow$")]:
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
             r"Change against \texttt{none}, median over the model's targets with its 95\% bootstrap interval; rules as in \cref{sec:outcomes}; oracle: the best recipe per target, an upper bound; gray: the interval includes zero; bold: the largest gain among the three rules.}",
             r"\label{tab:native_model_gains}", r"\setlength{\tabcolsep}{4pt}",
             rf"\begin{{tabular}}{{@{{}}l{ALIGN}{ALIGN}{ALIGN}@{{\hspace{{14pt}}}}{ALIGN}@{{}}}}", r"\toprule",
             "Model & " + " & ".join(span(h, "l") for h in ("Global", "Family", r"Per-task \acrshort{cv}", "Oracle")) + r" \\"]
    for task, unit, recipe, rows in out:  # header layout of the paper's table
        lines += [r"\midrule", rf"\multicolumn{{13}}{{@{{}}l}}{{\emph{{{task.capitalize()}: {unit}; global recipe:}} {recipe}}} \\[0.1em]", *rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    return "\n".join(lines)


def selection_rules_table(analysis: Path) -> str:
    """Main text (single column): the selection rules pooled over models, with per-task CV (``nested``),
    exactly the rules of the methods. The family recipe chosen with the target's whole dataset family held
    out is not in the table; its values are in ``native_effects/selection_rules.csv``."""
    r = pd.read_csv(analysis.parent / "native_effects" / "selection_rules.csv")
    nest = pd.read_csv(analysis.parent / "native_effects" / "nested_selection.csv")
    # per-task CV paired against the family recipe on the same pairs (rules_vs_family.csv)
    vf = pd.read_csv(analysis.parent / "native_effects" / "rules_vs_family.csv").set_index(["task_type", "rule"])
    vr, vc = vf.loc[("regression", "nested")], vf.loc[("classification", "nested")]
    paired = (r"Per-task \acrshort{cv} against the family recipe on the same pairs: a median of "
              f"{-vr.median_pct:.1f}\\% lower \\acrshort{{rmse}} ({-vr.median_hi_pct:.1f} to {-vr.median_lo_pct:.1f}) and "
              f"{vc.median_pct:.1f}~pp higher \\acrshort{{ba}} ({vc.median_lo_pct:.1f} to {vc.median_hi_pct:.1f}), "
              f"better on {100 * vr.share_better_than_family:.0f}\\% and {100 * vc.share_better_than_family:.0f}\\% of the pairs.")
    rows_spec = [("global", r"Global"),
                 ("family", "Family"),
                 ("nested", r"Per-task \acrshort{cv}"),
                 None,
                 ("oracle", "Oracle")]
    usable = [it[0] for it in rows_spec[:rows_spec.index(None)]]
    best = {}  # bold: the largest gain among the usable rules, per task type
    for task in ["regression", "classification"]:
        vals = {}
        for k in usable:
            src = nest if k == "nested" else r
            vals[k] = src[(src["task_type"] == task) & (src["rule"] == k)]["median_pct"].iloc[0]
        best[task] = _best(vals, task, FMT[task])
    fewest = {}  # bold: the fewest pairs worse than none among the usable rules
    for task in ["regression", "classification"]:
        worse = {}
        for k in usable:
            src = nest if k == "nested" else r
            worse[k] = round(100 * src[(src["task_type"] == task) & (src["rule"] == k)]["share_worse_than_none"].iloc[0])
        fewest[task] = {k for k, v in worse.items() if v == min(worse.values())}
    rows = []
    for item in rows_spec:
        if item is None:  # the oracle, an upper bound, below the usable rules
            rows += [r"\midrule"]
            continue
        key, rule = item
        cells = [rule]
        for task in ["regression", "classification"]:
            src = nest if key == "nested" else r
            x = src[(src["task_type"] == task) & (src["rule"] == key)].iloc[0]
            share = f"{100 * x['share_worse_than_none']:.0f}"
            cells += [_pmed(x, "", FMT[task], bold=key in best[task]),
                      rf"\textbf{{{share}}}" if key in fewest[task] else share]
        rows.append(" & ".join(cells) + r" \\")
    return "\n".join([
        r"\begin{table}[tb]", r"\centering",
        r"\caption{\textbf{Per-task \acrshort{cv} is the best and most reliable selection rule.}",
        r"Change against \texttt{none} pooled over models: median over (model, target) pairs with its 95\% bootstrap interval (\acrshort{rmse}: negative = better), gray where it includes zero; bold: largest gain and fewest pairs worse, without the oracle; Worse: pairs worse than \texttt{none} (\%).",
        r"Rules as in \cref{sec:outcomes}; oracle: the best recipe per pair chosen on its test folds, an upper bound.",
        paired + "}",
        r"\label{tab:selection_rules}", r"\setlength{\tabcolsep}{3pt}",
        rf"\begin{{tabular}}{{@{{}}l{ALIGN}r{ALIGN}r@{{}}}}", r"\toprule",
        r" & \multicolumn{4}{c}{\acrshort{rmse} (\%)} & \multicolumn{4}{c}{\acrshort{ba} (pp)} \\",
        r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
        "Rule & " + span("Median") + " & Worse & " + span("Median") + r" & Worse \\", r"\midrule", *rows,
        r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])


def chem_vs_tfm_table(analysis: Path) -> str:
    """ESI: the TFMs without preprocessing against the other models with preprocessing, per recipe rule
    (only what the text argues). Per rule and task type: the best of the
    other models (ten in regression, eleven in classification) per target against the best TFM without preprocessing (``native/raw_tfm_vs_rest.csv``),
    the targets whose best model is a TFM when every model's recipe follows the rule, and the median
    distance of the best chemometric model to the best family (``native/family_wins.csv``)."""
    fw = pd.read_csv(analysis.parent / "native_effects" / "family_wins.csv")
    raw = pd.read_csv(analysis.parent / "native_effects" / "raw_tfm_vs_rest.csv")
    rules = [("none", "None"), ("global", "Global"), ("family", "Family"), ("nested", r"Per-task \acrshort{cv}"), ("oracle", "Oracle")]
    lines = [r"\begin{table}[tbp]", r"\centering", r"\renewcommand{\baselinestretch}{1}\footnotesize",
             r"\caption{\textbf{Without preprocessing the best \acrshort{tfm} of each target is at least as good as the best other model with its recipe: ahead in regression under every rule but the oracle, on par or ahead in classification.}",
             r"Rule: how the other models' recipes are chosen (\cref{sec:outcomes}); the \acrshortpl{tfm} of the first two columns are without preprocessing.",
             r"Best other: how far the best of the other models (ten in regression, eleven in classification) lies behind the best \acrshort{tfm} of each target, median over targets with its 95\% interval (positive: the \acrshort{tfm} is better; gray: the interval includes zero); Wins: targets on which the other model is better.",
             r"\acrshort{tfm} best: targets whose best model is a \acrshort{tfm} when all models follow the rule; Chemometric: median distance of the best chemometric model to the best model family.}",
             r"\label{tab:chem_vs_tfm}", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{@{}llrrr@{}}", r"\toprule",
             r"Rule & Best other & Wins & \acrshort{tfm} best & Chemometric \\", r"\midrule"]
    for task, head in (("regression", r"Regression: \acrshort{rmse}, \%"), ("classification", r"Classification: \acrshort{ba}, pp")):
        if task == "classification":
            lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\emph{{{head}}}}} \\[0.1em]")
        for k, lab in rules:
            x = raw[(raw.task_type == task) & (raw.foundation == "best") & (raw.other_rule == k)].iloc[0]
            if task == "regression":  # deficit of the other model, with its interval
                v, lo, hi = (100 * (x[c] - 1) for c in ("median", "median_lo", "median_hi"))
            else:
                v, lo, hi = -x["median"], -x["median_hi"], -x["median_lo"]
            z = (lambda q: "0" if abs(q) < 0.05 else f"{q:+.1f}")  # as in the other tables
            m = f"${z(v)}_{{[{z(lo)},\\,{z(hi)}]}}$"
            cell = rf"\textcolor{{gray}}{{{m}}}" if round(lo, 1) <= 0 <= round(hi, 1) else m
            f = fw[(fw.task_type == task) & (fw.rule == k)].set_index("family")
            n = int(x["n_targets"])
            lines.append(f"{lab} & {cell} & {int(x['other_wins'])}/{n} & {int(f.loc['Tabular foundation', 'wins'])}/{n} & "
                         f"{f.loc['Chemometric', 'median_gap']:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


TINY_DIR = REPO_ROOT / "results/small_data/mechanism_check"  # scripts/tiny_mechanism_check.py


def small_data_table(analysis: Path, tiny_dir: Path = TINY_DIR) -> str:
    """ESI: the selection rules on the small-data ablation, same 13 models (``native/tiny_selection.csv``,
    ``mechanism_check/{tail_shares,paired_gaps,composition,variance_shares,tfm_gap}.csv``), so that every
    small-data number of the text is in a table."""
    merged = not (analysis.parent / "native_effects" / "tiny_selection.csv").exists()
    if merged:  # small-data targets in the benchmark: its group below 50 spectra, Fig. 5's models
        ts = pd.read_csv(analysis.parent / "native_effects" / "selection_by_target_size.csv")
        ts = ts[(ts.task_type == "regression") & (ts.n_lo == 0) & (ts.models == "all")].assign(sample_size="n<50")
        assert len(ts), "neither tiny_selection.csv nor a group below 50 spectra in selection_by_target_size.csv"
    else:
        ts = pd.read_csv(analysis.parent / "native_effects" / "tiny_selection.csv")
    tail = pd.read_csv(tiny_dir / "tail_shares.csv")
    tail = tail[(tail.threshold_pct == 50) & (tail.suite == "small data")].set_index("rule")
    pg = pd.read_csv(tiny_dir / "paired_gaps.csv")
    comp = pd.read_csv(tiny_dir / "composition.csv")
    comp = comp[comp.kind == "rule"]
    var = pd.read_csv(tiny_dir / "variance_shares.csv")
    var = var[(var.scope == "tiny") & (var.subset == "all")].iloc[0]
    gap = pd.read_csv(tiny_dir / "tfm_gap.csv")
    # on small data the global and family recipes are those chosen on the benchmark
    rules = [("global", "Global"), ("family", "Family"), ("nested", r"Per-task \acrshort{cv}")]
    rows = []
    for key, lab in rules:
        med = ts[(ts.sample_size.str.startswith("n<50")) & (ts.rule == key)].target_median_pct.iloc[0]
        g = pg[(pg.group == "<50") & (pg.ref == key)]
        better = f"{int(g.better.iloc[0])}/{int(g.n_targets.iloc[0])}" if len(g) else "--"
        cp = {part: comp[(comp.part == part) & (comp["name"] == key)].median_pct.iloc[0] for part in ("acid titrations", "other")}
        rows.append(" & ".join([lab, f"${med:+.1f}$", f"${cp['acid titrations']:+.1f}$", f"${cp['other']:+.1f}$",
                                better, f"{tail.loc[key, 'share_pct']:.1f}"]) + r" \\")
    beat = {tf: int(x.n_targets.iloc[0] - x.pls_better.iloc[0])
            for tf in ["KUMO-TABULAR", "TABPFN-V3.5"] for x in [gap[(gap.tfm == tf) & (gap.part == "all")]]}
    n_t = int(gap.n_targets.iloc[0])
    tfm = (f"Kumo and TabPFN-3.5 each beat \\acrshort{{pls}} with its per-task \\acrshort{{cv}} recipe on {beat['KUMO-TABULAR']} of the {n_t} targets"
           if beat["KUMO-TABULAR"] == beat["TABPFN-V3.5"] else
           f"Kumo and TabPFN-3.5 beat \\acrshort{{pls}} with its per-task \\acrshort{{cv}} recipe on {beat['KUMO-TABULAR']} and {beat['TABPFN-V3.5']} of the {n_t} targets")
    return "\n".join([
        r"\begin{table}[tbp]", r"\centering", r"\renewcommand{\baselinestretch}{1}\footnotesize",
        r"\caption{\textbf{On small data per-task \acrshort{cv} keeps its lead over the family recipe and avoids most large failures.}",
        (r"The 15 benchmark targets (all regression) with fewer than 50 labeled spectra, 13 models; global and family recipes as in the benchmark (\cref{sec:outcomes} of the main article)."
         if merged else
         r"15 targets (all regression) with fewer than 50 labeled spectra, 13 models; the global and family recipes are selected on the main benchmark (\cref{sec:outcomes} of the main article)."),
        r"Median: change in \acrshort{rmse} against \texttt{none} (\%), median over the models, then over the targets; Titrations, Other: median over the (model, target) pairs of the ten acid titrations and of the other five targets; "
        r"\acrshort{cv} better: targets on which per-task \acrshort{cv} beats the rule; $>$50\% worse: share of pairs whose \acrshort{rmse} the rule raises by more than 50\%.",
        f"The model explains a median of {100 * var.share_model:.0f}\\% of the variance in log \\acrshort{{rmse}} across a target's configurations, the recipe {100 * var.share_recipe:.0f}\\%; without preprocessing, {tfm}.}}",
        r"\label{tab:small_data}", r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
        r"Rule & Median & Titrations & Other & \acrshort{cv} better & $>$50\% worse \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])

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


def absolute_table(analysis: Path) -> str:
    """ESI: how well the targets are predicted at all. Regression per dataset: the
    median Q^2 of the best model without preprocessing, and the median maximum gain, the change in
    RMSE from that model to the best (model, recipe) configuration (chosen on the test folds, the oracle;
    the Q^2 of the best configuration would round the near-perfect targets to 1.00); classification per target: chance level and balanced accuracy of the same two
    configurations (``native/absolute_performance.csv``)."""
    a = pd.read_csv(analysis.parent / "native_effects" / "absolute_performance.csv")
    meta = json.loads((REPO_ROOT / "configs/dataset_metadata.json").read_text())
    name = lambda d: (meta[d]["display_name"].replace("&", r"\&").replace("_", r"\_")  # noqa: E731
                      .replace("Streptococcus thermophilus", r"\textit{Streptococcus thermophilus}"))  # as tables/datasets.tex
    r_all = a[a.task_type == "regression"]
    # oracle of the main article: per (model, target) pair the best recipe on its test folds (log RMSE ratio vs none)
    P = pd.read_csv(analysis.parent / "native_effects" / "selection_pairs_regression.csv")
    P = P[P["key"].isin(r_all["key"])]
    # targets with Q^2 >= 0.90 per dataset: the main text quotes the per-target count
    reg = r_all.groupby("dataset").agg(n=("key", "size"), none=("r2_none", "median"),
                                       hi=("r2_none", lambda s: int((s >= 0.90).sum())))
    reg["gain"] = 100 * np.expm1(P.groupby("dataset")["oracle"].median())
    reg = reg.sort_values("none", ascending=False)
    cls = a[a.task_type == "classification"].copy()
    PC = pd.read_csv(analysis.parent / "native_effects" / "selection_pairs_classification.csv")  # stored: minus the change in BA
    cls["gain"] = cls["key"].map(-100 * PC.groupby("key")["oracle"].median())
    cls = cls.sort_values("ba_none", ascending=False)
    f2 = lambda x: f"${x:.2f}$"  # noqa: E731
    pct = lambda x: f"${x:.0f}$" if abs(x) >= 0.5 else "$0$"  # noqa: E731
    rrows = [f"{name(d)} & {int(r.n)} & {int(r.hi)} & {f2(r.none)} & {pct(r.gain)} \\\\" for d, r in reg.iterrows()]
    crows = [f"{name(r.dataset)} & {f2(r.chance_ba)} & {f2(r.ba_none)} & ${r.gain:+.1f}$ \\\\" for r in cls.itertuples()]
    # no caption note; the ESI text quotes only what the rows show. Fail loudly if a classification target
    # lies near chance, so the text can say so.
    near = cls[cls.ba_best - cls.chance_ba < 0.10]
    assert near.empty, f"classification targets within 10 pp of chance: {list(near.key)}"
    return "\n".join([
        r"\begin{table*}[tbp]", r"\centering", r"\footnotesize",
        r"\caption{\textbf{Most targets are predicted well; the relative effects of the main article are measured on accurate models.}",
        r"$Q^2$: cross-validated $R^2$ over the out-of-fold predictions of the three outer folds; \texttt{none}: the best model without preprocessing; $Q^2 \geq 0.90$: targets of the dataset on which it reaches that value; $\Delta$\acrshort{rmse}, oracle: median change in \acrshort{rmse} over the dataset's (model, target) pairs from the model without preprocessing to the model with its best recipe on the test folds (the oracle of the main article), the largest gain preprocessing can give; $\Delta$\acrshort{ba}, oracle: the same in percentage points of \acrshort{ba}, over the target's models; chance: $1/K$ for $K$ classes.}",
        r"\label{tab:absolute}", r"\setlength{\tabcolsep}{4pt}",
        r"\begin{minipage}[t]{0.52\linewidth}\centering", r"\begin{tabular}[t]{@{}lrrrr@{}}", r"\toprule",
        r"\multicolumn{5}{@{}l}{\textit{Regression, medians per dataset}} \\",
        r"Dataset & Targets & $Q^2 \geq 0.90$ & $Q^2$ & $\Delta$\acrshort{rmse} (\%) \\",
        r" & & & \texttt{none} & oracle \\", r"\midrule", *rrows, r"\bottomrule", r"\end{tabular}", r"\end{minipage}\hfill",
        r"\begin{minipage}[t]{0.46\linewidth}\centering", r"\begin{tabular}[t]{@{}lrrr@{}}", r"\toprule",
        r"\multicolumn{4}{@{}l}{\textit{Classification, per target}} \\",
        r"Dataset & \multicolumn{2}{c}{\acrshort{ba}} & $\Delta$\acrshort{ba} (pp) \\", r" & chance & \texttt{none} & oracle \\", r"\midrule", *crows, r"\bottomrule", r"\end{tabular}", r"\end{minipage}",
        r"\end{table*}", ""])

def sensitivity_table(analysis: Path) -> str:
    """ESI: the main summaries with datasets and with dataset families as the unit.
    Datasets: median over (model, target) pairs with the dataset-clustered interval of the main article
    (``native/selection_rules.csv``, ``nested_selection.csv``); families: the median with every family weighted
    equally and its family-clustered interval (``native/family_weighted.csv``): four rules, task types stacked,
    one median and interval per unit."""
    nat = analysis.parent / "native_effects"
    sr, nst = pd.read_csv(nat / "selection_rules.csv"), pd.read_csv(nat / "nested_selection.csv")
    fw = pd.read_csv(nat / "family_weighted.csv")
    rules = [("global", "Global recipe"), ("family", "Family recipe"), ("nested", r"Per-task \acrshort{cv}"), ("oracle", "Oracle")]
    blocks = {"regression": r"Regression: \acrshort{rmse} (\%) $\downarrow$", "classification": r"Classification: \acrshort{ba} (pp) $\uparrow$"}

    def cells(f, med, lo, hi):
        m, ci = f"${f(med)}$", f"$[{f(lo)},\\,{f(hi)}]$"
        return [rf"\textcolor{{gray}}{{{m}}}", rf"\textcolor{{gray}}{{{ci}}}"] if lo <= 0 <= hi else [m, ci]

    rows = []
    for task in ["regression", "classification"]:
        f = FMT[task]
        if rows:
            rows.append(r"\addlinespace")
        rows.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\emph{{{blocks[task]}}}}} \\[0.1em]")
        for key, lab in rules:
            d = (nst if key == "nested" else sr)
            d = d[(d.task_type == task) & (d.rule == key)].iloc[0]
            w = fw[(fw.task_type == task) & (fw.kind == "rule") & (fw.name == key)].iloc[0]
            rows.append(" & ".join([lab, *cells(f, d.median_pct, d.median_lo_pct, d.median_hi_pct),
                                    *cells(f, w.family_weighted_median_pct, w.lo_pct, w.hi_pct)]) + r" \\")
    nf = {t: int(fw[fw.task_type == t].n_families.iloc[0]) for t in ["regression", "classification"]}
    return "\n".join([
        r"\begin{table}[tbp]", r"\centering", r"\footnotesize",
        r"\caption{\textbf{With dataset families as the unit the regression gains of the recipes chosen in advance shrink and the intervals widen; per-task \acrshort{cv} still gains most of the three rules.}",
        r"Change against \texttt{none}. Datasets: median over (model, target) pairs with the 95\% interval of a bootstrap over datasets, as in the main article; "
        + f"families: median with every dataset family weighted equally and the 95\\% interval of a bootstrap over families ({nf['regression']} regression and {nf['classification']} classification families). Gray: interval includes zero.}}",
        r"\label{tab:family_sensitivity}", r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}lrlrl@{}}", r"\toprule",
        r" & \multicolumn{2}{c}{Datasets} & \multicolumn{2}{c}{Families} \\", r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
        r"Rule & Median & 95\% interval & Median & 95\% interval \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis-dir", default=str(REPO_ROOT / "results/main_grid/analysis"))
    ap.add_argument("--unit", choices=["series", "dataset"], default="dataset",
                    help="Independence unit of the run (with or without --series-map)")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "results/paper_tables"))
    ap.add_argument("--tiny-dir", default=str(TINY_DIR),
                    help="tiny_mechanism_check.py output")
    args = ap.parse_args()
    analysis, out = Path(args.analysis_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "study1_recipe_ranks.tex").write_text(recipe_table(analysis, args.unit))
    if (analysis.parent / "native_effects").is_dir():
        (out / "native_model_gains.tex").write_text(native_model_table(analysis))
        (out / "selection_rules.tex").write_text(selection_rules_table(analysis))
        (out / "chem_vs_tfm.tex").write_text(chem_vs_tfm_table(analysis))
        (out / "small_data.tex").write_text(small_data_table(analysis, Path(args.tiny_dir)))
        (out / "absolute_performance.tex").write_text(absolute_table(analysis))
        (out / "family_sensitivity.tex").write_text(sensitivity_table(analysis))
        if (analysis.parent / "native_effects" / "calibration_check.csv").exists():
            (out / "calibration_check.tex").write_text(calibration_table(analysis))
    (out / "oracle_vs_used.tex").write_text(oracle_vs_used_table(analysis, args.unit))
    print(f"wrote tables to {out}")


if __name__ == "__main__":
    main()
