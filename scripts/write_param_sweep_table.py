#!/usr/bin/env python3
r"""Write the paper's parameter-sweep table (``tables/study2_best.tex``) from the sweep analysis.

Reads ``kfold_param_ablation_best_median.csv`` (``scripts/sweep_best_median.py``): per parameter
group and task type the best swept value by the median change against the default over the
(model, target) pairs, pooled over models, with a dataset-clustered interval that re-selects the
best value in every resample. Gray where the interval includes zero.

    python scripts/write_param_sweep_table.py \
        --analysis-dir results/parameter_sweep/analysis
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from table_align import ALIGN, EMPTY, aligned  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]


# (group, step label, rows of (parameter key or key pair, parameter label)); names as in Table S3
GROUPS = [
    ("sg", r"\acrshort{sg} smoothing", [("prep_denoise_wl", r"window $w$"), ("prep_denoise_po", r"polynomial order $o$")]),
    ("derivative", r"\acrshort{sg} first derivative", [(("prep_deriv_wl", "prep_deriv_po"), r"$(w, o)$")]),
    ("asls", r"\acrshort{asls}", [("prep_bl_lam", r"smoothness $\lambda$"), ("prep_bl_p", r"asymmetry $\alpha$")]),
    ("airpls", r"\acrshort{airpls}", [("prep_airpls_lam", r"smoothness $\lambda$")]),
    ("arpls", r"\acrshort{arpls}", [("prep_arpls_lam", r"smoothness $\lambda$")]),
    ("emsc", r"\acrshort{emsc}", [("prep_emsc_poly_order", r"polynomial order $Q$")]),
    ("wavelet", r"Wavelet denoising", [("prep_wavelet_level", r"levels $L$")]),
    ("crr", r"\acrshort{crr}", [("prep_crr_threshold", r"threshold $\tau$"), ("prep_crr_kernel_size", r"neighbor half-width $m$")]),
    ("gcu", r"\acrshort{gcu}", [("prep_gcu_rho", r"requested rank $\rho$")]),
    ("lvse", r"\acrshort{lvse}", [("prep_lvse_n_regions", r"regions $R$"), ("prep_lvse_k_per_region", r"per-region rank $\kappa$")]),
    ("avgpool", r"Average pooling", [("prep_avgpool_size", r"window and stride $q$")]),
    ("decimate", r"Decimation", [("prep_decimate_step", r"stride $q$")]),
]
PREFIX = {"sg": "sg_", "derivative": "deriv_", "asls": "asls_", "airpls": "airpls_", "arpls": "arpls_", "emsc": "emsc_",
          "wavelet": "wavelet_", "crr": "crr_", "gcu": "gcu_", "lvse": "lvse_", "avgpool": "avgpool_", "decimate": "decimate_"}
TASKS = ["classification", "regression"]


def _num(v: float) -> str:
    """Print one parameter value: powers of ten for penalties, integers or short decimals else."""
    if v >= 100 and float(math.log10(v)).is_integer():
        return f"10^{round(math.log10(v))}"
    return f"{int(v)}" if float(v).is_integer() else f"{v:g}"


def _value(params: dict, keys: list[str]) -> str:
    parts = [_num(params[k]) for k in keys]
    if len(parts) == 1:
        return parts[0]
    return "(" + ",\\,".join(parts) + ")" if any("^" in p for p in parts) else "(" + ",".join(parts) + ")"


def _param(params: dict, key) -> str:
    """One row's value: a single parameter, or a (w, o) pair."""
    if isinstance(key, tuple):
        return "(" + ", ".join(_num(params[k]) for k in key) + ")"
    return _num(params[key])


def fitted_variants() -> list[str]:
    """The variants the sweep was fitted with (83 with the ``none`` reference): those in its published fold
    scores, without the method-alone ``*_only`` variants, which the paper does not report."""
    s = pd.read_csv(REPO_ROOT / "results/parameter_sweep/fold_scores.csv.gz", usecols=["recipe"])
    return sorted(r for r in s["recipe"].unique() if not r.endswith("_only"))


def _swept(group: str, key) -> str:
    """Swept values of one parameter, from the configs of the fitted sweep variants."""
    vals = set()
    for v in fitted_variants():
        if v.startswith(PREFIX[group]):
            pp = json.loads((REPO_ROOT / f"configs/param_ablation/{v}.json").read_text())["preprocessing_params"]
            vals.add(tuple(pp[k] for k in key) if isinstance(key, tuple) else pp[key])
    if isinstance(key, tuple):
        pairs = ["(" + ", ".join(_num(x) for x in t) + ")" for t in sorted(vals)]
        return r"$\{" + "$, $".join(pairs) + r"\}$"   # in braces like the other rows
    # one math piece per value, so a long set can wrap at its commas
    xs = [_num(x) for x in sorted(vals)]
    return r"$\{" + "$, $".join(xs) + r"\}$"


def _gain(x: float) -> str:
    if abs(x) < 5e-4:
        return "0"
    return f"{x:.3f}"


def _ci(p: float, lo: float, hi: float, bold: bool) -> str:
    core = rf"\mathbf{{{_gain(p)}}}" if bold else _gain(p)
    return f"${core}_{{[{_gain(lo)},\\,{_gain(hi)}]}}$"


def _overall(d: Path) -> pd.DataFrame:
    return pd.read_csv(d / "kfold_param_ablation_best_median.csv").set_index(["knob_group", "task_type"])


def _chg(g: float, task: str) -> float:
    """Native gain (minus log RMSE ratio, or balanced-accuracy difference) -> printed change:
    % RMSE (negative = better) or pp of balanced accuracy (positive = better)."""
    return 100.0 * (math.exp(-g) - 1.0) if task == "regression" else 100.0 * g


# A change spans three decimal-aligned columns (scripts/table_align.py).
CHG_COLS, CHG_EMPTY = ALIGN, EMPTY


def _chg_ci(r, task: str, bold: bool) -> str:
    p, a, b = (_chg(r[c], task) for c in ("gain_native_median", "gain_native_median_ci_lo", "gain_native_median_ci_hi"))
    lo, hi = min(a, b), max(a, b)
    f = (lambda x: "0" if abs(x) < 0.05 else f"{x:+.1f}")
    # gray where the printed interval includes zero (a bound that prints as 0 counts)
    return aligned(f(p), rf"[{f(lo)},\,{f(hi)}]", gray=round(lo, 1) <= 0 <= round(hi, 1), bold=bold)


def _gcu_refit_noise(d: Path) -> dict:
    """Mean absolute native difference between the sweep's gcu default and the benchmark's gcu
    fits on identical folds, per task type (GCU's NMF turns tiny differences between copies of the
    spectra into different fits)."""
    c = pd.read_csv(d / "kfold_param_ablation_default_vs_study1_cells.csv")
    c = c[(c.knob_group == "gcu") & (c.same_split == 1)]
    out = {}
    for t, g in c.groupby("task_type"):
        for stat in ("mean", "median"):
            x = getattr(g["abs_diff_native"], stat)()
            out[f"{t}_{stat}"] = 100.0 * (math.exp(x) - 1.0) if t == "regression" else 100.0 * x
    out["identical"] = float(c["identical"].mean())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis-dir", type=Path, default=REPO_ROOT / "results/parameter_sweep/analysis")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results/paper_tables/study2_best.tex")
    args = ap.parse_args()

    full = _overall(args.analysis_dir)
    ranked = {t: [g for g, *_ in GROUPS] for t in TASKS}
    best_col = {t: max(full.loc[(g, t), "gain_native_median"] for g in ranked[t]) for t in TASKS}
    max_reg = -_chg(best_col["regression"], "regression")
    max_cls = _chg(best_col["classification"], "classification")
    # GCU refits are not exactly reproducible (see _gcu_refit_noise), so the median change of its row
    # is interpreted like every other only while the median refit difference stays below a tenth of the
    # largest change the table reports. On the 104 benchmark targets it is 0.15% RMSE / 0.007 pp BA
    # against 2.6% / 1.2 pp.
    noise = _gcu_refit_noise(args.analysis_dir)
    assert noise["regression_median"] < 0.1 * max_reg and noise["classification_median"] < 0.1 * max_cls, \
        (noise, max_reg, max_cls)
    rows = []
    for g, label, params in GROUPS:
        res = {t: full.loc[(g, t)] for t in TASKS}
        best = {t: json.loads(res[t].best_value) for t in TASKS}
        dflt = json.loads(res[TASKS[0]].default_value)
        for i, (key, plabel) in enumerate(params):
            n = len(params)
            name = (rf"\multirow[t]{{{n}}}{{*}}{{{label}}}" if n > 1 else label) if i == 0 else ""
            cells = [name, plabel, f"${_param(dflt, key)}$", _swept(g, key)]
            for t in TASKS:
                r = res[t]
                cells.append("--" if r.best_is_default else f"${_param(best[t], key)}$")
                cells.append(_chg_ci(r, t, r.gain_native_median == best_col[t]) if i == 0 else CHG_EMPTY)
            rows.append(" & ".join(cells) + r" \\")
        rows.append(r"\addlinespace[3pt]")
    rows = rows[:-1]
    tex = [r"\begin{table*}[tbp]", r"\centering",
           r"\renewcommand{\baselinestretch}{1}\footnotesize",
           rf"\caption{{\textbf{{Tuning a preprocessing parameter raises \acrshort{{ba}} by at most {max_cls:.1f}~pp and lowers the regression error by at most {max_reg:.1f}\% against its default, less than the choice of recipe gains.}}",
           r"Default: the benchmark's value (\cref{sec:appendix_theory}); best: the tested value with the largest median change against the default per step and task type, pooled over models (\cref{sec:appendix_protocols}) on the \numStudyOneTargets{} benchmark targets.",
           r"$\Delta$: median change of the best against the default value over the (model, target) pairs in \acrlong{ba} (pp, positive = better) or \acrshort{rmse} (\%, negative = better); subscripts: 95\% bootstrap intervals that re-select the best value in every resample, so the interval cannot extend to the side of a loss; gray where the interval includes zero; bold: largest gain per column.",
           r"--: the default is itself the best value.",
           r"The best value is the best on the test folds, an upper bound for a value chosen on the training folds.",
           rf"\acrshort{{gcu}} $\rho$: refits of \acrshort{{gcu}} on identical folds do not reproduce the score exactly; they differ by a median of {noise['classification_median']:.2f}~pp and {noise['regression_median']:.2f}\% (mean {noise['classification_mean']:.1f}~pp and {noise['regression_mean']:.1f}\% \acrshort{{rmse}}), less than a tenth of the largest change in this table.}}",
           r"\label{tab:study2_best}", r"\setlength{\tabcolsep}{3pt}",
           rf"\begin{{tabularx}}{{\textwidth}}{{@{{}}lll>{{\raggedright\arraybackslash}}Xl{CHG_COLS}l{CHG_COLS}@{{}}}}", r"\toprule",
           r" & & & & \multicolumn{4}{c}{Classification} & \multicolumn{4}{c}{Regression} \\",
           r"\cmidrule(lr){5-8}\cmidrule(lr){9-12}",
           r"Step & Parameter & Default & Candidate values & Best & \multicolumn{3}{c}{$\Delta$\,\acrshort{ba} (pp)} & Best & \multicolumn{3}{c}{$\Delta$\,\acrshort{rmse} (\%)} \\",
           r"\midrule", *rows, r"\bottomrule", r"\end{tabularx}", r"\end{table*}", ""]
    args.out.write_text("\n".join(tex))
    print("wrote", args.out)
    print(f"gcu refit noise: {noise}")


if __name__ == "__main__":
    main()
