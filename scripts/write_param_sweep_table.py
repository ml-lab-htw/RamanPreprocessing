#!/usr/bin/env python3
r"""Write the paper's parameter-sweep table (``tables/study2_best.tex``) from the sweep analysis.

Reads the overall rows (all models pooled, targets weighted equally) of
``kfold_param_ablation_best_by_family.csv`` from the full and the split-matched run of
``analyze_kfold_param_ablation.py``. Best value, within-model and global gain with their
dataset-clustered intervals (``gain_*_ci_lo/hi``) come from the full run; the split-matched
column is the within-model gain of the split-matched run's own best value.

An edge marker (dagger) is set when the best value lies on the edge of the swept grid in a
parameter with more than two swept values; the grid is read from the variants that were
actually analysed (``kfold_param_ablation_effects.csv``), not from the config directory, which
also holds unfitted variants.

    python scripts/write_param_sweep_table.py \
        --analysis-dir results/parameter_sweep/analysis \
        --split-matched-dir results/parameter_sweep/split_matched
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import analyze_param_ablation as apa  # noqa: E402


# (group, row label, default as printed, parameters in print order)
GROUPS = [
    ("sg", r"\acrshort{sg} smoothing $(w,o)$", r"$(9,3)$", ["prep_denoise_wl", "prep_denoise_po"]),
    ("derivative", r"\acrshort{sg} first derivative $(w,o)$", r"$(11,2)$", ["prep_deriv_wl", "prep_deriv_po"]),
    ("asls", r"\acrshort{asls} $(\lambda,\alpha)$", r"$(10^5,\,0.01)$", ["prep_bl_lam", "prep_bl_p"]),
    ("airpls", r"\acrshort{airpls} $\lambda$", r"$10^5$", ["prep_airpls_lam"]),
    ("arpls", r"\acrshort{arpls} $\lambda$", r"$10^5$", ["prep_arpls_lam"]),
    ("emsc", r"\acrshort{emsc} $Q$", r"$4$", ["prep_emsc_poly_order"]),
    ("wavelet", r"Wavelet $L$", r"$4$", ["prep_wavelet_level"]),
    ("crr", r"\acrshort{crr} $(\tau,m)$", r"$(6,3)$", ["prep_crr_threshold", "prep_crr_kernel_size"]),
    ("gcu", r"\acrshort{gcu} $\rho$", r"$16$", ["prep_gcu_rho"]),
    ("lvse", r"\acrshort{lvse} $(R,\kappa)$", r"$(16,4)$", ["prep_lvse_n_regions", "prep_lvse_k_per_region"]),
]
TASKS = ["classification", "regression"]


def _num(v: float) -> str:
    """Print one parameter value: powers of ten for penalties, integers or short decimals else."""
    if v >= 1000:
        return f"10^{round(math.log10(v))}"
    return f"{int(v)}" if float(v).is_integer() else f"{v:g}"


def _value(params: dict, keys: list[str]) -> str:
    parts = [_num(params[k]) for k in keys]
    if len(parts) == 1:
        return parts[0]
    return "(" + ",\\,".join(parts) + ")" if any("^" in p for p in parts) else "(" + ",".join(parts) + ")"


def _gain(x: float) -> str:
    if abs(x) < 5e-4:
        return "0"
    return f"{x:.3f}"


def _ci(p: float, lo: float, hi: float, bold: bool) -> str:
    core = rf"\mathbf{{{_gain(p)}}}" if bold else _gain(p)
    return f"${core}_{{[{_gain(lo)},\\,{_gain(hi)}]}}$"


def _overall(d: Path) -> pd.DataFrame:
    b = pd.read_csv(d / "kfold_param_ablation_best_by_family.csv")
    b = b[(b.aggregation_level == "overall") & (b.aggregation_unit == "target")]
    return b.set_index(["knob_group", "task_type"])


def _grids(d: Path) -> dict:
    variants = apa._variants(REPO_ROOT / "configs" / "param_ablation", "paramabl_").set_index("variant")
    used = pd.read_csv(d / "kfold_param_ablation_effects.csv", usecols=["knob_group", "variant"]).drop_duplicates()
    out = {}
    for g, keys in [(g, k) for g, _, _, k in GROUPS]:
        v = variants.loc[variants.index.intersection(used[used.knob_group == g].variant)]
        out[g] = {k: sorted(v[k].dropna().unique()) for k in keys}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis-dir", type=Path, default=REPO_ROOT / "results/parameter_sweep/analysis")
    ap.add_argument("--split-matched-dir", type=Path,
                    default=REPO_ROOT / "results/parameter_sweep/split_matched")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results/paper_tables/study2_best.tex")
    args = ap.parse_args()

    full, sm, grids = _overall(args.analysis_dir), _overall(args.split_matched_dir), _grids(args.analysis_dir)
    # GCU refits are not reproducible (unseeded NMF init), so its row competes for no bold .
    ranked = [g for g, *_ in GROUPS if g != "gcu"]
    best_col = {(t, c): max(full.loc[(g, t), c] for g in ranked if (g, t) in full.index)
                for t in TASKS for c in ["gain_s1_within", "gain_s1_global"]}
    best_sm = {t: max(sm.loc[(g, t), "gain_s1_within"] for g in ranked if (g, t) in sm.index) for t in TASKS}

    max_within = max(best_col[(t, "gain_s1_within")] for t in TASKS)
    max_global = max(best_col[(t, "gain_s1_global")] for t in TASKS)
    rows = []
    for g, label, default, keys in GROUPS:
        cells = [label, default]
        for t in TASKS:
            r, s = full.loc[(g, t)], sm.loc[(g, t)]
            params = json.loads(r.best_value)
            if r.best_is_default:
                value = "--"
            else:
                edge = any(len(grids[g][k]) > 2 and params[k] in (grids[g][k][0], grids[g][k][-1]) for k in keys)
                value = f"${_value(params, keys)}$" + (r"$^{\dagger}$" if edge else "")
            sm_val = "0" if s.best_is_default else f"{s.gain_s1_within:.3f}"
            if g != "gcu" and not s.best_is_default and s.gain_s1_within == best_sm[t]:
                sm_val = rf"\textbf{{{sm_val}}}"
            cells += [value,
                      _ci(r.gain_s1_within, r.gain_s1_within_ci_lo, r.gain_s1_within_ci_hi,
                          g != "gcu" and r.gain_s1_within == best_col[(t, "gain_s1_within")]),
                      _ci(r.gain_s1_global, r.gain_s1_global_ci_lo, r.gain_s1_global_ci_hi,
                          g != "gcu" and r.gain_s1_global == best_col[(t, "gain_s1_global")]),
                      sm_val]
        rows.append(" & ".join(cells) + r" \\")


    tex = [r"\begin{table*}[tbp]", r"\centering",
           r"\renewcommand{\baselinestretch}{1}\footnotesize",
           rf"\caption{{\textbf{{Tuning a preprocessing parameter beats its default by at most {max_within:.2f} in within-model score and by no more than {max_global:.2f} in global score, so it matters less than the choice of recipe.}}",
           r"Most best values lie at the edge of their grid ($^{\dagger}$), so these gains are lower bounds; the largest classification gains, from smoother baselines, rest largely on two large datasets whose folds in the sweep differ from the main grid's and shrink on the split-matched configurations.",
           r"Best swept value per parameter group and task type and its gain over the main-grid default, pooled over the robustness models (\cref{sec:appendix_protocols}) on the \numStudyTwoSharedTargets{} targets shared with the main grid.",
           r"Within, Global: gain in within-model and global score; subscripts: 95\% bootstrap intervals that re-select the best value in every resample, so the within-model lower bound cannot be negative; bold: largest gain per column, \acrshort{gcu} excluded.",
           r"Split-matched: within-model gain of the best value re-selected on the configurations whose training folds match the main grid's (\cref{sec:param_validation}), which can differ from the full set's best value and gain where the full set's best value is the default.",
           r"--: the default is itself the best value; $^{\dagger}$: best value on the edge of its grid (\cref{tab:tf_defaults}).",
           r"\acrshort{gcu} $\rho$: refits of \acrshort{gcu} on identical folds differ by 0.017 in within-model score on average (unseeded initialisation, \cref{sec:param_validation}), the same order as the gains of this row, which are therefore not interpreted.}",
           r"\label{tab:study2_best}", r"\setlength{\tabcolsep}{3pt}", r"\resizebox{\linewidth}{!}{%",
           r"\begin{tabular}{@{}llllllllll@{}}", r"\toprule",
           r" & & \multicolumn{4}{c}{Classification} & \multicolumn{4}{c}{Regression} \\",
           r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
           r"Parameter group & Default & Best & Within $\uparrow$ & Global $\uparrow$ & Split-matched $\uparrow$ & Best & Within $\uparrow$ & Global $\uparrow$ & Split-matched $\uparrow$ \\",
           r"\midrule", *rows, r"\bottomrule", r"\end{tabular}%", "}", r"\end{table*}", ""]
    args.out.write_text("\n".join(tex))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
