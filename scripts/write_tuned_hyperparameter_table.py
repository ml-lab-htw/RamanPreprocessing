#!/usr/bin/env python3
r"""ESI table of the tuned-model check (``tab:tuned_hyperparameters``), in the format of the parameter
sweep's table (``tab:study2_best``, ``scripts/write_param_sweep_table.py``), so both report their changes
comparably.

Per tuned model and task type: the median change of the tuned fit against the benchmark's default fit
over the (recipe, target) pairs, all 26 recipes on the 104 benchmark targets (arm A,
``cells_26/cell_scores_A.csv`` against ``cell_scores_baseA.csv``, repeat 0, fold scores averaged per
cell; the all-tied pools of ``degenerate_pools.csv`` dropped), with a 95% dataset-clustered bootstrap
interval. Native change as in the sweep table: % RMSE (negative = better), pp of balanced accuracy
(positive = better). Unlike the sweep's best value, the tuned value is chosen on the training folds
only, so there is no selection to repeat in the bootstrap.

    python scripts/write_tuned_hyperparameter_table.py   # -> <paper>/tables/tuned_hyperparameters.tex
"""
from __future__ import annotations

import argparse
import binascii
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sweep_best_median import weighted_median  # noqa: E402
from write_param_sweep_table import CHG_COLS, CHG_EMPTY, _chg_ci  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "results/design_checks/tuned_models"
TASKS = ("classification", "regression")
# model key, label, rows of (hyperparameter, default, searched values)
ROWS = [
    ("PLS", r"\acrshort{pls}", [("latent components", "10", r"$\{1, \ldots, 30\}$")]),
    ("PCR", r"\acrshort{pcr}", [("principal components", "20", r"$\{1, \ldots, 50\}$")]),
    ("PCALDA", r"\acrshort{pcalda}", [("principal components", "30", r"$\{1, \ldots, 60\}$")]),
    ("RIDGE", "Ridge", [(r"penalty $\alpha$", "1", r"$\{10^{-6}, 10^{-5.5}, \ldots, 10^{6}\}$")]),
    ("SVM", r"\acrshort{svm}", [(r"penalty $C$", "1", r"log-uniform on $[10^{-2}, 10^{2}]$"),
                                (r"kernel width $\gamma$", r'\texttt{"scale"}',
                                 r'$\{$\texttt{"scale"}, \texttt{"auto"}$\}$'),
                                (r"tube width $\varepsilon$ (\acrshort{svr})", "0.1", "--")]),
]


def cell_means(path: Path, deg: pd.DataFrame) -> pd.Series:
    c = pd.read_csv(path, low_memory=False, usecols=["model", "recipe", "key", "dataset", "task_type", "repeat", "score"])
    c = c[c["repeat"] == 0].merge(deg.assign(_d=1), on=["model", "key"], how="left")
    c = c[c["_d"].isna()]
    return c.groupby(["task_type", "model", "dataset", "key", "recipe"])["score"].mean()


def median_ci(gain: pd.Series, n_boot: int, seed_key: str) -> dict:
    datasets = gain.index.get_level_values("dataset")
    uniq = sorted(set(datasets))
    row = np.array([uniq.index(d) for d in datasets])
    rng = np.random.default_rng(binascii.crc32(seed_key.encode()))
    counts = np.stack([np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq)) for _ in range(n_boot)])
    w = counts[:, row]
    w = w[w.sum(axis=1) > 0]
    draws = weighted_median(gain.to_numpy(), w)
    return {"gain_native_median": float(np.median(gain)), "gain_native_median_ci_lo": float(np.percentile(draws, 2.5)),
            "gain_native_median_ci_hi": float(np.percentile(draws, 97.5)), "n_pairs": len(gain), "n_datasets": len(uniq)}


def svm_recipes(base: pd.Series, tuned: pd.Series, out: Path) -> None:
    """The SVM's recipe effects at default and tuned hyperparameters: per recipe, the median over targets
    of the change against ``none`` (% RMSE, pp BA). Quoted in the main text (Results, robustness checks;
    the Conclusion's family-recipe recommendation)."""
    rows = []
    for lab, s in (("default", base), ("tuned", tuned)):
        for t in TASKS:
            x = s.loc[(t, "SVM")].droplevel("dataset").unstack("recipe")
            chg = 100.0 * (x.div(x["none"], axis=0) - 1.0) if t == "regression" else 100.0 * x.sub(x["none"], axis=0)
            for r, v in chg.median().drop("none").items():
                rows.append({"hyperparameters": lab, "task_type": t, "recipe": r, "median_change": v, "n_targets": len(x)})
    d = pd.DataFrame(rows)
    d.to_csv(out, index=False)
    for (lab, t), g in d.groupby(["hyperparameters", "task_type"]):
        b = g.sort_values("median_change", ascending=t == "regression").iloc[0]
        a = g.set_index("recipe").loc["all", "median_change"]
        print(f"SVM {lab} {t}: best {b.recipe} {b.median_change:+.1f}, all {a:+.1f} ({int(b.n_targets)} targets)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-bootstrap", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=ROOT / "results/paper_tables/tuned_hyperparameters.tex")
    ap.add_argument("--csv-dir", type=Path, default=D / "comparison", help="where the two CSVs of the comparison go")
    a = ap.parse_args()
    deg = pd.concat([pd.read_csv(D / f"{n}/degenerate_pools.csv", usecols=["model", "key"])
                     for n in ("main_grid_analysis", "analysis")]).drop_duplicates()
    base, tuned = cell_means(D / "main_grid_fold_scores.csv.gz", deg), cell_means(D / "fold_scores.csv.gz", deg)
    svm_recipes(base, tuned, a.csv_dir / "svm_recipe_change.csv")
    j = pd.concat([base.rename("base"), tuned.rename("tuned")], axis=1).dropna()
    res = {}
    for (task, model), g in j.groupby(level=["task_type", "model"]):
        if model not in {m for m, _, _ in ROWS}:
            continue
        gain = -np.log(g["tuned"] / g["base"]) if task == "regression" else g["tuned"] - g["base"]
        res[(task, model)] = median_ci(gain, a.n_bootstrap, f"{task}|{model}")
        r = res[(task, model)]
        print(f"{task} {model}: median gain {r['gain_native_median']:+.4f} [{r['gain_native_median_ci_lo']:+.4f}, "
              f"{r['gain_native_median_ci_hi']:+.4f}] over {r['n_pairs']} pairs, {r['n_datasets']} datasets", flush=True)
    best = {t: max(r["gain_native_median"] for (tt, _), r in res.items() if tt == t) for t in TASKS}
    pd.DataFrame([{"task_type": t, "model": m, **r} for (t, m), r in res.items()]).to_csv(
        a.csv_dir / "tuned_change_median.csv", index=False)

    def pct(t: str, m: str) -> float:
        g = res[(t, m)]["gain_native_median"]
        return 100.0 * (np.exp(-g) - 1.0) if t == "regression" else 100.0 * g

    lin = ("PLS", "PCR", "PCALDA", "RIDGE")
    lin_cls = max(abs(pct("classification", m)) for m in lin)
    lin_reg = max(abs(pct("regression", m)) for m in lin if ("regression", m) in res)
    body = []
    for model, label, hps in ROWS:
        cells = []
        for t in TASKS:
            r = res.get((t, model))
            cells.append(r"\multicolumn{3}{c}{--}" if r is None else _chg_ci(pd.Series(r), t, r["gain_native_median"] == best[t]))
        n = len(hps)
        for i, (hp, default, values) in enumerate(hps):
            first = i == 0
            name = (rf"\multirow[t]{{{n}}}{{*}}{{{label}}}" if n > 1 else label) if first else ""
            chg = cells if first else [CHG_EMPTY, CHG_EMPTY]
            body.append(f"{name} & {hp} & {default} & {values} & {chg[0]} & {chg[1]} \\\\")
        body.append(r"\addlinespace[3pt]")
    body = body[:-1]
    # the best tuned model of each
    # target, recipe chosen in hindsight, against the best TFM of the target on the raw spectra
    # (chemometric_vs_foundation.py -> native/tuned_vs_tfm.csv: RMSE ratio tuned/TFM, BA difference in pp)
    tv = pd.read_csv(ROOT / "results/main_grid/native_effects/tuned_vs_tfm.csv")
    tv = tv[(tv.foundation == "best") & (tv.tuned_rule == "oracle")].set_index("task_type")
    vs = []
    for task in TASKS:
        x = tv.loc[task]
        if task == "regression":  # gain scale of the rows above: minus the log RMSE ratio
            g = {"gain_native_median": -np.log(x["median"]), "gain_native_median_ci_lo": -np.log(x.median_hi),
                 "gain_native_median_ci_hi": -np.log(x.median_lo)}
        else:
            g = {"gain_native_median": x["median"] / 100, "gain_native_median_ci_lo": x.median_lo / 100,
                 "gain_native_median_ci_hi": x.median_hi / 100}
        vs.append(_chg_ci(pd.Series(g), task, False))
    body += [r"\midrule",
             rf"Best tuned & \multicolumn{{3}}{{l}}{{against the best \acrshort{{tfm}} on the raw spectra}} & {vs[0]} & {vs[1]} \\"]
    tex = [r"\begin{table*}[tbp]", r"\centering", r"\renewcommand{\baselinestretch}{1}\footnotesize",
           rf"\caption{{\textbf{{Tuning helps the \acrshort{{svm}} most, raising \acrshort{{ba}} by {abs(pct('classification', 'SVM')):.1f}~pp and lowering \acrshort{{rmse}} by {abs(pct('regression', 'SVM')):.1f}\%; the linear models by at most {lin_cls:.1f}~pp and {lin_reg:.1f}\%; in regression the best tuned model still trails the best \acrshort{{tfm}} on the raw spectra.}}",
           r"Default: the benchmark's value (\cref{sec:models} of the main article); the grids in braces are searched by an inner five-fold \acrshort{cv} on each training fold, the \acrshort{svm} draws ten random configurations of $C$ and $\gamma$.",
           r"$\Delta$: median change of the tuned against the default fit over the (recipe, target) pairs; subscripts, gray and bold as in \cref{tab:study2_best}; --: \acrshort{pcalda} only classifies. Best tuned: the best tuned model of each target with its best recipe against the best \acrshort{tfm} without preprocessing, median over the targets.}",
           r"\label{tab:tuned_hyperparameters}", r"\setlength{\tabcolsep}{3pt}",
           rf"\begin{{tabular}}{{@{{}}llll{CHG_COLS}{CHG_COLS}@{{}}}}", r"\toprule",
           r"Model & Hyperparameter & Default & Candidate values & \multicolumn{3}{c}{$\Delta$\,\acrshort{ba} (pp) $\uparrow$} & \multicolumn{3}{c}{$\Delta$\,\acrshort{rmse} (\%) $\downarrow$} \\",
           r"\midrule", *body, r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    a.out.write_text("\n".join(tex))
    print(f"-> {a.out}", flush=True)


if __name__ == "__main__":
    main()
