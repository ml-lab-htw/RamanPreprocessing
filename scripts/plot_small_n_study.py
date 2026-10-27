#!/usr/bin/env python
r"""Study 9 (tiny datasets) figures, from ``scripts/analyze_small_n_study.py``'s CSVs.

Reuses ``plot_prep_effects_kfold.py``'s Study 1 renderers unchanged (same display names from
``configs/model_display_names.json``, family colours, Okabe-Ito palette, no suptitles, binary
stratum without whiskers) for the files whose CSVs share Study 1's schema, and adds three
Study-9-specific figures. Written to ``<analysis-dir>/figures/``:

  Shared with Study 1 (see plot_prep_effects_kfold.py for details):
    aggregation_robustness.png     normalised-score recipe ranking per stratum (target / dataset /
                                   domain aggregation, dataset-bootstrap CIs for regression)
    within_norm_heatmap_{regression,binary}.png, oracle_vs_used.png, win_rate_by_recipe.png,
    recipe_elo.png, cd_diagram_{stratum}[_{blocking}].png
  Study 9 only:
    heldout_fixed_best.png         per model: gain over `none` of the fixed-best recipe selected on
                                   a random half of the datasets and scored on the other half
                                   (mean, 2.5-97.5% over splits), next to the in-sample gain on the
                                   same evaluation half.
    per_dataset_selection.png      per model: mean within-model normalised score of the recipe
                                   picked per target on two folds and scored on the third, of the
                                   model's Study 1 fixed-best recipe and of `none`; right margin =
                                   % of targets where the per-target pick is worse than the Study 1
                                   fixed-best.
    selection_reliability_s1_vs_s9.png  per model: gain over `none` of that per-target pick in
                                   Study 9 vs the same procedure on Study 1 (n >= 50); right margin
                                   = % of targets where the pick is worse than `none` (S9 / S1).
    study1_vs_study9.png           left: per-recipe mean within-model normalised score, Study 1 vs
                                   Study 9 (pooled over the models in both), one panel per stratum;
                                   right: per-model Spearman rho with dataset-bootstrap CI.

Usage
-----
    python scripts/plot_small_n_study.py --config configs/small_n_study/manifest.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
import plot_prep_effects as ppe  # noqa: E402
import plot_prep_effects_kfold as ppk  # noqa: E402
import plot_style  # noqa: E402

REPO_ROOT = SCRIPTS_DIR.parent
STRATA = ["regression", "binary"]
POOLED = "__mean_over_models__"
POOLED_LABEL = "Mean over models"


def _label(model: str) -> str:
    return POOLED_LABEL if model == POOLED else ppk._mname(model)


def _model_rows(df: pd.DataFrame, families: pd.Series) -> list[str]:
    """Models in family order (first family on top), the pooled row at the bottom."""
    models = [m for m in df["model"].unique() if m != POOLED]
    order = ppk._model_order(families.reindex(models))
    return ([POOLED] if POOLED in set(df["model"]) else []) + order[::-1]


def _style_yticks(ax, rows: list[str], families: pd.Series) -> None:
    ax.set_yticks(range(len(rows)), [_label(m) for m in rows], fontsize=8)
    for lbl, model in zip(ax.get_yticklabels(), rows):
        lbl.set_color(plot_style.FAMILY_COLORS.get(families.get(model), "black"))
        if model == POOLED:
            lbl.set_fontweight("bold")


def _panel_title(task: str, n_targets: int, n_datasets: int) -> str:
    extra = " -- anecdotal" if task in ppk.NO_CI_STRATA else ""
    return f"{ppk.PANEL_LABEL[task]} ({n_targets} targets, {n_datasets} datasets){extra}"


def plot_heldout(heldout: pd.DataFrame, families: pd.Series, n_by_task: dict, out_dir: Path) -> None:
    tasks = ppk._tasks(heldout, STRATA)
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.8 * len(tasks), 4.6), sharex=True,
                             layout="constrained")
    for ax, task in zip(np.atleast_1d(axes), tasks):
        sub = heldout[heldout["task_type"] == task].set_index("model")
        rows = _model_rows(sub.reset_index(), families)
        sub = sub.loc[rows]
        y = np.arange(len(rows))
        mean = sub["heldout_gain_within_norm_mean"]
        err = (None if task in ppk.NO_CI_STRATA else
               np.vstack([(mean - sub["heldout_gain_within_norm_p2.5"]).clip(lower=0),
                          (sub["heldout_gain_within_norm_p97.5"] - mean).clip(lower=0)]))
        ax.errorbar(mean, y + 0.12, xerr=err, fmt="o", ms=4, color=plot_style.OKABE_ITO[4],
                    ecolor=plot_style.OKABE_ITO[4], elinewidth=0.8, capsize=1.5,
                    label="Held out (select on other half)")
        ax.plot(sub["insample_eval_half_gain_within_norm_mean"], y - 0.12, "D", ms=4,
                color=plot_style.OKABE_ITO[5], label="In sample (select on same half)")
        ax.axvline(0, color="black", lw=0.8, ls="--")
        _style_yticks(ax, rows, families)
        ax.set_title(_panel_title(task, *n_by_task[task]), fontsize=9)
        ax.set_xlabel("Fixed-best gain over none\n(within-model normalised score)")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, fontsize=7)
    ppk._save(fig, out_dir / "heldout_fixed_best.png")


ARMS = {  # column -> (label, colour, marker, y offset)
    "selected_norm": ("Per-target pick (2 folds -> 3rd)", plot_style.OKABE_ITO[2], "D", -0.22),
    "default_norm": ("Study 1 fixed-best recipe", plot_style.OKABE_ITO[4], "s", 0.0),
    "none_norm": ("none", plot_style.OKABE_ITO[5], "o", 0.22),
}


def plot_selection(summary: pd.DataFrame, families: pd.Series, n_by_task: dict, out_dir: Path) -> None:
    tasks = ppk._tasks(summary, STRATA)
    fig, axes = plt.subplots(1, len(tasks), figsize=(5.0 * len(tasks), 4.8), sharex=True,
                             layout="constrained")
    for ax, task in zip(np.atleast_1d(axes), tasks):
        sub = summary[summary["task_type"] == task].set_index("model")
        rows = _model_rows(sub.reset_index(), families)
        sub = sub.loc[rows]
        y = np.arange(len(rows))
        for col, (label, color, marker, off) in ARMS.items():
            err = None if task in ppk.NO_CI_STRATA else ppk._err(sub, col, task)
            ax.errorbar(sub[col], y + off, xerr=err, fmt=marker, ms=4, color=color, ecolor=color,
                        elinewidth=0.8, capsize=1.5, label=label)
        _style_yticks(ax, rows, families)
        ax.set_xlim(-0.02, 1.0)
        right = ax.secondary_yaxis("right")
        right.set_yticks(y, [f"{v:.0f}%" for v in sub["pct_worse_vs_default"]], fontsize=7)
        right.set_ylabel("% targets: pick worse than S1 fixed-best", fontsize=7)
        ax.set_title(_panel_title(task, *n_by_task[task]), fontsize=9)
        ax.set_xlabel("Mean within-model normalised score (held-out folds)")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, fontsize=7)
    ppk._save(fig, out_dir / "per_dataset_selection.png")


def plot_selection_reliability(s9: pd.DataFrame, s1: pd.DataFrame, families: pd.Series,
                               out_dir: Path) -> None:
    """Per model: gain over `none` of the per-target pick (2 folds -> 3rd), Study 9 vs the same
    procedure on Study 1 (n >= 50); right margin = % of targets where the pick is worse than
    `none`, Study 9 / Study 1."""
    tasks = [t for t in ppk._tasks(s9, STRATA) if t in set(s1["task_type"])]
    fig, axes = plt.subplots(1, len(tasks), figsize=(5.0 * len(tasks), 4.8), sharex=True,
                             layout="constrained")
    styles = {"Study 9 (n < 50)": (s9, plot_style.OKABE_ITO[2], "D", -0.15),
              "Study 1 (n >= 50)": (s1, plot_style.OKABE_ITO[0], "o", 0.15)}
    for ax, task in zip(np.atleast_1d(axes), tasks):
        rows = _model_rows(s9[s9["task_type"] == task], families)
        y = np.arange(len(rows))
        for label, (df, color, marker, off) in styles.items():
            sub = df[df["task_type"] == task].set_index("model").reindex(rows)
            err = None if task in ppk.NO_CI_STRATA else ppk._err(sub, "gain_vs_none", task)
            ax.errorbar(sub["gain_vs_none"], y + off, xerr=err, fmt=marker, ms=4, color=color,
                        ecolor=color, elinewidth=0.8, capsize=1.5, label=label)
        ax.axvline(0, color="black", lw=0.8, ls="--")
        _style_yticks(ax, rows, families)
        a = s9[s9["task_type"] == task].set_index("model").reindex(rows)["pct_worse_vs_none"]
        b = s1[s1["task_type"] == task].set_index("model").reindex(rows)["pct_worse_vs_none"]
        right = ax.secondary_yaxis("right")
        right.set_yticks(y, [f"{u:.0f}% / {v:.0f}%" for u, v in zip(a, b)], fontsize=7)
        right.set_ylabel("% targets: pick worse than none (S9 / S1)", fontsize=7)
        ax.set_title(ppk.PANEL_LABEL[task] + (" -- anecdotal" if task in ppk.NO_CI_STRATA else ""),
                     fontsize=9)
        ax.set_xlabel("Per-target pick: gain over none\n(within-model normalised score, held-out folds)")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, fontsize=7)
    ppk._save(fig, out_dir / "selection_reliability_s1_vs_s9.png")


def plot_study1_vs_study9(recipes: pd.DataFrame, agree: pd.DataFrame, families: pd.Series,
                          out_dir: Path) -> None:
    from adjustText import adjust_text
    tasks = ppk._tasks(agree, STRATA)
    fig, axes = plt.subplots(2, len(tasks), figsize=(5.0 * len(tasks), 9.4), layout="constrained",
                             squeeze=False)
    for j, task in enumerate(tasks):
        ax = axes[0, j]
        pooled = recipes[(recipes["task_type"] == task) & (recipes["model"] == POOLED)]
        colors = [plot_style.OKABE_ITO[5] if r == "none" else plot_style.OKABE_ITO[4]
                  for r in pooled["recipe"]]
        ax.scatter(pooled["s1_within_norm"], pooled["s9_within_norm"], c=colors, s=18)
        texts = [ax.text(r.s1_within_norm, r.s9_within_norm, r.recipe, fontsize=6)
                 for r in pooled.itertuples()]
        lo = min(pooled["s1_within_norm"].min(), pooled["s9_within_norm"].min()) - 0.02
        hi = max(pooled["s1_within_norm"].max(), pooled["s9_within_norm"].max()) + 0.02
        ax.plot([lo, hi], [lo, hi], color="0.7", lw=0.8, ls=":")
        adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", color="0.6", lw=0.4))
        rho = agree[(agree["task_type"] == task) & (agree["model"] == POOLED)]["spearman"].iloc[0]
        ax.set_title(f"{ppk.PANEL_LABEL[task]}: pooled over models, Spearman {rho:+.2f}"
                     + (" (anecdotal)" if task in ppk.NO_CI_STRATA else ""), fontsize=9)
        ax.set_xlabel("Study 1: mean within-model normalised score")
        ax.set_ylabel("Study 9: mean within-model normalised score")

        ax = axes[1, j]
        sub = agree[agree["task_type"] == task].set_index("model")
        rows = _model_rows(sub.reset_index(), families)
        sub = sub.loc[rows]
        y = np.arange(len(rows))
        err = None if task in ppk.NO_CI_STRATA else ppk._err(sub, "spearman", task)
        ax.errorbar(sub["spearman"], y, xerr=err, fmt="o", ms=4, color=plot_style.OKABE_ITO[4],
                    ecolor=plot_style.OKABE_ITO[4], elinewidth=0.8, capsize=1.5)
        ax.axvline(0, color="black", lw=0.8, ls="--")
        ax.set_xlim(-1, 1)
        _style_yticks(ax, rows, families)
        ax.set_xlabel("Spearman rho, Study 1 vs Study 9 recipe ordering")
    ppk._save(fig, out_dir / "study1_vs_study9.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "small_n_study" / "manifest.json"),
                    help="Study 9 manifest (accepted for the --config convention; the figures only "
                         "read --analysis-dir).")
    ap.add_argument("--analysis-dir",
                    default=str(REPO_ROOT / "results" / "kfold" / "study9" / "analysis"))
    ap.add_argument("--out-dir", default=None, help="Default: <analysis-dir>/figures")
    ap.add_argument("--mark-preliminary", action="store_true")
    args = ap.parse_args()
    ppe._MARK_PRELIMINARY = args.mark_preliminary

    analysis_dir = Path(args.analysis_dir)
    out_dir = Path(args.out_dir) if args.out_dir else analysis_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    load = lambda name: ppk._load(analysis_dir, name)  # noqa: E731

    cells = load("within_cell_ranks.csv")
    families = cells.groupby("model")["model_family"].first()
    n_by_task = {t: (g["key"].nunique(), g["dataset"].nunique()) for t, g in cells.groupby("task_type")}

    ppk.plot_cd_diagrams(load("cd_friedman_nemenyi.csv"), load("cd_average_ranks.csv"), out_dir)
    ppk.plot_recipe_elo(load("recipe_elo.csv"), out_dir)
    recipes = load("recipe_summary.csv")
    ppk.plot_win_rate(recipes, out_dir, STRATA)
    ppk.plot_aggregation_robustness(recipes, out_dir, STRATA)
    ppk.plot_within_norm_heatmaps(load("within_model_summary.csv"), families, out_dir, STRATA)
    ppk.plot_oracle_vs_used(load("oracle_vs_used.csv"), families, out_dir, STRATA)
    heldout_path = analysis_dir / "heldout_fixed_best.csv"
    if heldout_path.is_file():
        plot_heldout(pd.read_csv(heldout_path), families, n_by_task, out_dir)
    sel_summary = load("per_dataset_selection_summary.csv")
    plot_selection(sel_summary, families, n_by_task, out_dir)
    ref_path = analysis_dir / "per_dataset_selection_study1_reference.csv"
    if ref_path.is_file():
        plot_selection_reliability(sel_summary, pd.read_csv(ref_path), families, out_dir)
    plot_study1_vs_study9(load("study1_vs_study9_recipes.csv"), load("study1_vs_study9.csv"),
                          families, out_dir)
    print(f"Written figures to {out_dir}")


if __name__ == "__main__":
    main()
