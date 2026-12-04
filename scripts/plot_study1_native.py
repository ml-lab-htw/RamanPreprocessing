#!/usr/bin/env python3
r"""Main-text figures of the main-grid results that rest on ``analyze_study1_native_effects.py``.

Reads ``<analysis-dir>/native/*.csv`` and the normalised-score outputs of the same analysis run
(``heldout_fixed_best_family.csv``) and writes PDF (and PNG with ``--png``) into ``--out-dir``:

  effect_map.pdf               recipe x model family change against none, regression (% RMSE)
                               and classification (pp balanced accuracy), median over (model, target) pairs, with all-model intervals and cost
  model_gap.pdf                error above each regression task's best configuration per model (one column)
  absolute_performance.pdf     Q^2 (cross-validated R^2) / balanced accuracy of the best model without preprocessing per target (one column)
  variance_shares.pdf          ANOVA variance shares: model, recipe, interaction, fold noise (one column)
  evidence_ladder.pdf          regression effect by unit of analysis; recipes ranked above none
                               by blocking and test
  sensitivity_vs_heldout.pdf   in-sample fixed-best gain against the gain on held-out datasets
  model_recipe_change_{regression,classification}.pdf   model x recipe median change against none (ESI)
  selection_by_size.pdf        selection rules on the tiny datasets and on the main grid
  subject_split.pdf            per-spectrum against subject-grouped folds on the six
                               subject-structured targets

    python scripts/plot_study1_native.py \
        --out-dir figures --png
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
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_style  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
SHORT = {"TABPFN-V3.5": "TabPFN-3.5", "TABICLV2": "TabICLv2", "KUMO-TABULAR": "Kumo",
         "RAMANPFN": "RamanPFN", "DEEPCNN": "DeepCNN", "REZERONET": "ReZeroNet", "PCALDA": "PCA-LDA",
         "RIDGE": "Ridge", "KNN": "kNN"}
FAM_SHORT = {"Chemometric": "Chemo-\nmetric", "Kernel methods": "SVM", "Tree ensembles": "Trees",
             "Deep learning": "Deep\nnets", "Tabular foundation": "TFMs"}
BETTER, WORSE, NEUTRAL = plot_style.BETTER, plot_style.WORSE, plot_style.NEUTRAL
CMAP = plot_style.DIVERGING
BLACK, SKY = plot_style.OKABE_ITO[7], plot_style.OKABE_ITO[1]
LADDER_RECIPES = ["snv", "sg_rubberband_snv", "bc_sg_snv", "wavelet_bc_snv", "msc", "emsc", "gcu_lvse",
                  "prep_ensemble", "stdscale", "sg_d2_snv"]


# family names as in the paper's tables (tab:family_recipes)
FAMILY_LABEL = {"Chemometric": "Chemometric", "Kernel methods": "SVM", "Tree ensembles": "Tree ensembles",
                "Deep learning": "Deep networks", "Tabular foundation": "TFMs"}


def short(m: str) -> str:
    return SHORT.get(m, m)


def _tt(ax):
    for lab in ax.get_yticklabels():
        lab.set_family("monospace")


def _clean(ax, keep=("bottom", "left")):
    for s in ("top", "right", "bottom", "left"):
        ax.spines[s].set_visible(s in keep)


def _save(fig, out: Path, name: str, png: bool) -> None:
    fig.savefig(out / f"{name}.pdf")
    if png:
        fig.savefig(out / f"{name}.png", dpi=200)
    plt.close(fig)
    print("wrote", out / f"{name}.pdf")


# ---------------------------------------------------------------------------------------------

# Colour-bar ticks per task type in the task's own unit, with the worse/better ends labelled; shared
# by the effect map (Fig. 1) and the recipe-by-model matrix (ESI) so both read the same way.
CB_TICKS = {"regression": ([20, 10, 0, -10, -20], ["+20% (worse)", "+10", "0", "\u221210", "\u221220% (better)"]),
            "classification": ([-8, -4, 0, 4, 8], ["\u22128 pp (worse)", "\u22124", "0", "+4", "+8 pp (better)"])}


def _colorbar(fig, rect, task: str, sign: int, lim: float):
    """Horizontal colour bar for a change against none, worse on the left, better on the right."""
    cax = fig.add_axes(rect)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim), cmap=CMAP),
                      cax=cax, orientation="horizontal")
    ticks, labels = CB_TICKS[task]
    cb.set_ticks([sign * t for t in ticks])
    cb.set_ticklabels(labels)
    cb.ax.tick_params(labelsize=5.5, length=1.5, pad=1)
    cb.outline.set_visible(False)
    return cb


def effect_map(nat: Path, out: Path, png: bool) -> None:
    fam = pd.read_csv(nat / "family_recipe_effects.csv")
    eff = pd.read_csv(nat / "recipe_effects.csv")
    allm = fam[fam.family == "All models"]
    # Medians over (model, target) pairs throughout, sorted by the
    # all-model regression median.
    order = (allm[allm.task_type == "regression"].sort_values("median_pct").recipe.tolist())
    cost = (eff[eff.task_type == "regression"].set_index("recipe").time_multiplier)
    fams = plot_style.FAMILY_ORDER
    fig = plt.figure(figsize=(plot_style.TEXT_WIDTH, 4.6))
    y0, h = 0.10, 0.78
    # Per stratum (cb: tick values in the stratum's own unit and their labels): sign that makes "better" positive, colour limit, label threshold, axis limit,
    # unit. Regression in % RMSE (negative = better), classification in percentage points of
    # balanced accuracy (positive = better).
    # Medians are smaller than the former target means: colour limits and label thresholds
    # follow (5% RMSE, 2 pp balanced accuracy, the MEANINGFUL levels of the analysis).
    spec = {"regression": dict(sign=-1, lim=20, lab=5, white=15, xl=25, ticks=[-20, 0, 20], unit="%"),
            "classification": dict(sign=1, lim=8, lab=2, white=6.5, xl=12, ticks=[-8, 0, 8], unit="pp")}
    for k, (task, title, x_heat, x_wh) in enumerate([
            ("regression", "Regression: change in RMSE (↓)", 0.15, 0.415),
            ("classification", "Classification: change in BA (↑)", 0.535, 0.80)]):
        sp = spec[task]
        lim = sp["lim"]
        t = fam[fam.task_type == task]
        M = np.full((len(order), len(fams)), np.nan)
        for i, r in enumerate(order):
            for j, f in enumerate(fams):
                v = t[(t.recipe == r) & (t.family == f)].median_pct
                if len(v):
                    M[i, j] = v.iloc[0]
        ax = fig.add_axes([x_heat, y0, 0.255, h])
        ax.imshow(sp["sign"] * np.clip(M, -lim, lim), cmap=CMAP, norm=TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim),
                  aspect="auto")
        ax.set_xticks(range(len(fams)))
        ax.set_xticklabels([FAM_SHORT[f] for f in fams], fontsize=6)
        for lab, f in zip(ax.get_xticklabels(), fams):
            lab.set_color(plot_style.FAMILY_COLORS[f])
            lab.set_fontweight("bold")
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels(order if k == 0 else [""] * len(order), fontsize=6)
        _tt(ax)
        ax.tick_params(length=0)
        ax.grid(False)
        _clean(ax, keep=())
        ax.set_title(title, fontsize=7.5, pad=22, loc="left")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M[i, j]
                if np.isfinite(v) and abs(v) >= sp["lab"]:
                    ax.text(j, i, f"{v:+.0f}", ha="center", va="center", fontsize=5.5,
                            color="white" if abs(v) >= sp["white"] else "#1a1a1a")
        ax.set_xticks(np.arange(-0.5, len(fams)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(order)), minor=True)
        ax.grid(which="minor", color="white", lw=0.8)
        ax.tick_params(which="minor", length=0)
        # all-model median change over (model, target) pairs with dataset-bootstrap interval
        a = allm[allm.task_type == task].set_index("recipe")
        ax2 = fig.add_axes([x_wh, y0, 0.10, h])
        for i, r in enumerate(order):
            mu, lo, hi = a.loc[r, ["median_pct", "median_lo_pct", "median_hi_pct"]]
            better, worse = (hi < 0, lo > 0) if sp["sign"] < 0 else (lo > 0, hi < 0)
            col = BETTER if better else (WORSE if worse else NEUTRAL)
            ax2.plot([lo, hi], [i, i], color=col, lw=1.0, solid_capstyle="round")
            ax2.plot(mu, i, "o", ms=3, color=col, mec="white", mew=0.3)
        ax2.axvline(0, color="#555555", lw=0.5)
        ax2.set_ylim(len(order) - 0.5, -0.5)
        ax2.set_yticks([])
        ax2.set_xlim(-sp["xl"], sp["xl"])
        ax2.set_xticks(sp["ticks"])
        ax2.tick_params(labelsize=6, length=1.5, pad=1)
        ax2.set_title("all\nmodels", fontsize=6, pad=3)
        ax2.grid(axis="y", visible=False)
        _clean(ax2, keep=("bottom",))
        ax2.set_xlabel(sp["unit"], fontsize=6, labelpad=1)
        _colorbar(fig, [x_heat, 0.035, 0.255, 0.014], task, sp["sign"], lim)
    ax3 = fig.add_axes([0.915, y0, 0.08, h])
    for i, r in enumerate(order):
        c = cost[r]
        # two flat colours from the colour bar's ends: faster than none blue, slower orange
        ax3.barh(i, np.log2(c), height=0.55, color=BETTER if c < 1 else WORSE, lw=0)
        ax3.text(max(np.log2(c), 0) + 0.15, i, f"×{c:.1f}", va="center", fontsize=5.5)
    ax3.set_ylim(len(order) - 0.5, -0.5)
    ax3.set_yticks([])
    ax3.set_xlim(-0.8, 4.2)
    ax3.set_xticks([])  # each bar carries its multiplier
    ax3.axvline(0, color="#555555", lw=0.5)
    ax3.set_title("training\ntime", fontsize=6, pad=3)
    _clean(ax3, keep=())
    ax3.grid(False)
    _save(fig, out, "effect_map", png)


def model_gap_figure(nat: Path, out: Path, png: bool) -> None:
    """Median RMSE of each model above each regression target's best configuration under none, the
    global recipe, per-task CV and the per-target oracle (one column). Markers in the
    family colour by shape (open circle none, filled circle global recipe, square per-task CV); the oracle
    in its rule colour."""
    gap = pd.read_csv(nat / "model_gap.csv")
    t = gap[gap.task_type == "regression"].sort_values("gap_none_median_pct").reset_index(drop=True)
    g_reg = pd.read_csv(nat / "global_recipe.csv").set_index("task_type").loc["regression", "recipe"]
    fig = plt.figure(figsize=(plot_style.COLUMN_WIDTH, 2.64))
    ax = fig.add_axes([0.21, 0.145, 0.76, 0.82])
    for i, r in t.iterrows():
        col = plot_style.FAMILY_COLORS[r.family]
        ax.plot([r.gap_oracle_median_pct, r.gap_none_median_pct], [i, i], color=NEUTRAL, alpha=0.5, lw=1.6,
                solid_capstyle="round", zorder=1)
        ax.plot(r.gap_none_median_pct, i, "o", ms=4.5, mfc="white", mec=col, mew=1.0, zorder=3)
        ax.plot(r.gap_global_median_pct, i, "o", ms=4.5, color=col, mec="white", mew=0.4, zorder=3)
        ax.plot(r.gap_nested_median_pct, i, "s", ms=3.8, color=col, mec="white", mew=0.4, zorder=4)
        ax.plot(r.gap_oracle_median_pct, i, "D", ms=3.6, color=plot_style.RULE_COLORS["oracle"], mec="white", mew=0.3, zorder=3)
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels([short(m) for m in t.model], fontsize=6.5)
    for lab, f in zip(ax.get_yticklabels(), t.family):
        lab.set_color(plot_style.FAMILY_COLORS[f])
        lab.set_fontweight("bold")
    ax.set_ylim(len(t) - 0.5, -0.5)
    # Linear axis: on a log axis the models closest to the best configuration (Kumo) get the longest
    # segments, which reads as the largest gain although theirs is the smallest in percentage points.
    ax.set_xlim(-5, 290)
    ax.set_xticks([0, 50, 100, 150, 200, 250])
    ax.set_xticklabels(["0", "50", "100", "150", "200", "250"], fontsize=6.5)
    ax.set_xlabel("RMSE above best (%, ↓)", fontsize=6.5)
    ax.grid(axis="y", visible=False)
    hs = [Line2D([], [], marker="o", ls="", mfc="white", mec=BLACK, ms=4.5, label="no preprocessing"),
          Line2D([], [], marker="o", ls="", color=BLACK, ms=4.5, label=f"global recipe ({g_reg})"),
          Line2D([], [], marker="s", ls="", color=BLACK, ms=3.8, label="per-task CV"),
          Line2D([], [], marker="D", ls="", color=plot_style.RULE_COLORS["oracle"], ms=3.6, label="oracle")]
    leg = ax.legend(handles=hs, fontsize=6, loc="upper right", frameon=True, framealpha=0.95)
    ax.add_artist(leg)
    # family colours of the model names; labels as in tab:family_recipes
    fams = [f for f in plot_style.FAMILY_ORDER if f in set(t.family)]
    fh = [Line2D([], [], marker="s", ls="", color=plot_style.FAMILY_COLORS[f], ms=4.5, label=FAMILY_LABEL[f]) for f in fams]
    ax.legend(handles=fh, fontsize=6, loc="upper right", bbox_to_anchor=(1.0, 0.71), frameon=True, framealpha=0.95,
              title="Model family", title_fontsize=6)
    _save(fig, out, "model_gap", png)


def absolute_figure(nat: Path, out: Path, png: bool, by_dataset: bool = False, median_model: bool = False) -> None:
    """Main text (full width): how well the targets are predicted
    without preprocessing. One bar per target, the same width for every target in both panels, so the two axes
    are as wide as their target counts: (a) Q^2 of the best model without preprocessing per regression target,
    sorted, with a line at 0.90 (counts not printed); (b) its balanced accuracy per classification
    target, sorted, as a bar from chance (1/K, ticked) up to it, and the 0.80 line. Classification datasets are not named.
    Source: native/absolute_performance.csv (per dataset in the ESI table tab:absolute).
    by_dataset (the paper's version; plain blue, no tinted bands): one regression bar per dataset at its median Q^2 over targets, the targets
    as dots; classification has one target per dataset already, so panel (b) is unchanged.
    median_model (the paper's version): an orange dash per bar for the median model without preprocessing (per
    dataset: median over its targets), Q^2 = 0 (predicting the mean of all test targets) as the regression chance line, no target
    dots."""
    a = pd.read_csv(nat / "absolute_performance.csv")
    reg_t = a[a.task_type == "regression"]
    if by_dataset:
        reg = reg_t.groupby("dataset", as_index=False)[["r2_none", "r2_median_none"]].median()
    else:
        reg = reg_t[["dataset", "r2_none", "r2_median_none"]]
    reg = reg.sort_values("r2_none", ascending=False).reset_index(drop=True)
    cls = a[a.task_type == "classification"].sort_values("ba_none", ascending=False).reset_index(drop=True)
    n_reg, n_cls = len(reg), len(cls)
    fig = plt.figure(figsize=(plot_style.TEXT_WIDTH, 1.9))
    # equal bar width: each axis spans (n + 1) target slots; the gap holds the second y axis
    left, right, gap, bottom, height = 0.075, 0.985, 0.085, 0.17, 0.66
    unit = (right - left - gap) / (n_reg + 1 + n_cls + 1)
    ax = fig.add_axes([left, bottom, unit * (n_reg + 1), height])
    bx = fig.add_axes([left + unit * (n_reg + 1) + gap, bottom, unit * (n_cls + 1), height])
    lo = -0.3 if median_model else -0.2
    mid = plot_style.OKABE_ITO[0]  # orange: the median model, apart from the black chance marks
    base = 0.0 if median_model else lo  # median variant: bars rise from chance (Q^2 = 0), as in panel (b)
    ax.bar(range(n_reg), reg.r2_none.clip(lower=lo) - base, bottom=base, width=0.75, color=BETTER, lw=0, zorder=2)
    if median_model:
        xr = np.arange(n_reg)
        ax.hlines(reg.r2_median_none.clip(lower=lo), xr - 0.375, xr + 0.375, color=mid, lw=1.6, zorder=4)
        ax.axhline(0.0, color=BLACK, lw=0.8, zorder=3)
        clipped = np.flatnonzero(reg.r2_none < lo)
    elif by_dataset:
        pos = dict(zip(reg.dataset, range(n_reg)))
        multi = reg_t[reg_t.groupby("dataset").r2_none.transform("size") > 1]
        ax.plot(multi.dataset.map(pos), multi.r2_none.clip(lower=lo + 0.03), "o", ms=2.4, color="white", mec=BLACK,
                mew=0.45, ls="", zorder=4)
        clipped = multi.dataset.map(pos)[multi.r2_none < lo]
    else:
        clipped = np.flatnonzero(reg.r2_none < lo)
    ax.plot(clipped, [lo + 0.03] * len(clipped), "v", color=BLACK, ms=3, zorder=5)
    ax.axhline(0.90, color=BLACK, lw=0.6, ls="--", zorder=3)
    ax.set_xlim(-1, n_reg)
    ax.set_ylim(lo, 1.0)
    ax.set_ylabel("$Q^2$ (↑)", fontsize=6.5)
    ax.set_title("(a) Regression", fontsize=7, loc="left")
    # bars run from chance up to the balanced accuracy, the tick marks where each ends
    bx.bar(range(n_cls), cls.ba_none - cls.chance_ba, bottom=cls.chance_ba, width=0.75, color=BETTER,
           lw=0, zorder=2)
    x = np.arange(n_cls)
    bx.hlines(cls.chance_ba, x - 0.375, x + 0.375, color=BLACK, lw=1.4, zorder=3)  # bar-wide, so equal neighbours stay apart
    if median_model:
        bx.hlines(cls.ba_median_none, x - 0.375, x + 0.375, color=mid, lw=1.6, zorder=4)
    bx.axhline(0.80, color=BLACK, lw=0.6, ls="--", zorder=3)
    bx.set_xlim(-1, n_cls)
    bx.set_ylim(0, 1.0)
    bx.set_ylabel("balanced accuracy (↑)", fontsize=6.5)
    bx.set_title("(b) Classification", fontsize=7, loc="left")
    unit_label = "datasets, sorted" if by_dataset else "targets, sorted"  # classification: one target per dataset
    for axis, label in ((ax, unit_label), (bx, unit_label)):
        axis.set_xticks([])
        axis.set_xlabel(label, fontsize=6.5)
        axis.tick_params(labelsize=6)
        axis.grid(axis="x", visible=False)
        axis.grid(axis="y", color="#e6e6e6", lw=0.5, zorder=0)
        axis.tick_params(axis="y", length=0)
        _clean(axis, keep=("bottom",))
    handles = [Line2D([], [], marker="s", ls="", color=BETTER, ms=5,
                      label="best model without preprocessing" + (", dataset median" if by_dataset else ""))]
    if median_model:
        handles.append(Line2D([], [], marker="_", ls="", color=mid, ms=6, mew=1.6, label="median model"))
    elif by_dataset:
        handles.append(Line2D([], [], marker="o", ls="", color="white", mec=BLACK, mew=0.5, ms=3, label="single target"))
    handles.append(Line2D([], [], marker="_", ls="", color=BLACK, ms=6, mew=1.2,
                          label="chance ($Q^2 = 0$; 1/K)" if median_model else "chance (1/K)"))
    fig.legend(handles=handles, fontsize=6, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=len(handles),
               frameon=False)
    name = ("absolute_performance" if median_model else "absolute_performance_dots") if by_dataset \
        else "absolute_performance_by_target"
    _save(fig, out, name, png)


def variance_shares_figure(nat: Path, out: Path, png: bool) -> None:
    """Median per-target shares of model, recipe, interaction and fold noise in the two-way ANOVA
    (``variance_summary.csv``), for all models and the four TFMs (one column)."""
    var = pd.read_csv(nat / "variance_summary.csv")
    rows = [("regression", "all", "Regression\nall, N = 14"),
            ("regression", "foundation", "Regression\nTFMs, N = 4"), ("classification", "all", "Classification\nall, N = 15"),
            ("classification", "foundation", "Classification\nTFMs, N = 4")]
    fig = plt.figure(figsize=(plot_style.COLUMN_WIDTH, 1.9))
    ax2 = fig.add_axes([0.25, 0.24, 0.72, 0.74])
    # Fold noise: the part of the model x recipe sum of squares that fold-to-fold noise alone
    # would produce (df_mr * MS_e), split out of the interaction.
    cols = [BLACK, BETTER, SKY, NEUTRAL]
    names = ["model", "recipe", "model × recipe", "fold noise"]
    for i, (task, sub, lab) in enumerate(rows):
        v = var[(var.task_type == task) & (var.subset == sub)].iloc[0]
        # medians over targets (the paper's summary); they need not sum to one
        vals = [v.median_share_model, v.median_share_recipe, v.median_share_interaction_net, v.median_share_noise]
        left = 0.0
        for x, c, n in zip(vals, cols, names):
            ax2.barh(i, x, left=left, color=c, height=0.62, lw=0, label=n if i == 0 else None)
            if x >= 0.06:
                ax2.text(left + x / 2, i, f"{100 * x:.0f}", ha="center", va="center", fontsize=6.5,
                         color="#1a1a1a" if c in (SKY, NEUTRAL) else "white")
            left += x + 0.006
    ax2.set_yticks(range(len(rows)))
    ax2.set_yticklabels([r[2] for r in rows], fontsize=6.5)
    ax2.set_ylim(len(rows) - 0.5, -0.5)
    ax2.set_xlim(0, 1.03)
    ax2.set_xticks([0, 0.5, 1])
    ax2.set_xticklabels(["0%", "50%", "100%"], fontsize=6.5)
    ax2.grid(False)
    ax2.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.42, -0.14), ncol=4, frameon=False,
               handlelength=1.0, columnspacing=0.9)
    _clean(ax2)
    _save(fig, out, "variance_shares", png)


def evidence_ladder(nat: Path, out: Path, png: bool) -> None:
    """Regression effect of selected recipes with pairs, targets or datasets weighted equally. The
    rank-test counts per blocking are in tab:many_to_one (ESI), not drawn here."""
    unit = pd.read_csv(nat / "recipe_effects_by_unit.csv")
    fig = plt.figure(figsize=(plot_style.ESI_WIDTH, 3.0))
    ax = fig.add_axes([0.19, 0.14, 0.78, 0.83])
    u = unit[unit.task_type == "regression"]
    levels = [(k, lab, plot_style.LEVEL_COLORS[k]) for k, lab in (("pair", "model–task pairs"), ("target", "tasks"), ("dataset", "datasets"))]
    n_unit = u.groupby("unit").n_units.first()
    levels = [(lvl, f"{lab}, N = {n_unit[lvl]:,}", col) for lvl, lab, col in levels]
    for i, r in enumerate(LADDER_RECIPES):
        for j, (lvl, lab, col) in enumerate(levels):
            x = u[(u.recipe == r) & (u.unit == lvl)].iloc[0]
            y = i + (j - 1.0) * 0.22
            ax.plot([x.lo_pct, x.hi_pct], [y, y], color=col, lw=1.1, solid_capstyle="round")
            ax.plot(x.mean_pct, y, "o", ms=2.8, color=col, mec="white", mew=0.3, label=lab if i == 0 else None)
    ax.axvline(0, color="#444444", lw=0.6)
    ax.set_yticks(range(len(LADDER_RECIPES)))
    ax.set_yticklabels(LADDER_RECIPES, fontsize=6.5)
    _tt(ax)
    ax.set_ylim(len(LADDER_RECIPES) - 0.4, -0.6)
    ax.set_xlabel("change in RMSE against none (%)", fontsize=6.5)
    ax.tick_params(labelsize=6.5)
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=6, loc="upper right", frameon=True, framealpha=0.95)
    _save(fig, out, "evidence_ladder", png)


def sensitivity_vs_heldout(analysis_dir: Path, nat: Path, out: Path, png: bool) -> None:
    # Halves of whole dataset families; the per-dataset split is heldout_fixed_best.csv. Change
    # against none in the native metric.
    ho = pd.read_csv(analysis_dir / "heldout_fixed_best_family.csv")
    # interval: dataset-clustered bootstrap that reruns the 200 splits in every resample
    # (heldout_bootstrap.py)
    hb = pd.read_csv(analysis_dir / "heldout_bootstrap.csv")
    ho = ho.merge(hb[["task_type", "model", "heldout_median", "ci_lo", "ci_hi"]], on=["task_type", "model"])
    assert np.allclose(ho["heldout_median"], ho["heldout_native_median_med"])
    gains = pd.read_csv(nat / "model_gains.csv")
    fam = {m: f for m, f in zip(gains.model, gains.family) if not m.startswith("[")}
    fig, axes = plt.subplots(1, 2, figsize=(plot_style.TEXT_WIDTH, 2.6), gridspec_kw={"wspace": 0.30})
    # Native effects are stored lower = better: log RMSE ratio, minus the balanced-accuracy change.
    conv = {"regression": lambda v: 100 * (np.exp(v) - 1), "classification": lambda v: -100 * np.asarray(v)}
    panels = [
        (axes[0], "regression", "(a) Regression", "change in RMSE against none (%, ↓)"),
        (axes[1], "classification", "(b) Classification", "change in BA (pp, ↑)"),
    ]
    for ax, task, title, xlabel in panels:
        t = ho[(ho.task_type == task) & ho.model.isin(list(fam))].copy()
        f = conv[task]
        # medians over the targets: in-sample over
        # all targets; held out over the evaluation half's targets, summarized over the 200 splits
        t["ins"], t["mean"] = f(t.full_insample_native_median), f(t.heldout_native_median_med)
        lo, hi = f(t["ci_lo"]), f(t["ci_hi"])
        t["lo"], t["hi"] = np.minimum(lo, hi), np.maximum(lo, hi)
        # a gain is negative in RMSE, positive in balanced accuracy
        t["stable"] = t["hi"] < 0 if task == "regression" else t["lo"] > 0
        t = t.sort_values("ins", ascending=task != "regression").reset_index(drop=True)
        for i, r in t.iterrows():
            col = plot_style.FAMILY_COLORS[fam[r.model]]
            ax.plot([r.lo, r.hi], [i, i], color=col, lw=1.0, alpha=0.9 if r.stable else 0.45, solid_capstyle="round")
            ax.plot(r["mean"], i, "o", ms=4, color=col if r.stable else "white", mec=col, mew=0.9)
            ax.plot(r.ins, i, "|", ms=7, color=BLACK, mew=1.0)
        ax.axvline(0, color="#444444", lw=0.6)
        ax.set_yticks(range(len(t)))
        ax.set_yticklabels([short(m) for m in t.model], fontsize=6)
        for lab, m in zip(ax.get_yticklabels(), t.model):
            lab.set_color(plot_style.FAMILY_COLORS[fam[m]])
            lab.set_fontweight("bold")
        ax.set_ylim(len(t) - 0.5, -0.5)
        ax.set_xlabel(xlabel, fontsize=6.5)
        ax.tick_params(labelsize=6)
        ax.grid(axis="y", visible=False)
        ax.set_title(title, fontsize=7.5, loc="left")
    hs = [Line2D([], [], marker="|", ls="", color=BLACK, ms=7, mew=1.0, label="in-sample"),
          Line2D([], [], marker="o", ls="", color=BLACK, ms=4, label="held out, interval excludes 0"),
          Line2D([], [], marker="o", ls="", mfc="white", mec=BLACK, ms=4, label="held out, interval includes 0")]
    fig.legend(handles=hs, loc="lower center", ncol=3, fontsize=6, frameon=False, bbox_to_anchor=(0.5, 0.065))
    # one family legend for both panels, labels and colours as in model_gap
    fams = [f for f in plot_style.FAMILY_ORDER if f in set(fam.values())]
    fh = [Line2D([], [], marker="s", ls="", color=plot_style.FAMILY_COLORS[f], ms=4.5, label=FAMILY_LABEL[f]) for f in fams]
    fig.legend(handles=fh, loc="lower center", ncol=len(fh), fontsize=6, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(left=0.10, right=0.99, top=0.91, bottom=0.30)
    _save(fig, out, "sensitivity_vs_heldout", png)


def model_recipe_change(analysis_dir: Path, nat: Path, out: Path, png: bool) -> None:
    """Model x recipe median change against none over the model's targets (ESI), one file per task
    type; recipes in the order of the effect map, models grouped by family."""
    from recipe_rule import model_recipe_matrix
    gains = pd.read_csv(nat / "model_gains.csv")
    fam = {m: f for m, f in zip(gains.model, gains.family) if not m.startswith("[")}
    allm = pd.read_csv(nat / "family_recipe_effects.csv")
    allm = allm[allm.family == "All models"]
    order = allm[allm.task_type == "regression"].sort_values("median_pct").recipe.tolist()
    spec = {"regression": dict(sign=-1, lim=20, fmt="{:+.0f}", white=15, label="median change in RMSE against none (%, ↓)"),
            "classification": dict(sign=1, lim=8, fmt="{:+.1f}", white=6.5,
                                   label="median change in BA against none (pp, ↑)")}
    for task, sp in spec.items():
        M = model_recipe_matrix(analysis_dir, task)[order]  # % RMSE, or pp of balanced accuracy
        models = [m for f in plot_style.FAMILY_ORDER for m in M.index if fam[m] == f]
        M = M.loc[models]
        fig, ax = plt.subplots(figsize=(plot_style.TEXT_WIDTH, 0.19 * len(models) + 1.3))
        lim = sp["lim"]
        ax.imshow(sp["sign"] * np.clip(M.to_numpy(), -lim, lim), cmap=CMAP,
                  norm=TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim), aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M.iat[i, j]
                ax.text(j, i, sp["fmt"].format(v).replace("-", "\u2212"), ha="center", va="center", fontsize=4.6,
                        color="white" if abs(v) >= sp["white"] else "#1a1a1a")
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order, rotation=60, ha="right", fontsize=5.5, family="monospace")
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels([short(m) for m in models], fontsize=6)
        for lab, m in zip(ax.get_yticklabels(), models):
            lab.set_color(plot_style.FAMILY_COLORS[fam[m]])
            lab.set_fontweight("bold")
        ax.set_xticks(np.arange(-0.5, len(order)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(models)), minor=True)
        ax.grid(False)
        ax.grid(which="minor", color="white", lw=0.6)
        ax.tick_params(which="both", length=0)
        _clean(ax, keep=())
        ax.set_title(sp["label"], fontsize=7, loc="left")
        fig.subplots_adjust(left=0.1, right=0.995, top=0.90, bottom=0.2)
        cb = _colorbar(fig, [0.62, 0.955, 0.3, 0.016], task, sp["sign"], lim)
        cb.ax.xaxis.set_ticks_position("top")
        _save(fig, out, f"model_recipe_change_{task}", png)


def target_medians(pairs: pd.DataFrame, rules: list[str]) -> pd.DataFrame:
    """One row per target: the median of each rule over the target's models."""
    return pairs.groupby(["n_lo", "dataset", "key"])[rules].median().reset_index()


def selection_by_size(nat: Path, out: Path, png: bool) -> None:
    """Selection rules by task size, regression, the models fitted on the tiny datasets too: tiny
    datasets (< 50 spectra) and main-grid targets binned by labelled spectra. One point per target
    (median over its models), a bar for each group's median and, above each rule, the share of
    targets worse than ``none``. The axis ends at -75 and +100%; points beyond
    are drawn at the edge."""
    sized = pd.read_csv(nat / "selection_by_size_pairs.csv")
    if (sized["n_lo"] == 0).any():  # the <50 group is part of the main grid
        pairs = sized
    else:
        pairs = pd.concat([pd.read_csv(nat / "tiny_selection_pairs.csv").assign(n_lo=0), sized], ignore_index=True)
    # The paper's rules: global recipe, family recipe, per-task CV; no
    # preprocessing is the zero line. The oracle, the per-model recipe and the choice on two folds
    # are left out (Table S9 reports them).
    rules = [("global", "global recipe", plot_style.RULE_COLORS["global"], "o"),
             ("family", "family recipe", plot_style.RULE_COLORS["family"], "s"),
             ("nested", "per-task CV", plot_style.RULE_COLORS["per_task"], "D")]
    t = target_medians(pairs, [r[0] for r in rules])
    groups = sorted(t.n_lo.unique())
    labels = dict(zip(groups, ["< 50", "50–100", "100–200", "200–500", "> 500"], strict=True))
    fig, ax = plt.subplots(figsize=(plot_style.TEXT_WIDTH, 2.7))
    rng = np.random.default_rng(0)
    ticks = [-75, -50, -25, 0, 50, 100]
    bottom, top = np.log(1 - 75 / 100), np.log(1 + 100 / 100)
    above = ax.get_xaxis_transform()
    for k, (r, lab, col, mk) in enumerate(rules):
        for i, g in enumerate(groups):
            tg = t[t.n_lo == g]
            v = tg[r].to_numpy()
            c = i + (k - 1) * 0.28
            x = c + rng.uniform(-0.09, 0.09, len(v))
            y = np.clip(v, bottom, top)
            ax.scatter(x, y, s=7, color=col, marker=mk, alpha=0.55, lw=0, clip_on=False)
            ax.plot([c - 0.12, c + 0.12], [np.median(v)] * 2, color="#111111", lw=1.2, solid_capstyle="butt")
            ax.text(c, 1.02, f"{100 * (v > 0).mean():.0f}", transform=above, ha="center", va="bottom", fontsize=6.5,
                    color="#333333")
    ax.axhline(0, color="#444444", lw=0.6)
    ax.axvline(0.5, color="#222222", lw=0.9)
    ax.set_yticks(np.log(1 + np.array(ticks) / 100))
    ax.set_yticklabels([f"{v:+d}" if v else "0" for v in ticks])
    ax.set_ylim(bottom, top)
    # log-ratio axis, labeled as such
    ax.set_ylabel("Δ RMSE vs. none (%, log scale, ↓)", fontsize=6.5)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([f"{labels[g]}\nN = {(t.n_lo == g).sum()}" for g in groups], fontsize=6)
    ax.set_xlabel("spectra per task", fontsize=6.5)
    ax.tick_params(labelsize=6.3)
    ax.grid(axis="x", visible=False)
    _clean(ax)
    hs = [Line2D([], [], marker=mk, ls="", ms=4, color=col, label=lab) for _, lab, col, mk in rules]
    ax.legend(handles=hs, loc="lower center", ncol=3, fontsize=6, frameon=True, framealpha=0.9, edgecolor="none",
              borderaxespad=0.3, handletextpad=0.3, columnspacing=1.2)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.92, bottom=0.17)
    _save(fig, out, "selection_by_size", png)


def subject_split(nat: Path, per_spectrum_cd: Path, out: Path, png: bool) -> None:
    """Inner validation against outer test on the six subject-structured targets, and the
    classification count of recipes above none with and without the three subsampled targets.
    ``per_spectrum_cd`` is no longer drawn (the per-spectrum comparison is ESI-only); the argument
    is kept so the call signature does not change."""
    s = pd.read_csv(nat / "subject_split.csv")
    sub = pd.read_csv(nat / "subsample_sensitivity.csv").set_index("subset")
    m2o = pd.read_csv(nat / "many_to_one.csv")
    fig, axes = plt.subplots(1, 2, figsize=(plot_style.TEXT_WIDTH, 2.2), gridspec_kw={"wspace": 0.75})
    names = {"covid19_salvia__0": "covid19_salvia", "serum_alzheimer_disease__0": "serum_alzheimer",
             "serum_prostate_cancer__0": "serum_prostate", "alzheimer__0": "alzheimer",
             "parkinson__0": "parkinson", "comfile_stroke__0": "comfile_stroke"}
    mc = s[s.task_type == "classification"]
    ax = axes[0]
    for i, (_, r) in enumerate(mc.iterrows()):
        ax.plot([r.median_val, r.median_test], [i, i], color=NEUTRAL, alpha=0.5, lw=1.4)
        ax.plot(r.median_val, i, "o", ms=4, mfc="white", mec="#333333", mew=0.9)
        ax.plot(r.median_test, i, "o", ms=4, color=WORSE)
    ax.set_yticks(range(len(mc)))
    ax.set_yticklabels([names[k] for k in mc.key], fontsize=6)
    ax.set_ylim(len(mc) - 0.5, -0.5)
    ax.set_xlabel("median BA over configurations", fontsize=6.5)
    ax.set_title("(a) Inner validation vs test", fontsize=7.5, loc="left")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec="#333333", ms=4,
                              label="inner bagged validation (per spectrum)"),
                       Line2D([], [], marker="o", ls="", color=WORSE, ms=4, label="outer test fold (per subject)")],
              fontsize=5.8, loc="upper center", bbox_to_anchor=(0.5, -0.3), frameon=False, ncol=1)
    ax.tick_params(labelsize=6)
    ax.grid(axis="y", visible=False)
    ax = axes[1]
    g_all = int(m2o[(m2o.task_type == "classification") & (m2o.blocking == "model_target")].better_nemenyi.sum())
    bars = [(f"all {int(sub.loc['all', 'n_targets'])} targets", g_all, BETTER),
            ("without the 3\nsubsampled targets", int(sub.loc["without_subsampled", "n_better_than_none"]), NEUTRAL)]
    for i, (lab, n, c) in enumerate(bars):
        ax.barh(i, n, height=0.6, color=c, lw=0)
        ax.text(n + 0.2, i, str(n), va="center", fontsize=6)
    ax.set_yticks(range(len(bars)))
    ax.set_yticklabels([b[0] for b in bars], fontsize=6)
    ax.set_ylim(len(bars) - 0.5, -0.5)
    ax.set_xlim(0, max(b[1] for b in bars) * 1.15 + 0.5)
    ax.set_xlabel("classification recipes above none\n(Nemenyi, (model, task) blocks)", fontsize=6.3)
    ax.set_title("(b) Classification evidence and the large datasets", fontsize=7.5, loc="left")
    ax.tick_params(labelsize=6)
    ax.grid(axis="y", visible=False)
    _clean(ax)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.86, bottom=0.36)
    _save(fig, out, "subject_split", png)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis-dir", type=Path, default=REPO_ROOT / "results/main_grid/analysis")
    ap.add_argument("--per-spectrum-cd", type=Path,
                    default=REPO_ROOT / "results/design_checks/per_spectrum_split/analysis/cd_friedman_nemenyi.csv")
    ap.add_argument("--native-dir", type=Path, default=REPO_ROOT / "results/main_grid/native_effects",
                    help="analyze_study1_native_effects.py outputs (default: <analysis-dir>/native)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--png", action="store_true")
    args = ap.parse_args()
    plot_style.apply()
    nat = args.native_dir or args.analysis_dir / "native"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    effect_map(nat, args.out_dir, args.png)
    model_gap_figure(nat, args.out_dir, args.png)
    # paper figure: per dataset, with the median model and Q^2 = 0 as chance
    absolute_figure(nat, args.out_dir, args.png, by_dataset=True, median_model=True)
    variance_shares_figure(nat, args.out_dir, args.png)
    evidence_ladder(nat, args.out_dir, args.png)
    sensitivity_vs_heldout(args.analysis_dir, nat, args.out_dir, args.png)
    model_recipe_change(args.analysis_dir, nat, args.out_dir, args.png)
    selection_by_size(nat, args.out_dir, args.png)
    subject_split(nat, args.per_spectrum_cd, args.out_dir, args.png)


if __name__ == "__main__":
    main()
