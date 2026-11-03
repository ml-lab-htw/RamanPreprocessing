#!/usr/bin/env python3
r"""Main-text figures of the main-grid results that rest on ``analyze_study1_native_effects.py``.

Reads ``<analysis-dir>/native/*.csv`` and the normalised-score outputs of the same analysis run
(``heldout_fixed_best.csv``) and writes PDF (and PNG with ``--png``) into ``--out-dir``:

  effect_map.pdf               recipe x model family change against none, regression (% RMSE)
                               and classification (pp balanced accuracy), mean over targets, with all-model intervals and cost
  model_vs_recipe.pdf          error above each task's best configuration per model; variance
                               shares of model, recipe and their interaction
  evidence_ladder.pdf          regression effect by unit of analysis; recipes ranked above none
                               by blocking and test
  sensitivity_vs_heldout.pdf   in-sample fixed-best gain against the gain on held-out datasets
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
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_style  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
SHORT = {"TABPFN-V3.5": "TabPFN-3.5", "TABICLV2": "TabICLv2", "KUMO-TABULAR": "Kumo",
         "RAMANPFN": "RamanPFN", "DEEPCNN": "DeepCNN", "REZERONET": "ReZeroNet", "PCALDA": "PCA-LDA",
         "RIDGE": "Ridge", "KNN": "kNN"}
FAM_SHORT = {"Chemometric": "Chemo-\nmetric", "Kernel methods": "SVM", "Tree ensembles": "Trees",
             "Deep learning": "Deep\nnets", "Tabular foundation": "Tabular\nFMs"}
BETTER, WORSE, NEUTRAL = "#0072B2", "#D55E00", "#8c8c8c"
CMAP = LinearSegmentedColormap.from_list("worse_better", [WORSE, "#f4f4f4", BETTER])
LADDER_RECIPES = ["snv", "sg_rubberband_snv", "bc_sg_snv", "wavelet_bc_snv", "msc", "emsc", "gcu_lvse",
                  "prep_ensemble", "stdscale", "sg_d2_snv"]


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

def effect_map(nat: Path, out: Path, png: bool) -> None:
    fam = pd.read_csv(nat / "family_recipe_effects.csv")
    eff = pd.read_csv(nat / "recipe_effects.csv")
    allm = fam[fam.family == "All models"]
    order = (allm[allm.task_type == "regression"].sort_values("dsw_pct").recipe.tolist())
    cost = (eff[eff.task_type == "regression"].set_index("recipe").time_multiplier)
    fams = plot_style.FAMILY_ORDER
    fig = plt.figure(figsize=(plot_style.TEXT_WIDTH, 4.6))
    y0, h = 0.10, 0.78
    # Per stratum (cb: tick values in the stratum's own unit and their labels): sign that makes "better" positive, colour limit, label threshold, axis limit,
    # unit. Regression in % RMSE (negative = better), classification in percentage points of
    # balanced accuracy (positive = better).
    spec = {"regression": dict(sign=-1, lim=30, lab=10, white=24, xl=45, ticks=[-30, 0, 30], unit="%",
                               cb=([30, 15, 0, -15, -30], ["+30% (worse)", "+15", "0", "−15", "−30% (better)"])),
            "classification": dict(sign=1, lim=8, lab=3, white=6.5, xl=12, ticks=[-8, 0, 8], unit="pp",
                                   cb=([-8, -4, 0, 4, 8], ["−8 pp (worse)", "−4", "0", "+4", "+8 pp (better)"]))}
    for k, (task, title, x_heat, x_wh) in enumerate([
            ("regression", "Regression: change in RMSE", 0.15, 0.415),
            ("classification", "Classification: change in balanced accuracy", 0.535, 0.80)]):
        sp = spec[task]
        lim = sp["lim"]
        t = fam[fam.task_type == task]
        M = np.full((len(order), len(fams)), np.nan)
        for i, r in enumerate(order):
            for j, f in enumerate(fams):
                v = t[(t.recipe == r) & (t.family == f)].dsw_pct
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
        # all-model mean change over targets with dataset-bootstrap interval
        a = allm[allm.task_type == task].set_index("recipe")
        ax2 = fig.add_axes([x_wh, y0, 0.10, h])
        for i, r in enumerate(order):
            mu, lo, hi = a.loc[r, ["dsw_pct", "dsw_lo_pct", "dsw_hi_pct"]]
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
        ax2.set_title("all models\n(95% interval)", fontsize=6, pad=3)
        ax2.grid(axis="y", visible=False)
        _clean(ax2, keep=("bottom",))
        ax2.set_xlabel(sp["unit"], fontsize=6, labelpad=1)
        cax = fig.add_axes([x_heat, 0.035, 0.255, 0.014])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim), cmap=CMAP),
                          cax=cax, orientation="horizontal")
        ticks, labels = sp["cb"]
        cb.set_ticks([sp["sign"] * t for t in ticks])
        cb.set_ticklabels(labels)
        cb.ax.tick_params(labelsize=5.5, length=1.5, pad=1)
        cb.outline.set_visible(False)
    ax3 = fig.add_axes([0.915, y0, 0.08, h])
    for i, r in enumerate(order):
        c = cost[r]
        ax3.barh(i, np.log2(c), height=0.55, color="#9a9a9a", lw=0)
        ax3.text(max(np.log2(c), 0) + 0.15, i, f"×{c:.1f}", va="center", fontsize=5.5)
    ax3.set_ylim(len(order) - 0.5, -0.5)
    ax3.set_yticks([])
    ax3.set_xlim(-0.5, 4.5)
    ax3.set_xticks([0, 2])
    ax3.set_xticklabels(["×1", "×4"], fontsize=6)
    ax3.tick_params(length=1.5, pad=1)
    ax3.set_title("training\ntime", fontsize=6, pad=3)
    _clean(ax3, keep=("bottom",))
    ax3.grid(False)
    _save(fig, out, "effect_map", png)


def model_vs_recipe(nat: Path, out: Path, png: bool) -> None:
    gap = pd.read_csv(nat / "model_gap.csv")
    var = pd.read_csv(nat / "variance_summary.csv")
    t = gap[gap.task_type == "regression"].sort_values("gap_none_median_pct").reset_index(drop=True)
    fig = plt.figure(figsize=(plot_style.TEXT_WIDTH, 3.0))
    ax = fig.add_axes([0.10, 0.16, 0.48, 0.72])
    for i, r in t.iterrows():
        col = plot_style.FAMILY_COLORS[r.family]
        ax.plot([r.gap_oracle_median_pct, r.gap_none_median_pct], [i, i], color="#c8c8c8", lw=1.6,
                solid_capstyle="round", zorder=1)
        ax.plot(r.gap_none_median_pct, i, "o", ms=4.5, mfc="white", mec=col, mew=1.0, zorder=3)
        ax.plot(r.gap_snv_median_pct, i, "o", ms=4.5, color=col, mec="white", mew=0.4, zorder=3)
        ax.plot(r.gap_oracle_median_pct, i, "D", ms=3.6, color="#333333", mec="white", mew=0.3, zorder=3)
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels([short(m) for m in t.model], fontsize=6.5)
    for lab, f in zip(ax.get_yticklabels(), t.family):
        lab.set_color(plot_style.FAMILY_COLORS[f])
        lab.set_fontweight("bold")
    ax.set_ylim(len(t) - 0.5, -0.5)
    ax.set_xscale("symlog", linthresh=10)
    ax.set_xlim(-0.5, 400)
    ax.set_xticks([0, 10, 25, 50, 100, 200, 400])
    ax.set_xticklabels(["0", "10", "25", "50", "100", "200", "400"], fontsize=6.5)
    ax.set_xlabel("RMSE above the task's best configuration (%, median over 86 regression tasks)", fontsize=6.5)
    ax.grid(axis="y", visible=False)
    ax.set_title("(a) Distance from the best configuration, per model", fontsize=7.5, loc="left")
    hs = [Line2D([], [], marker="o", ls="", mfc="white", mec="#555555", ms=4.5, label="no preprocessing"),
          Line2D([], [], marker="o", ls="", color="#555555", ms=4.5, label="SNV"),
          Line2D([], [], marker="D", ls="", color="#333333", ms=3.6, label="best recipe per task (in-sample)")]
    ax.legend(handles=hs, fontsize=6, loc="lower left", frameon=True, framealpha=0.95)
    rows = [("regression", "all", "Regression,\nall 14 models"), ("regression", "all_but_svm", "Regression,\nwithout SVM"),
            ("regression", "foundation", "Regression,\n4 tabular FMs"), ("classification", "all", "Classification,\nall 15 models"),
            ("classification", "foundation", "Classification,\n4 tabular FMs")]
    ax2 = fig.add_axes([0.72, 0.16, 0.26, 0.72])
    cols, names = ["#9a9a9a", BETTER, "#56B4E9"], ["model", "recipe", "model × recipe"]
    for i, (task, sub, lab) in enumerate(rows):
        v = var[(var.task_type == task) & (var.subset == sub)].iloc[0]
        vals = [v.mean_share_model, v.mean_share_recipe, v.mean_share_interaction]
        left = 0.0
        for x, c, n in zip(vals, cols, names):
            ax2.barh(i, x, left=left, color=c, height=0.62, lw=0, label=n if i == 0 else None)
            if x >= 0.08:
                ax2.text(left + x / 2, i, f"{100 * x:.0f}", ha="center", va="center", fontsize=6,
                         color="white" if c != "#56B4E9" else "#1a1a1a")
            left += x + 0.006
    ax2.set_yticks(range(len(rows)))
    ax2.set_yticklabels([r[2] for r in rows], fontsize=6)
    ax2.set_ylim(len(rows) - 0.5, -0.5)
    ax2.set_xlim(0, 1.03)
    ax2.set_xticks([0, 0.5, 1])
    ax2.set_xticklabels(["0", "50", "100%"], fontsize=6.5)
    ax2.grid(False)
    ax2.set_title("(b) Variance shares per task", fontsize=7.5, loc="left")
    ax2.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.4, -0.06), ncol=3, frameon=False,
               handlelength=1.0, columnspacing=0.8)
    _clean(ax2)
    _save(fig, out, "model_vs_recipe", png)


def evidence_ladder(nat: Path, out: Path, png: bool) -> None:
    unit = pd.read_csv(nat / "recipe_effects_by_unit.csv")
    m2o = pd.read_csv(nat / "many_to_one.csv")
    fig = plt.figure(figsize=(plot_style.TEXT_WIDTH, 3.0))
    ax = fig.add_axes([0.175, 0.16, 0.40, 0.72])
    u = unit[unit.task_type == "regression"]
    levels = [("pair", "1,204 model–task pairs", "#bdbdbd"), ("target", "86 tasks", "#7f7f7f"),
              ("dataset", "28 datasets", BETTER)]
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
    ax.set_xlabel("mean change in RMSE against none (%, 95% interval)", fontsize=6.5)
    ax.tick_params(labelsize=6.5)
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=6, loc="upper right", frameon=True, framealpha=0.95, title="weighted equally",
              title_fontsize=6)
    ax.set_title("(a) Regression effect by unit of analysis", fontsize=7.5, loc="left")
    ax2 = fig.add_axes([0.785, 0.16, 0.195, 0.72])
    blocks = [("model_target", "model × task"), ("model_dataset", "model × dataset"), ("dataset", "dataset")]
    tests = [("better_nemenyi", "Nemenyi", "#bdbdbd"), ("better_bonferroni_dunn", "Bonferroni–Dunn", "#7f7f7f"),
             ("better_holm_wilcoxon", "Holm–Wilcoxon", BETTER)]
    yy, ylabels = [], []
    pos = 0.0
    for task, tl in [("regression", "Regr."), ("classification", "Class.")]:
        for b, bl in blocks:
            g = m2o[(m2o.task_type == task) & (m2o.blocking == b)]
            for k, (col, tname, c) in enumerate(tests):
                n = int(g[col].sum())
                y = pos + (k - 1) * 0.26
                ax2.barh(y, n, height=0.24, color=c, lw=0, label=tname if (task == "regression" and b == "model_target") else None)
                ax2.text(n + 0.3, y, str(n), va="center", fontsize=5.5)
            yy.append(pos)
            ylabels.append(f"{tl} {bl}")
            pos += 1.0
        pos += 0.4
    ax2.set_yticks(yy)
    ax2.set_yticklabels(ylabels, fontsize=5.8)
    ax2.set_ylim(pos - 0.6, -0.6)
    ax2.set_xlim(0, 23)
    ax2.tick_params(labelsize=6.5)
    ax2.grid(axis="y", visible=False)
    ax2.set_xlabel("of 22 recipes, 5% level", fontsize=6.5)
    ax2.set_title("(b) Recipes above none", fontsize=7.5, loc="left")
    ax2.legend(fontsize=5.8, loc="lower right", frameon=True, framealpha=0.95)
    _clean(ax2)
    _save(fig, out, "evidence_ladder", png)


def sensitivity_vs_heldout(analysis_dir: Path, nat: Path, out: Path, png: bool) -> None:
    ho = pd.read_csv(analysis_dir / "heldout_fixed_best.csv")
    gains = pd.read_csv(nat / "model_gains.csv")
    fam = {m: f for m, f in zip(gains.model, gains.family) if not m.startswith("[")}
    fig, axes = plt.subplots(1, 3, figsize=(plot_style.TEXT_WIDTH, 3.0), gridspec_kw={"wspace": 0.75})
    for ax, task, title in [(axes[0], "regression", "(a) Regression, global score"),
                            (axes[1], "classification", "(b) Classification, global score")]:
        t = ho[(ho.task_type == task) & ho.model.isin(list(fam))].sort_values("full_insample_gain_global_norm").reset_index(drop=True)
        for i, r in t.iterrows():
            stable = r["heldout_gain_global_norm_p2.5"] > 0
            col = plot_style.FAMILY_COLORS[fam[r.model]]
            ax.plot([r["heldout_gain_global_norm_p2.5"], r["heldout_gain_global_norm_p97.5"]], [i, i],
                    color=col, lw=1.0, alpha=0.9 if stable else 0.45, solid_capstyle="round")
            ax.plot(r.heldout_gain_global_norm_mean, i, "o", ms=4, color=col if stable else "white", mec=col, mew=0.9)
            ax.plot(r.full_insample_gain_global_norm, i, "|", ms=7, color="#333333", mew=1.0)
        ax.axvline(0, color="#444444", lw=0.6)
        ax.set_yticks(range(len(t)))
        ax.set_yticklabels([short(m) for m in t.model], fontsize=6)
        for lab, m in zip(ax.get_yticklabels(), t.model):
            lab.set_color(plot_style.FAMILY_COLORS[fam[m]])
            lab.set_fontweight("bold")
        ax.set_ylim(len(t) - 0.5, -0.5)
        ax.set_xlabel("gain over none (global score)", fontsize=6.5)
        ax.tick_params(labelsize=6)
        ax.grid(axis="y", visible=False)
        ax.set_title(title, fontsize=7.5, loc="left")
    g = gains[(gains.task_type == "regression") & ~gains.model.str.startswith("[")]
    g = g.sort_values("fixed_native_insample_dsw_pct", ascending=False).reset_index(drop=True)
    ax = axes[2]
    for i, r in g.iterrows():
        col = plot_style.FAMILY_COLORS[r.family]
        stable = r.transferred_dsw_hi_pct < 0
        ax.plot([r.transferred_dsw_lo_pct, r.transferred_dsw_hi_pct], [i, i], color=col, lw=1.0,
                alpha=0.9 if stable else 0.45, solid_capstyle="round")
        ax.plot(r.transferred_dsw_pct, i, "o", ms=4, color=col if stable else "white", mec=col, mew=0.9)
        ax.plot(r.fixed_native_insample_dsw_pct, i, "|", ms=7, color="#333333", mew=1.0)
    ax.axvline(0, color="#444444", lw=0.6)
    ax.set_yticks(range(len(g)))
    ax.set_yticklabels([short(m) for m in g.model], fontsize=6)
    for lab, f in zip(ax.get_yticklabels(), g.family):
        lab.set_color(plot_style.FAMILY_COLORS[f])
        lab.set_fontweight("bold")
    ax.set_ylim(len(g) - 0.5, -0.5)
    ax.set_xlabel("change in RMSE against none (%)", fontsize=6.5)
    ax.tick_params(labelsize=6)
    ax.grid(axis="y", visible=False)
    ax.set_title("(c) Regression, RMSE", fontsize=7.5, loc="left")
    hs = [Line2D([], [], marker="|", ls="", color="#333333", ms=7, mew=1.0, label="in-sample"),
          Line2D([], [], marker="o", ls="", color="#555555", ms=4, label="held out, interval excludes 0"),
          Line2D([], [], marker="o", ls="", mfc="white", mec="#555555", ms=4, label="held out, interval includes 0")]
    fig.legend(handles=hs, loc="lower center", ncol=3, fontsize=6, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(left=0.09, right=0.99, top=0.9, bottom=0.25)
    _save(fig, out, "sensitivity_vs_heldout", png)


def selection_by_size(nat: Path, out: Path, png: bool) -> None:
    t = pd.read_csv(nat / "tiny_selection.csv")
    rules = [("snv", "always SNV"), ("transferred", "recipe chosen on\nother datasets"),
             ("per_task", "chosen per task\non held-out folds")]
    sizes = [("n>=50 (main grid)", "≥ 50 spectra (main grid)", BETTER), ("n<50 (Study 9)", "< 50 spectra (tiny datasets)", "#E69F00")]
    fig, axes = plt.subplots(1, 2, figsize=(plot_style.TEXT_WIDTH, 2.3), gridspec_kw={"wspace": 0.55})
    for k, (s, lab, col) in enumerate(sizes):
        x = t[t.sample_size == s].set_index("rule")
        for i, (r, rl) in enumerate(rules):
            y = i + (k - 0.5) * 0.3
            axes[0].plot([x.loc[r, "dsw_lo_pct"], x.loc[r, "dsw_hi_pct"]], [y, y], color=col, lw=1.1)
            axes[0].plot(x.loc[r, "dsw_pct"], y, "o", ms=4, color=col, mec="white", mew=0.3,
                         label=lab if i == 0 else None)
            axes[0].plot(x.loc[r, "median_pct"], y, "x", ms=4, color=col, mew=0.9)
            axes[1].barh(y, 100 * x.loc[r, "share_worse_than_none"], height=0.28, color=col, lw=0)
            axes[1].text(100 * x.loc[r, "share_worse_than_none"] + 0.8, y,
                         f"{100 * x.loc[r, 'share_worse_than_none']:.0f}%", va="center", fontsize=5.8)
    for ax in axes:
        ax.set_yticks(range(len(rules)))
        ax.set_yticklabels([r[1] for r in rules], fontsize=6.5)
        ax.set_ylim(len(rules) - 0.5, -0.6)
        ax.tick_params(labelsize=6.5)
        ax.grid(axis="y", visible=False)
    axes[0].axvline(0, color="#444444", lw=0.6)
    axes[0].set_xlabel("change in RMSE against none (%)\n● mean over targets (95% interval), × median pair", fontsize=6.3)
    axes[0].set_title("(a) Gain of each selection rule", fontsize=7.5, loc="left")
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=6, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    axes[1].set_xlim(0, 50)
    axes[1].set_xlabel("model–task pairs worse than none (%)", fontsize=6.5)
    axes[1].set_title("(b) Reliability", fontsize=7.5, loc="left")
    _clean(axes[1])
    fig.subplots_adjust(left=0.17, right=0.98, top=0.80, bottom=0.27)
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
        ax.plot([r.median_val, r.median_test], [i, i], color="#c8c8c8", lw=1.4)
        ax.plot(r.median_val, i, "o", ms=4, mfc="white", mec="#333333", mew=0.9)
        ax.plot(r.median_test, i, "o", ms=4, color=WORSE)
    ax.set_yticks(range(len(mc)))
    ax.set_yticklabels([names[k] for k in mc.key], fontsize=6)
    ax.set_ylim(len(mc) - 0.5, -0.5)
    ax.set_xlabel("median balanced accuracy over configurations", fontsize=6.5)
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
            ("without the 3\nsubsampled targets", int(sub.loc["without_subsampled", "n_better_than_none"]), "#7f7f7f")]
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
    model_vs_recipe(nat, args.out_dir, args.png)
    evidence_ladder(nat, args.out_dir, args.png)
    sensitivity_vs_heldout(args.analysis_dir, nat, args.out_dir, args.png)
    selection_by_size(nat, args.out_dir, args.png)
    subject_split(nat, args.per_spectrum_cd, args.out_dir, args.png)


if __name__ == "__main__":
    main()
