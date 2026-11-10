#!/usr/bin/env python3
r"""Main-text figures of the main-grid results that rest on ``analyze_study1_native_effects.py``.

Reads ``<analysis-dir>/native/*.csv`` and the normalised-score outputs of the same analysis run
(``heldout_fixed_best_family.csv``) and writes PDF (and PNG with ``--png``) into ``--out-dir``:

  effect_map.pdf               recipe x model family change against none, regression (% RMSE)
                               and classification (pp balanced accuracy), median over (model, target) pairs, with all-model intervals and cost
  model_vs_recipe.pdf          error above each task's best configuration per model; variance
                               shares of model, recipe, their interaction and fold noise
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
import json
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
             "Deep learning": "Deep\nnets", "Tabular foundation": "Tabular\nFMs"}
BETTER, WORSE, NEUTRAL = plot_style.BETTER, plot_style.WORSE, plot_style.NEUTRAL
CMAP = plot_style.DIVERGING
BLACK, SKY = plot_style.OKABE_ITO[7], plot_style.OKABE_ITO[1]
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
    spec = {"regression": dict(sign=-1, lim=20, lab=5, white=15, xl=25, ticks=[-20, 0, 20], unit="%",
                               cb=([20, 10, 0, -10, -20], ["+20% (worse)", "+10", "0", "−10", "−20% (better)"])),
            "classification": dict(sign=1, lim=8, lab=2, white=6.5, xl=12, ticks=[-8, 0, 8], unit="pp",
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
        ax3.barh(i, np.log2(c), height=0.55, color=SKY, lw=0)
        ax3.text(max(np.log2(c), 0) + 0.15, i, f"×{c:.1f}", va="center", fontsize=5.5)
    ax3.set_ylim(len(order) - 0.5, -0.5)
    ax3.set_yticks([])
    ax3.set_xlim(-0.5, 4.5)
    ax3.set_xticks([])  # each bar carries its multiplier
    ax3.axvline(0, color="#555555", lw=0.5)
    ax3.set_title("training\ntime", fontsize=6, pad=3)
    _clean(ax3, keep=())
    ax3.grid(False)
    _save(fig, out, "effect_map", png)


def model_vs_recipe(nat: Path, out: Path, png: bool) -> None:
    gap = pd.read_csv(nat / "model_gap.csv")
    var = pd.read_csv(nat / "variance_summary.csv")
    t = gap[gap.task_type == "regression"].sort_values("gap_none_median_pct").reset_index(drop=True)
    g_reg = pd.read_csv(nat / "global_recipe.csv").set_index("task_type").loc["regression", "recipe"]
    fig = plt.figure(figsize=(plot_style.TEXT_WIDTH, 3.0))
    ax = fig.add_axes([0.10, 0.16, 0.48, 0.72])
    for i, r in t.iterrows():
        col = plot_style.FAMILY_COLORS[r.family]
        ax.plot([r.gap_oracle_median_pct, r.gap_none_median_pct], [i, i], color=NEUTRAL, alpha=0.5, lw=1.6,
                solid_capstyle="round", zorder=1)
        ax.plot(r.gap_none_median_pct, i, "o", ms=4.5, mfc="white", mec=col, mew=1.0, zorder=3)
        ax.plot(r.gap_global_median_pct, i, "o", ms=4.5, color=col, mec="white", mew=0.4, zorder=3)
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
    ax.set_xlabel("RMSE above the task's best configuration (%)", fontsize=6.5)
    ax.grid(axis="y", visible=False)
    ax.set_title("(a) Distance from the best configuration, per model", fontsize=7.5, loc="left")
    hs = [Line2D([], [], marker="o", ls="", mfc="white", mec=BLACK, ms=4.5, label="no preprocessing"),
          Line2D([], [], marker="o", ls="", color=BLACK, ms=4.5, label=f"global recipe ({g_reg})"),
          Line2D([], [], marker="D", ls="", color=plot_style.RULE_COLORS["oracle"], ms=3.6, label="oracle")]
    ax.legend(handles=hs, fontsize=6, loc="upper right", frameon=True, framealpha=0.95)
    rows = [("regression", "all", "Regression\nall, N = 14"),
            ("regression", "foundation", "Regression\nFMs, N = 4"), ("classification", "all", "Classification\nall, N = 15"),
            ("classification", "foundation", "Classification\nFMs, N = 4")]
    ax2 = fig.add_axes([0.72, 0.16, 0.26, 0.72])
    # Fold noise: the part of the model x recipe sum of squares that fold-to-fold noise alone
    # would produce (df_mr * MS_e), split out of the interaction.
    cols = [BLACK, BETTER, SKY, NEUTRAL]
    names = ["model", "recipe", "model × recipe", "fold noise"]
    for i, (task, sub, lab) in enumerate(rows):
        v = var[(var.task_type == task) & (var.subset == sub)].iloc[0]
        vals = [v.mean_share_model, v.mean_share_recipe, v.mean_share_interaction_net, v.mean_share_noise]
        left = 0.0
        for x, c, n in zip(vals, cols, names):
            ax2.barh(i, x, left=left, color=c, height=0.62, lw=0, label=n if i == 0 else None)
            if x >= 0.08:
                ax2.text(left + x / 2, i, f"{100 * x:.0f}", ha="center", va="center", fontsize=6,
                         color="#1a1a1a" if c in (SKY, NEUTRAL) else "white")
            left += x + 0.006
    ax2.set_yticks(range(len(rows)))
    ax2.set_yticklabels([r[2] for r in rows], fontsize=6)
    ax2.set_ylim(len(rows) - 0.5, -0.5)
    ax2.set_xlim(0, 1.03)
    ax2.set_xticks([0, 0.5, 1])
    ax2.set_xticklabels(["0", "50", "100%"], fontsize=6.5)
    ax2.grid(False)
    ax2.set_title("(b) Variance shares per task", fontsize=7.5, loc="left")
    ax2.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.4, -0.06), ncol=2, frameon=False,
               handlelength=1.0, columnspacing=0.8)
    _clean(ax2)
    _save(fig, out, "model_vs_recipe", png)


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
    # Halves of whole dataset families; the per-dataset split is
    # heldout_fixed_best.csv.
    ho = pd.read_csv(analysis_dir / "heldout_fixed_best_family.csv")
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
            ax.plot(r.full_insample_gain_global_norm, i, "|", ms=7, color=BLACK, mew=1.0)
        ax.axvline(0, color="#444444", lw=0.6)
        ax.set_yticks(range(len(t)))
        ax.set_yticklabels([short(m) for m in t.model], fontsize=6)
        for lab, m in zip(ax.get_yticklabels(), t.model):
            lab.set_color(plot_style.FAMILY_COLORS[fam[m]])
            lab.set_fontweight("bold")
        ax.set_ylim(len(t) - 0.5, -0.5)
        ax.set_xlabel("gain over none", fontsize=6.5)
        ax.tick_params(labelsize=6)
        ax.grid(axis="y", visible=False)
        ax.set_title(title, fontsize=7.5, loc="left")
    # (c): same half-splits and the same fixed-best choice as (a), scored in RMSE.
    pc = lambda v: 100 * (np.exp(v) - 1)
    g = ho[(ho.task_type == "regression") & ho.model.isin(list(fam))].assign(family=lambda x: x.model.map(fam))
    g = g.sort_values("full_insample_native_effect", ascending=False).reset_index(drop=True)
    ax = axes[2]
    for i, r in g.iterrows():
        col = plot_style.FAMILY_COLORS[r.family]
        stable = r["heldout_native_effect_p97.5"] < 0
        ax.plot([pc(r["heldout_native_effect_p2.5"]), pc(r["heldout_native_effect_p97.5"])], [i, i], color=col, lw=1.0,
                alpha=0.9 if stable else 0.45, solid_capstyle="round")
        ax.plot(pc(r.heldout_native_effect_mean), i, "o", ms=4, color=col if stable else "white", mec=col, mew=0.9)
        ax.plot(pc(r.full_insample_native_effect), i, "|", ms=7, color=BLACK, mew=1.0)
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
    hs = [Line2D([], [], marker="|", ls="", color=BLACK, ms=7, mew=1.0, label="in-sample"),
          Line2D([], [], marker="o", ls="", color=BLACK, ms=4, label="held out, interval excludes 0"),
          Line2D([], [], marker="o", ls="", mfc="white", mec=BLACK, ms=4, label="held out, interval includes 0")]
    fig.legend(handles=hs, loc="lower center", ncol=3, fontsize=6, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(left=0.09, right=0.99, top=0.9, bottom=0.25)
    _save(fig, out, "sensitivity_vs_heldout", png)


def target_medians(pairs: pd.DataFrame, rules: list[str]) -> pd.DataFrame:
    """One row per target: the median of each rule over the target's models."""
    return pairs.groupby(["n_lo", "dataset", "key"])[rules].median().reset_index()


def selection_by_size(nat: Path, out: Path, png: bool) -> None:
    """Selection rules by task size, regression, the models fitted on the tiny datasets too: tiny
    datasets (< 50 spectra) and main-grid targets binned by labelled spectra. One point per target
    (median over its models), a bar for each group's median and, above each rule, the share of
    targets worse than ``none``. The axis ends at -75 and +100%; points beyond
    are drawn at the edge. Targets of datasets the provider had already preprocessed
    (``configs/datasets/provider_preprocessing.json``) are drawn as open markers."""
    prov = json.loads((REPO_ROOT / "configs/datasets/provider_preprocessing.json").read_text())
    pre = set(prov["datasets"]) | set(prov["tiny_datasets"])
    pairs = pd.concat([pd.read_csv(nat / "tiny_selection_pairs.csv").assign(n_lo=0),
                       pd.read_csv(nat / "selection_by_size_pairs.csv")], ignore_index=True)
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
            m = tg["dataset"].isin(pre).to_numpy()
            ax.scatter(x[~m], y[~m], s=7, color=col, marker=mk, alpha=0.55, lw=0, clip_on=False)
            ax.scatter(x[m], y[m], s=9, facecolors="white", edgecolors=col, marker=mk, lw=0.7, clip_on=False,
                       zorder=3)
            ax.plot([c - 0.12, c + 0.12], [np.median(v)] * 2, color="#111111", lw=1.2, solid_capstyle="butt")
            ax.text(c, 1.02, f"{100 * (v > 0).mean():.0f}", transform=above, ha="center", va="bottom", fontsize=6.5,
                    color="#333333")
    ax.axhline(0, color="#444444", lw=0.6)
    ax.axvline(0.5, color="#222222", lw=0.9)
    ax.set_yticks(np.log(1 + np.array(ticks) / 100))
    ax.set_yticklabels([f"{v:+d}" if v else "0" for v in ticks])
    ax.set_ylim(bottom, top)
    ax.set_ylabel("Δ RMSE vs. none (%)", fontsize=6.5)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([f"{labels[g]}\nN = {(t.n_lo == g).sum()}" for g in groups], fontsize=6)
    ax.set_xlabel("spectra per task", fontsize=6.5)
    ax.tick_params(labelsize=6.3)
    ax.grid(axis="x", visible=False)
    _clean(ax)
    hs = [Line2D([], [], marker=mk, ls="", ms=4, color=col, label=lab) for _, lab, col, mk in rules]
    hs.append(Line2D([], [], marker="o", ls="", ms=4, mfc="white", mec="#555555", mew=0.7,
                     label="open: preprocessed by the provider"))
    fig.legend(handles=hs, loc="lower center", ncol=4, fontsize=6, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(left=0.08, right=0.985, top=0.92, bottom=0.25)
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
    model_vs_recipe(nat, args.out_dir, args.png)
    evidence_ladder(nat, args.out_dir, args.png)
    sensitivity_vs_heldout(args.analysis_dir, nat, args.out_dir, args.png)
    selection_by_size(nat, args.out_dir, args.png)
    subject_split(nat, args.per_spectrum_cd, args.out_dir, args.png)


if __name__ == "__main__":
    main()
