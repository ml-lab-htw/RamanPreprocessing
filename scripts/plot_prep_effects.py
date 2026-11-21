#!/usr/bin/env python
r"""Plots for the preprocessing-recipe effects analysis (Phase 4).

Standalone script: run directly, no orchestrator needed --
    python scripts/plot_prep_effects.py --results-root results --run-prefix pilot_prep_

Reads the CSVs written by ``scripts/analyze_prep_effects.py`` (run that first) and renders
figures answering this study's core question -- which preprocessing recipe helps which model,
under which conditions -- plus the robustness check (docs/studies.md (Analysis conventions)): rankings split
by task type, robustness across aggregation levels, oracle-vs-used comparison.

Not yet registered in ``PlotPipeline``: that pattern assumes one ``--config <benchmark.json>``
per step, but this script aggregates across the WHOLE recipe grid (21 configs), matching
``analyze_prep_effects.py``'s own ``--results-root``/``--run-prefix`` CLI instead -- register
both once the full grid replaces the pilot and a stable calling convention is settled.

Outputs (under ``<results-root>/analysis/figures/``):
  win_rate_by_recipe.png       win-rate vs 'none', classification + regression side by side
  within_rank_heatmap_{task}.png   per (model, recipe) within-model mean rank, one per task
  aggregation_robustness.png   win-rate vs 'none' at target/dataset/domain levels, side by side
  oracle_vs_used.png           per-model global rank at used/fixed_best/oracle tiers
  speed_vs_score.png           median wall-clock time (train+inference, log scale) vs mean
                                global normalized score, one point per model -- needs
                                results/analysis/timing_summary.csv (run
                                scripts/collect_timing.py first); skipped with a warning
                                if that file is absent
  spectral_quality_effects_{task}.png
                                domain-adjusted continuous spectral-quality slope for every
                                recipe and model family; emitted only for complete/final data
  recipe_elo.png                Bradley-Terry Elo rating per recipe with bootstrap CI whiskers,
                                'none' anchored at 1000; needs results/analysis/recipe_elo.csv
                                (run scripts/analyze_recipe_significance.py first); skipped with
                                a warning if that file is absent

Usage
-----
    python scripts/plot_prep_effects.py
    python scripts/plot_prep_effects.py --results-root results --run-prefix pilot_prep_
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import ScaledTranslation
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import friedmanchisquare

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
import plot_style  # noqa: E402  -- shared Okabe-Ito palette + seaborn theme, see that module
from analyze_prep_effects import _cd_cliques, _nemenyi_cd  # noqa: E402  -- one CD implementation

REPO_ROOT = SCRIPTS_DIR.parent
plot_style.apply()
DISPLAY_NAMES = json.loads(
    (REPO_ROOT / "configs" / "preprocessing_display_names.json").read_text()
)

# Set by main() from --mark-preliminary; read by _save(). Module-level rather than threaded
# through every plot_* function's signature -- these are simple, sequential CLI scripts, not a
# library, and every plot_* function needs this flag identically.
_MARK_PRELIMINARY = False


def _save(fig, path: Path, **savefig_kw) -> None:
    if _MARK_PRELIMINARY:
        plot_style.placeholder_watermark(fig)
    fig.savefig(path, dpi=plot_style.DPI, **savefig_kw)
    plt.close(fig)


TASK_ORDER = ["classification", "regression"]
TASK_LABEL = {"classification": "Classification", "regression": "Regression"}


def _load(analysis_dir: Path, name: str) -> pd.DataFrame:
    path = analysis_dir / name
    if not path.is_file():
        raise SystemExit(f"{path} not found -- run scripts/analyze_prep_effects.py first.")
    return pd.read_csv(path)


def plot_win_rate_by_recipe(within: pd.DataFrame, out_dir: Path) -> None:
    """Win-rate vs 'none', target-level, averaged over models -- the headline chart."""
    df = within[within["agg_level"] == "target"]
    order = (df[df["task_type"] == "classification"]
             .groupby("recipe")["win_rate"].mean().sort_values(ascending=False).index)
    order = [r for r in order if r != "none"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    for ax, task in zip(axes, TASK_ORDER):
        sub = df[(df["task_type"] == task) & (df["recipe"] != "none")]
        means = sub.groupby("recipe")["win_rate"].mean().reindex(order)
        sns.barplot(x=means.values, y=means.index, ax=ax, color=plot_style.OKABE_ITO[4])
        ax.axvline(0.5, color="black", linestyle="--", linewidth=1)
        ax.set_title(TASK_LABEL[task])
        ax.set_xlabel("Win-rate vs 'none'")
        ax.set_xlim(0, 1)
    axes[0].set_ylabel("Recipe")
    axes[1].set_ylabel("")
    fig.suptitle("Preprocessing recipe win-rate vs no preprocessing (target-level, mean over models)")
    fig.tight_layout()
    _save(fig, out_dir / "win_rate_by_recipe.png")


def plot_recipe_elo(elo: pd.DataFrame, out_dir: Path) -> None:
    """Bradley-Terry Elo rating per recipe, target-level pairwise comparisons pooled over
    models, with dataset-clustered-bootstrap 95% CI whiskers. Anchored so 'none' = 1000
    (scripts/analyze_recipe_significance.py -- Elo methodology borrowed from SelectArena,
    literature/SelectArena.pdf Appendix D.2, applied to this study's recipe grid instead of
    their feature-selection methods)."""
    order = (elo[elo["task_type"] == "classification"]
             .sort_values("elo", ascending=False)["recipe"])

    lo = min(elo["elo_ci_low"].fillna(elo["elo"]).min(), elo["elo"].min()) - 30
    hi = max(elo["elo_ci_high"].fillna(elo["elo"]).max(), elo["elo"].max()) + 30

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    for ax, task in zip(axes, TASK_ORDER):
        sub = elo[elo["task_type"] == task].set_index("recipe").reindex(order)
        has_ci = sub["elo_ci_low"].notna().all()
        xerr = (np.vstack([sub["elo"] - sub["elo_ci_low"], sub["elo_ci_high"] - sub["elo"]])
                if has_ci else None)
        ax.barh(sub.index, sub["elo"] - lo, left=lo, xerr=xerr, color=plot_style.OKABE_ITO[4],
                ecolor="0.35", capsize=2)
        ax.axvline(1000, color="black", linestyle="--", linewidth=1)
        ax.set_title(TASK_LABEL[task])
        ax.set_xlabel("Elo rating (Bradley-Terry, 'none' = 1000)")
        ax.set_xlim(lo, hi)
    axes[0].set_ylabel("Recipe")
    axes[1].set_ylabel("")
    axes[0].invert_yaxis()
    fig.suptitle("Preprocessing recipe Bradley-Terry Elo rating (target-level pairwise "
                 "comparisons, pooled over models)")
    fig.tight_layout()
    _save(fig, out_dir / "recipe_elo.png")


def plot_within_rank_heatmap(within: pd.DataFrame, out_dir: Path) -> None:
    """Per (model, recipe) mean within-model rank -- which recipe is best for which model."""
    df = within[within["agg_level"] == "target"]
    for task in TASK_ORDER:
        sub = df[df["task_type"] == task]
        if sub.empty:
            continue
        pivot = sub.pivot(index="model", columns="recipe", values="within_rank")
        # Column order: mean rank across models, best (lowest) first.
        pivot = pivot[pivot.mean().sort_values().index]
        fig, ax = plt.subplots(figsize=(0.55 * pivot.shape[1] + 2, 0.4 * pivot.shape[0] + 2))
        sns.heatmap(pivot, annot=True, fmt=".1f", cmap=plot_style.SEQUENTIAL.reversed(), ax=ax,
                    cbar_kws={"label": "Mean within-model rank (lower=better)"})
        ax.set_title(f"Within-model recipe rank -- {TASK_LABEL[task]}")
        ax.set_xlabel("Recipe")
        ax.set_ylabel("Model")
        fig.tight_layout()
        _save(fig, out_dir / f"within_rank_heatmap_{task}.png")


def plot_aggregation_robustness(within: pd.DataFrame, out_dir: Path) -> None:
    """Win-rate vs 'none' at target/dataset/domain levels -- does the recipe ranking hold
    up across aggregation grains (robustness check)."""
    df = within[within["recipe"] != "none"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 7), sharex=True)
    for ax, task in zip(axes, TASK_ORDER):
        sub = df[df["task_type"] == task]
        means = (sub.groupby(["recipe", "agg_level"])["win_rate"].mean()
                 .reset_index())
        order = (means[means["agg_level"] == "target"]
                 .sort_values("win_rate", ascending=False)["recipe"])
        sns.barplot(data=means, x="win_rate", y="recipe", hue="agg_level",
                    order=order, ax=ax)
        ax.axvline(0.5, color="black", linestyle="--", linewidth=1)
        ax.set_title(TASK_LABEL[task])
        ax.set_xlabel("Win-rate vs 'none'")
        ax.set_xlim(0, 1)
        ax.legend(title="Aggregation level")
    axes[0].set_ylabel("Recipe")
    axes[1].set_ylabel("")
    fig.suptitle("Win-rate robustness across aggregation levels (target / dataset / domain)")
    fig.tight_layout()
    _save(fig, out_dir / "aggregation_robustness.png")


def plot_oracle_vs_used(tiers: pd.DataFrame, out_dir: Path) -> None:
    """Per-model global rank at used/fixed_best/oracle tiers -- how much is left on the
    table by not tuning the preprocessing recipe per model, and per target."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 8), sharex=True)
    for ax, task in zip(axes, TASK_ORDER):
        sub = tiers[tiers["task_type"] == task].sort_values("used_global_rank")
        if sub.empty:
            continue
        y = range(len(sub))
        ax.hlines(y, sub["oracle_global_rank"], sub["used_global_rank"], color="lightgray", zorder=1)
        ax.scatter(sub["used_global_rank"], y, label="Used (none)", zorder=2, color=plot_style.OKABE_ITO[5])
        ax.scatter(sub["fixed_best_global_rank"], y, label="Fixed-best", zorder=2, color=plot_style.OKABE_ITO[0])
        ax.scatter(sub["oracle_global_rank"], y, label="Oracle (per-target)", zorder=2, color=plot_style.OKABE_ITO[2])
        ax.set_yticks(list(y))
        ax.set_yticklabels(sub["model"])
        ax.invert_xaxis()  # lower rank = better, put "better" on the right visually
        ax.set_title(TASK_LABEL[task])
        ax.set_xlabel("Mean global rank (lower=better)")
    axes[0].legend(loc="lower right")
    fig.suptitle("Oracle-vs-used preprocessing selection (global rank against the whole grid)")
    fig.tight_layout()
    _save(fig, out_dir / "oracle_vs_used.png")


def plot_speed_vs_score(global_summary: pd.DataFrame, timing: pd.DataFrame, out_dir: Path) -> None:
    """Median total wall-clock time (train+inference, pooled across every recipe/target --
    see scripts/collect_timing.py) vs mean global normalized score (pooled across
    every recipe/target/task -- normalized score is comparable across classification and
    regression by construction, best=1/median=0, so pooling both tasks into one point per
    model is valid, unlike raw metrics which aren't comparable across task types).
    """
    quality = (global_summary[global_summary["agg_level"] == "target"]
               .groupby("model")["global_norm_score"].mean()
               .rename("mean_global_norm_score"))
    df = timing.set_index("model").join(quality, how="inner").reset_index()
    if df.empty:
        print("plot_speed_vs_score: no overlapping models between timing and score data, skipping.")
        return

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.set_xscale("log")
    ax.errorbar(df["median_total_time_s"], df["mean_global_norm_score"],
                xerr=[df["median_total_time_s"] - df["p25_total_time_s"],
                      df["p75_total_time_s"] - df["median_total_time_s"]],
                fmt="o", color=plot_style.OKABE_ITO[4], ecolor="lightgray", elinewidth=1.5, capsize=3, zorder=2)
    for _, row in df.iterrows():
        ax.annotate(row["model"], (row["median_total_time_s"], row["mean_global_norm_score"]),
                    textcoords="offset points", xytext=(6, 4), fontsize=9)
    ax.set_xlabel("Median wall-clock time per run, train+inference (s, log scale)\n"
                  "error bars: IQR (25th-75th percentile)")
    ax.set_ylabel("Mean global normalized score (best=1, median=0)")
    ax.set_title("Speed vs. quality, pooled across all recipes and targets (pilot)")
    fig.tight_layout()
    _save(fig, out_dir / "speed_vs_score.png")


def plot_spectral_quality_effects(effects: pd.DataFrame, out_dir: Path) -> None:
    """Domain-adjusted continuous quality slopes by recipe, family, and task type."""
    if _MARK_PRELIMINARY or set(effects.get("analysis_scope", [])) != {"full_grid"}:
        print("Skipping spectral-quality effect figure: slopes are preliminary/diagnostic.")
        for old_name in ["spectral_quality_effects.png",
                         "spectral_quality_effects_classification.png",
                         "spectral_quality_effects_regression.png"]:
            (out_dir / old_name).unlink(missing_ok=True)
        return
    families = plot_style.FAMILY_ORDER
    finite = effects["quality_beta_per_10db"].dropna().abs()
    limit = max(float(finite.max()), 0.01) if not finite.empty else 0.1
    cmap = plot_style.DIVERGING
    recipe_order = (effects.groupby("recipe")["mean_benefit_vs_none"]
                    .mean().sort_values(ascending=False).index)
    missing_names = sorted(set(recipe_order) - set(DISPLAY_NAMES))
    if missing_names:
        raise ValueError(f"Missing preprocessing display names: {missing_names}")
    display_order = [DISPLAY_NAMES[recipe] for recipe in recipe_order]
    for task in TASK_ORDER:
        fig, axes = plt.subplots(1, len(families), figsize=(3.6 * len(families), 9),
                                 sharey=True, layout="constrained")
        for col, family in enumerate(families):
            ax = axes[col]
            sub = effects[(effects["task_type"] == task)
                          & (effects["model_family"] == family)].set_index("recipe")
            values = sub["quality_beta_per_10db"].reindex(recipe_order).to_frame("Slope")
            intervals = sub.reindex(recipe_order)
            values.index = display_order
            sns.heatmap(values, cmap=cmap, center=0, vmin=-limit, vmax=limit,
                        cbar=False, ax=ax)
            excludes_zero = ((intervals["quality_beta_ci_low"] > 0)
                             | (intervals["quality_beta_ci_high"] < 0))
            y = np.flatnonzero(excludes_zero.to_numpy()) + 0.5
            ax.scatter(np.full(len(y), 0.5), y, s=14, c="black", edgecolors="white",
                       linewidths=0.5, marker="o",
                       label="95% interval excludes zero")
            ax.set_title(family)
            ax.set_xlabel("")
            ax.set_xticks([])
            ax.set_ylabel("Preprocessing recipe" if col == 0 else "")
            ax.tick_params(axis="y", rotation=0)
        scalar = ScalarMappable(norm=Normalize(vmin=-limit, vmax=limit), cmap=cmap)
        colorbar = fig.colorbar(scalar, ax=axes, location="right", shrink=0.8, pad=0.02)
        colorbar.set_label("Benefit change per +10 proxy dB")
        fig.suptitle(f"{TASK_LABEL[task]}: preprocessing sensitivity to spectral quality\n"
                     "within-domain slope; dot: bootstrap interval excludes zero; exploratory, "
                     "not multiplicity-adjusted")
        _save(fig, out_dir / f"spectral_quality_effects_{task}.png")


def draw_cd_diagram(avg: pd.Series, cd: float, title: str | None, path: Path,
                    labels: dict[str, str] | None = None, n_blocks: int | None = None,
                    highlight: str | None = "none", width: float | None = None,
                    rank_values: bool = True) -> None:
    """Render one Demsar critical-difference diagram.

    ``avg``: mean rank per recipe (any order; sorted here). Recipes joined by a heavy bar are
    within ``cd`` of each other, i.e. not significantly different under Nemenyi. ``labels`` maps
    recipe keys to axis labels (default: the recipe key itself); ``title=None`` draws no title
    (the paper's captions carry it); ``n_blocks`` is printed as "N = ..." next to the CD; the
    ``highlight`` recipe (default the baseline ``none``) gets a bold label and a black, heavier
    line, and the clique bars that contain it are drawn light gray, so the solid bars mark groups
    that differ significantly from it. Shared by ``plot_cd_diagram``
    (Pipeline A) and ``plot_prep_effects_kfold.py`` (Study 1, Pipeline B).
    ``width`` (inches): the saved figure, labels included, fits this width (the axis takes what the
    measured labels leave); without it the axis is ~2.6 in and the labels extend outside it.
    ``rank_values``: print the mean rank after each label.
    """
    labels = labels or {}
    avg = avg.sort_values()
    k = len(avg)
    # Axis spans only the observed rank range (+pad), not 1..k -- 21 tightly bunched
    # recipes are unreadable stretched over the full scale.
    lo = np.floor(avg.min() - 0.5)
    hi = np.ceil(avg.max() + 0.5)
    # Demsar's layout: the better-ranked half of the recipes is labelled on the left, the rest on
    # the right (split by count, not at the middle of the axis, so both columns are equally long).
    names = list(avg.index)
    n_left = (k + 1) // 2
    left, right = names[:n_left], names[n_left:][::-1]
    n_rows = max(len(left), len(right))

    # The y axis is in inches, so the label rows and the header above the rank axis keep their
    # printed size whatever the number of recipes and cliques. The axis is ~2.6 in wide; the
    # recipe labels extend outside it and bbox_inches="tight" keeps them, so the saved figure is
    # ~5 in wide and is included at its natural size (7 pt text).
    pt = 1 / 72
    row_h = 0.125  # 7 pt labels with about 2 pt between them 
    cliques = _cd_cliques(avg, cd)
    y_clique0 = 14 * pt  # above the rank numbers
    bar_gap = 3.5 * pt
    y_cd = y_clique0 + len(cliques) * bar_gap + 6 * pt
    y_top = y_cd + 12 * pt
    y_bot = -(n_rows + 0.6) * row_h
    fig_w = width or plot_style.COLUMN_WIDTH
    fig = plt.figure(figsize=(fig_w, y_top - y_bot))
    ax = fig.add_axes((0.12, 0.0, 0.76, 1.0))
    gap_in = 0.06  # label to limb end
    label_texts = {"L": [], "R": []}
    ax.set_xlim(lo, hi)
    ax.set_ylim(y_bot, y_top)
    ax.axis("off")
    ax.plot([lo, hi], [0, 0], color="black", lw=1.0)
    for x in range(int(lo), int(hi) + 1):
        ax.plot([x, x], [0, 3 * pt], color="black", lw=0.8)
        ax.text(x, 4 * pt, str(x), ha="center", va="bottom", fontsize=7)

    def _limb(name, row, side):
        r = avg[name]
        y = -(row + 1.0) * row_h
        anchor = lo if side == "L" else hi
        hl = name == highlight
        line = {"color": "black", "lw": 1.4} if hl else {"color": "0.45", "lw": 0.7}
        ax.plot([r, r], [0, y], **line)
        ax.plot([r, anchor], [y, y], **line)
        label = labels.get(name, name) + (f"  ({r:.2f})" if rank_values else "")
        if width is None:
            ax.text(anchor + (-0.06 if side == "L" else 0.06) * (hi - lo), y, label,
                    ha="right" if side == "L" else "left", va="center", fontsize=7,
                    fontweight="bold" if hl else "normal")
            return
        shift = ScaledTranslation(-gap_in if side == "L" else gap_in, 0, fig.dpi_scale_trans)
        label_texts[side].append(ax.text(anchor, y, label, transform=ax.transData + shift,
                                         ha="right" if side == "L" else "left", va="center",
                                         fontsize=7, fontweight="bold" if hl else "normal"))
    for row, name in enumerate(left):
        _limb(name, row, "L")
    for row, name in enumerate(right):
        _limb(name, row, "R")

    i_hl = names.index(highlight) if highlight in names else None
    for depth, (i, j) in enumerate(cliques):
        yb = y_clique0 + depth * bar_gap
        with_hl = i_hl is not None and i <= i_hl <= j
        ax.plot([avg.iloc[i] - 0.04 * (hi - lo) / k, avg.iloc[j] + 0.04 * (hi - lo) / k],
                [yb, yb], color=plot_style.NEUTRAL if with_hl else plot_style.OKABE_ITO[5], lw=2.0,
                solid_capstyle="round")

    cd_draw = min(cd, hi - lo - 0.6)  # a CD wider than the axis is drawn clipped, labelled exact
    ax.plot([lo + 0.3, lo + 0.3 + cd_draw], [y_cd, y_cd], color="black", lw=1.5)
    for xe in (lo + 0.3, lo + 0.3 + cd_draw):
        ax.plot([xe, xe], [y_cd - 2 * pt, y_cd + 2 * pt], color="black", lw=0.8)
    cd_label = f"CD = {cd:.2f}" + (f", N = {n_blocks:,}" if n_blocks is not None else "")
    ax.text(lo + 0.3 + cd_draw + 0.1, y_cd, cd_label, ha="left", va="center",
            fontsize=7)
    if title:
        ax.set_title(title, fontsize=7.5)
    if width is not None:  # axis = what the measured labels leave of the width
        rend = fig.canvas.get_renderer()
        wl, wr = (max(t.get_window_extent(rend).width for t in label_texts[s]) / fig.dpi + gap_in
                  for s in ("L", "R"))
        assert wl + wr < 0.8 * width, f"labels ({wl + wr:.2f} in) leave no room for the axis in {width} in"
        ax.set_position((wl / width, 0.0, 1.0 - (wl + wr) / width, 1.0))
    _save(fig, path, bbox_inches="tight")


def plot_cd_diagram(cells: pd.DataFrame, out_dir: Path) -> None:
    """Demsar critical-difference diagram of preprocessing-recipe ranks, one per task type.

    Blocks are (model, target) cells with all recipes present; per-block values are the
    within-model ranks from ``analyze_prep_effects.py``. Friedman tests whether recipes
    differ at all; recipes joined by a heavy bar are *not* significantly different under
    the Nemenyi post-hoc at alpha = 0.05. Split by task type -- never pooled (docs/studies.md, Analysis conventions).
    """
    for task in TASK_ORDER:
        sub = cells[cells["task_type"] == task]
        if sub.empty:
            continue
        mat = sub.pivot_table(index=["model", "key"], columns="recipe",
                              values="within_rank").dropna(axis=0, how="any")
        n, k = mat.shape
        if n < 10 or k < 3:
            print(f"plot_cd_diagram[{task}]: {n} complete blocks x {k} recipes -- skipping.")
            (out_dir / f"cd_diagram_{task}.png").unlink(missing_ok=True)
            continue
        ranks = mat.rank(axis=1, method="average")
        avg = ranks.mean(axis=0).sort_values()
        _, p = friedmanchisquare(*[ranks[c].to_numpy() for c in ranks.columns])
        cd = _nemenyi_cd(k, n)
        missing = sorted(set(avg.index) - set(DISPLAY_NAMES))
        if missing:
            raise ValueError(f"Missing preprocessing display names: {missing}")
        draw_cd_diagram(
            avg, cd,
            f"{TASK_LABEL[task]}: preprocessing-recipe ranks over {n} (model, target) cells\n"
            f"lower rank = better; Friedman p "
            f"{'< 0.001' if p < 1e-3 else f'= {p:.3f}'}; heavy bar = not significantly "
            f"different (Nemenyi, 5% level)",  # not alpha: reserved for the AsLS asymmetry
            out_dir / f"cd_diagram_{task}.png", labels=DISPLAY_NAMES)


def main() -> None:
    global _MARK_PRELIMINARY
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", default=str(REPO_ROOT / "results"))
    ap.add_argument("--run-prefix", default="pilot_prep_")
    ap.add_argument("--mark-preliminary", action="store_true",
                     help="Stamp a diagonal watermark on every figure -- use whenever the "
                          "underlying data is pilot-only or an incomplete full-grid run.")
    args = ap.parse_args()
    _MARK_PRELIMINARY = args.mark_preliminary

    analysis_dir = Path(args.results_root) / "analysis"
    out_dir = analysis_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    within = _load(analysis_dir, "within_model_summary.csv")
    tiers = _load(analysis_dir, "oracle_vs_used.csv")
    global_summary = _load(analysis_dir, "global_summary.csv")
    quality_effects = _load(analysis_dir, "spectral_quality_effects.csv")
    cell_ranks = _load(analysis_dir, "within_cell_ranks.csv")

    plot_win_rate_by_recipe(within, out_dir)
    plot_within_rank_heatmap(within, out_dir)
    plot_aggregation_robustness(within, out_dir)
    plot_oracle_vs_used(tiers, out_dir)
    plot_cd_diagram(cell_ranks, out_dir)
    plot_spectral_quality_effects(quality_effects, out_dir)

    elo_path = analysis_dir / "recipe_elo.csv"
    if elo_path.is_file():
        plot_recipe_elo(pd.read_csv(elo_path), out_dir)
    else:
        print(f"Skipping recipe_elo.png: {elo_path} not found "
              "(run scripts/analyze_recipe_significance.py first).")

    timing_path = analysis_dir / "timing_summary.csv"
    if timing_path.is_file():
        plot_speed_vs_score(global_summary, pd.read_csv(timing_path), out_dir)
    else:
        print(f"Skipping speed_vs_score.png: {timing_path} not found "
              "(run scripts/collect_timing.py first).")

    print(f"Written figures to {out_dir}")


if __name__ == "__main__":
    main()
