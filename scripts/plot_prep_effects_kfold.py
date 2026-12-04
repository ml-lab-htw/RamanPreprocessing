#!/usr/bin/env python
r"""Study 1 (Pipeline B, k-fold) significance figures: critical-difference diagrams and recipe Elo.

Reads the CSVs written by ``scripts/analyze_prep_effects_kfold.py`` (run that first) and renders,
under ``<analysis-dir>/figures/``:

  cd_diagram_{regression,classification}.pdf
        Demsar critical-difference diagram per stratum, primary blocking (one block per
        (model, target)); drawn with ``plot_prep_effects.draw_cd_diagram`` so Pipeline A and B
        share one renderer, and the CD comes from ``cd_friedman_nemenyi.csv`` (the same
        ``analyze_prep_effects._nemenyi_cd`` that the tables use). The paper's
        ``fig:cd_classification`` is the multiclass diagram.
  cd_diagram_{stratum}_{model_dataset,dataset}.pdf
        Same for the two robustness blockings (fewer, less dependent blocks -> wider CD).
  recipe_elo.pdf
        Bradley-Terry Elo per recipe, one panel per stratum, `none` = 1000, dataset-clustered
        bootstrap 95% CI whiskers (``recipe_elo.csv``, primary blocking).
  win_rate_by_recipe.pdf
        Win rate vs `none` per recipe, target level pooled over models, one panel per stratum,
        dataset-clustered bootstrap 95% CIs (``recipe_summary.csv``).
  aggregation_robustness.pdf
        Mean within-model normalised score per recipe at target / dataset / domain level, one
        panel per stratum, CIs (``recipe_summary.csv``).
  within_norm_heatmap_{regression,classification}.pdf
        Model x recipe mean within-model normalised score (``within_model_summary.csv``). The
        paper includes the regression and multiclass files as
        ``within_rank_heatmap_{regression,classification}.pdf`` (legacy file names).
  oracle_vs_used.pdf
        Global normalised score of the used (none) / fixed-best / oracle tiers per model, one
        panel per stratum, CIs (``oracle_vs_used.csv``).
  speed_vs_score.pdf (+ speed_vs_score_points.csv)
        Median ``time_train_s`` per fit (``cell_scores.csv``) vs mean global normalised score,
        one point per (model, stratum).

Strata are never pooled. Recipes are labelled by their key (as in the paper text); models by
the paper's display names (``configs/model_display_names.json``, matching the paper's tables).
The binary stratum (3 datasets) is drawn without bootstrap whiskers in every figure that carries
them (paper policy: three datasets cannot support an interval); its points/bars stay.
CD-diagram titles say "5% level", not "alpha = 0.05" (alpha is the AsLS asymmetry in the paper).

Usage
-----
    python scripts/plot_prep_effects_kfold.py
    python scripts/plot_prep_effects_kfold.py --analysis-dir results/main_grid/analysis
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
import plot_prep_effects as ppe  # noqa: E402  -- shared CD renderer, applies plot_style
import plot_style  # noqa: E402

REPO_ROOT = SCRIPTS_DIR.parent
STRATA = ["regression", "classification"]
STRATUM_LABEL = {"regression": "Regression (RMSE)",
                 "classification": "Classification (BA)"}
BLOCK_LABEL = {"model_target": "(model, target) blocks",
               "model_dataset": "(model, dataset) blocks",
               "model_family": "(model, dataset family) blocks",
               "dataset": "dataset blocks (ranks averaged over models and targets)",
               "family": "dataset-family blocks (ranks averaged over models and targets)"}
# (model, dataset family): (model, target) blocks share spectra across
# the targets of one dataset and across the datasets of one family, so their Nemenyi test overstates
# the evidence; the old primary diagram is still written as cd_diagram_<task>_model_target.pdf.
PRIMARY_BLOCKING = "model_family"
# Strata drawn without bootstrap whiskers: too few datasets for a dataset-clustered interval.
NO_CI_STRATA: set = set()
MODEL_NAMES = {k: v for k, v in json.loads(
    (REPO_ROOT / "configs" / "model_display_names.json").read_text()).items() if not k.startswith("_")}


def _mname(model: str) -> str:
    return MODEL_NAMES.get(model, model)
_save = ppe._save  # honours ppe._MARK_PRELIMINARY, set in main()


def _load(analysis_dir: Path, name: str) -> pd.DataFrame:
    path = analysis_dir / name
    if not path.is_file():
        raise SystemExit(f"{path} not found -- run scripts/analyze_prep_effects_kfold.py first.")
    return pd.read_csv(path)


def plot_cd_diagrams(summary: pd.DataFrame, ranks: pd.DataFrame, out_dir: Path) -> None:
    for _, row in summary.iterrows():
        task, blocking = row["task_type"], row["blocking"]
        if blocking == "model_dataset" and row["n_targets"] == row["n_datasets"]:
            continue  # one target per dataset: identical to the primary diagram
        avg =(ranks[(ranks["task_type"] == task) & (ranks["blocking"] == blocking)]
               .set_index("recipe")["avg_rank"])
        # No title: block count, rank direction and the meaning of the bars are in the paper's
        # captions (saves ~0.4 in per diagram). One column of the main article:
        # the mean ranks are read off the axis, as their values in the labels would leave the
        # axis ~1.4 in.
        suffix = "" if blocking == PRIMARY_BLOCKING else f"_{blocking}"
        ppe.draw_cd_diagram(avg, float(row["cd"]), None, out_dir / f"cd_diagram_{task}{suffix}.pdf",
                            n_blocks=int(row["n_blocks"]), width=plot_style.COLUMN_WIDTH,
                            rank_values=False)


def plot_recipe_elo(elo: pd.DataFrame, out_dir: Path) -> None:
    elo = elo[elo["blocking"] == "model_target"]  # Elo is computed on (model, target) blocks only; CD uses PRIMARY_BLOCKING
    tasks = [t for t in STRATA if t in set(elo["task_type"])]
    ci = elo[~elo["task_type"].isin(NO_CI_STRATA)]
    lo = min(ci["elo_ci_low"].fillna(ci["elo"]).min(), elo["elo"].min()) - 30
    hi = max(ci["elo_ci_high"].fillna(ci["elo"]).max(), elo["elo"].max()) + 30
    fig, axes = plt.subplots(1, len(tasks), figsize=(plot_style.TEXT_WIDTH, 3.7),
                             layout="constrained")
    for ax, task in zip(np.atleast_1d(axes), tasks):
        sub = elo[elo["task_type"] == task].sort_values("elo", ascending=True)
        xerr = (None if task in NO_CI_STRATA
                else np.vstack([sub["elo"] - sub["elo_ci_low"], sub["elo_ci_high"] - sub["elo"]]))
        colors = [plot_style.OKABE_ITO[5] if r == "none" else plot_style.OKABE_ITO[4]
                  for r in sub["recipe"]]
        ax.barh(sub["recipe"], sub["elo"] - lo, left=lo, xerr=xerr, color=colors,
                ecolor="0.35", capsize=2)
        ax.axvline(1000, color="black", linestyle="--", linewidth=1)
        n_ds = int(sub["n_datasets"].iloc[0])
        ax.set_title(f"{PANEL_LABEL[task]}\n({n_ds} datasets"
                     + (", low power" if n_ds < 5 else "") + ")")
        ax.set_xlabel("Elo (Bradley-Terry,\nnone = 1000)")
        ax.set_xlim(lo, hi)
    ppe._save(fig, out_dir / "recipe_elo.pdf")


# --- Study 1 headline figures on the normalised score --------------------
# Replace the Pipeline-A renderers in plot_prep_effects.py for the paper's Study 1 figures.
# Headline metric is the RamanBench-style normalised score (best = 1, median = 0); ranks are
# secondary. No suptitles: the paper captions carry the description.

PANEL_LABEL = {"regression": "Regression", "classification": "Classification"}
AGG_LEVELS = ["target", "dataset", "domain"]
AGG_COLORS = plot_style.LEVEL_COLORS
TIER_STYLE = {  # column prefix -> (legend label, colour, marker)
    "used": ("Used (none)", plot_style.OKABE_ITO[5], "o"),
    "fixed_best": ("Fixed-best recipe", plot_style.OKABE_ITO[4], "s"),
    "oracle": ("Oracle (per target)", plot_style.RULE_COLORS["oracle"], "D"),
}


def _tasks(frame: pd.DataFrame, strata: list[str]) -> list[str]:
    return [t for t in strata if t in set(frame["task_type"])]


def _model_order(families: pd.Series) -> list[str]:
    """Models grouped by family in plot_style.FAMILY_ORDER, alphabetical within a family."""
    rank = {f: i for i, f in enumerate(plot_style.FAMILY_ORDER)}
    return sorted(families.index, key=lambda m: (rank.get(families[m], 99), m))


def _err(sub: pd.DataFrame, col: str, task: str | None = None) -> np.ndarray | None:
    if task in NO_CI_STRATA:
        return None  # 3 binary datasets: no interval drawn (paper policy)
    lo = (sub[col] - sub[f"{col}_ci_low"]).clip(lower=0)
    hi = (sub[f"{col}_ci_high"] - sub[col]).clip(lower=0)
    return np.vstack([lo.fillna(0), hi.fillna(0)])


def plot_win_rate(recipes: pd.DataFrame, out_dir: Path, strata: list[str]) -> None:
    """Win rate vs `none` per recipe (target level, pooled over models), one panel per stratum,
    dataset-clustered bootstrap 95% CI whiskers from recipe_summary.csv."""
    df = recipes[(recipes["agg_level"] == "target") & (recipes["recipe"] != "none")]
    tasks = _tasks(df, strata)
    fig, axes = plt.subplots(1, len(tasks), figsize=(plot_style.TEXT_WIDTH, 3.6),
                             layout="constrained")
    for ax, task in zip(np.atleast_1d(axes), tasks):
        sub = df[df["task_type"] == task].sort_values("win_rate", ascending=True)
        ax.barh(sub["recipe"], sub["win_rate"], xerr=_err(sub, "win_rate", task),
                color=plot_style.OKABE_ITO[4], ecolor="0.35", capsize=2)
        ax.axvline(0.5, color="black", linestyle="--", linewidth=1)
        ax.set_xlim(0, 1)
        n_t = int(sub["n_units"].iloc[0])
        ax.set_title(f"{PANEL_LABEL[task]}\nN = {n_t}")
        ax.set_xlabel("Win rate vs none")
    _save(fig, out_dir / "win_rate_by_recipe.pdf")


def plot_aggregation_robustness(recipes: pd.DataFrame, out_dir: Path, strata: list[str]) -> None:
    """Mean within-model normalised score per recipe at target / dataset / domain aggregation,
    one panel per stratum (recipes ordered by the target-level score), CI whiskers."""
    tasks = _tasks(recipes, strata)
    fig, axes = plt.subplots(1, len(tasks), figsize=(plot_style.TEXT_WIDTH, 6.3),
                             layout="constrained")
    offsets = {"target": -0.25, "dataset": 0.0, "domain": 0.25}
    for ax, task in zip(np.atleast_1d(axes), tasks):
        sub = recipes[recipes["task_type"] == task]
        order = (sub[sub["agg_level"] == "target"].sort_values("within_norm_score")["recipe"].tolist())
        ypos = {r: i for i, r in enumerate(order)}
        n_units = []
        for level in AGG_LEVELS:
            lv = sub[sub["agg_level"] == level].set_index("recipe").reindex(order).reset_index()
            if lv["within_norm_score"].isna().all():
                continue
            n_u = int(lv["n_units"].dropna().iloc[0])
            n_units.append(str(n_u))
            ax.errorbar(lv["within_norm_score"], [ypos[r] + offsets[level] for r in lv["recipe"]],
                        xerr=_err(lv, "within_norm_score", task), fmt="o", ms=2.8, lw=0.8, capsize=1.2,
                        color=AGG_COLORS[level], label=level)
        ax.set_yticks(range(len(order)), order)
        ax.set_ylim(-0.6, len(order) - 0.4)
        ax.set_xlim(left=0)
        ax.set_title(f"{PANEL_LABEL[task]}\n(n = {' / '.join(n_units)})")
        ax.set_xlabel("Mean within-model\nnormalised score")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="Aggregation level (n = targets / datasets / domains)",
               loc="outside lower center", ncols=3)
    _save(fig, out_dir / "aggregation_robustness.pdf")


def plot_within_norm_heatmaps(within: pd.DataFrame, families: pd.Series, out_dir: Path,
                              strata: list[str]) -> None:
    """Model x recipe mean within-model normalised score (target level), one file per stratum.
    Recipes ordered by their mean over models (best left); models grouped by family."""
    df = within[within["agg_level"] == "target"]
    cmap = plot_style.SEQUENTIAL
    for task in _tasks(df, strata):
        pivot = df[df["task_type"] == task].pivot(index="model", columns="recipe",
                                                  values="within_norm_score")
        pivot = pivot[pivot.mean().sort_values(ascending=False).index]
        pivot = pivot.loc[_model_order(families.reindex(pivot.index))]
        fig, ax = plt.subplots(figsize=(plot_style.TEXT_WIDTH, 0.19 * pivot.shape[0] + 1.1),
                               layout="constrained")
        sns.heatmap(pivot, annot=True, fmt=".2f", annot_kws={"fontsize": 5.5}, cmap=cmap,
                    vmin=0, vmax=1, linewidths=0.3, linecolor="0.9", ax=ax,
                    cbar_kws={"label": "within-model normalised score", "shrink": 0.8})
        ax.set_yticks(np.arange(len(pivot.index)) + 0.5, [_mname(m) for m in pivot.index],
                      rotation=0)
        for lbl, model in zip(ax.get_yticklabels(), pivot.index):
            lbl.set_color(plot_style.FAMILY_COLORS.get(families.get(model), "black"))
        ax.set_xlabel("")
        ax.set_ylabel("")
        _save(fig, out_dir / f"within_norm_heatmap_{task}.pdf")


def plot_oracle_vs_used(tiers: pd.DataFrame, families: pd.Series, out_dir: Path,
                        strata: list[str]) -> None:
    """Global normalised score of the used (none), fixed-best and oracle tiers per model, one
    panel per stratum, dataset-clustered bootstrap 95% CI whiskers (oracle_vs_used.csv)."""
    tasks = _tasks(tiers, strata)
    fig, axes = plt.subplots(1, len(tasks), figsize=(plot_style.TEXT_WIDTH, 3.6), sharex=True,
                             layout="constrained")
    offsets = {"used": 0.22, "fixed_best": 0.0, "oracle": -0.22}
    for ax, task in zip(np.atleast_1d(axes), tasks):
        sub = tiers[tiers["task_type"] == task].set_index("model")
        order = _model_order(families.reindex(sub.index))[::-1]  # first family on top
        sub = sub.loc[order].reset_index()
        y = np.arange(len(sub))
        ax.hlines(y, sub["used_global_norm"], sub["oracle_global_norm"], color="0.8", lw=1, zorder=1)
        for tier, (label, color, marker) in TIER_STYLE.items():
            col = f"{tier}_global_norm"
            ax.errorbar(sub[col], y + offsets[tier], xerr=_err(sub, col, task), fmt=marker, ms=3,
                        color=color, ecolor=color, elinewidth=0.8, capsize=1.5, label=label, zorder=2)
        ax.set_yticks(y, [_mname(m) for m in sub["model"]])
        for lbl, model in zip(ax.get_yticklabels(), sub["model"]):
            lbl.set_color(plot_style.FAMILY_COLORS.get(families.get(model), "black"))
        ax.set_xlim(-0.02, 1.03)
        ax.set_title(f"{PANEL_LABEL[task]}\n({int(sub['n_targets'].max())} targets)")
        ax.set_xlabel("Global normalised score")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3)
    _save(fig, out_dir / "oracle_vs_used.pdf")


def _with_extra_cells(cells: pd.DataFrame, extra_paths: list[Path]) -> pd.DataFrame:
    """Append per-fold rows extracted on another cluster (analyze_prep_effects_kfold.py's
    --extra-cell-scores), which the local cell_scores.csv
    cache does not contain. Model and task come from the result directory prefix / task name,
    mapped through the prefixes seen in the local cache."""
    if not extra_paths:
        return cells
    prefix = lambda s: s.str.split("/").str[0].str.split("__recipe_").str[0]  # noqa: E731
    to_model = (cells.assign(prefix=prefix(cells["rel_path"])).groupby("prefix")["model"].first())
    extra = pd.concat([pd.read_csv(p) for p in extra_paths], ignore_index=True)
    extra = extra[~extra["rel_path"].isin(cells["rel_path"])].drop_duplicates("rel_path")
    extra["model"] = prefix(extra["rel_path"]).map(to_model)
    unmapped = extra["model"].isna().sum()
    if unmapped:
        raise ValueError(f"{unmapped} extra cell row(s) with an unknown result-directory prefix")
    print(f"speed_vs_score: + {len(extra)} per-fold rows from {', '.join(map(str, extra_paths))}")
    return pd.concat([cells, extra], ignore_index=True)


def pareto_front(pts: pd.DataFrame) -> pd.DataFrame:
    """Models not dominated in (median time, score), both lower is better; sorted by time."""
    pts = pts.sort_values(["median", "score"])
    return pts[pts["score"] < pts["score"].cummin().shift(fill_value=np.inf)]


def plot_speed_vs_score(cells: pd.DataFrame, model_gap: pd.DataFrame, families: pd.Series,
                        out_dir: Path, strata: list[str]) -> None:
    """Median time per 1,000 spectra: per cell (model, recipe, target, fold), training plus inference time
    (all bag folds, test fold) over its training plus test spectra, times 1,000 (native_effects/fit_times.csv.gz,
    read from each fit's results.pkl), vs the model's median distance to each target's best configuration over
    all its recipes and targets (native_effects/model_gap.csv ``gap_all_median_pct``: % RMSE above, pp of
    balanced accuracy below); one point per (model, stratum), one panel per stratum, colour = model family,
    better models higher; grey dotted staircase = Pareto frontier (no model is both faster and closer to the
    best)."""
    cells = cells.assign(per_1k_s=1000 * (cells["time_train_s"] + cells["time_infer_s"]) / (cells["n_train"] + cells["n_test"]))
    # the 11 failed DeepCNN/ReZeroNet gcu fits of the small-data targets are scored as the model's none fit and
    # have no fit of their own, so no time; they are left out of the timing
    gap = cells[cells["per_1k_s"].isna()]
    assert len(gap) <= 11 and set(gap["recipe"]) <= {"gcu"} and set(gap["model"]) <= {"DEEPCNN", "REZERONET"}, \
        f"cells without fit times: {gap.groupby(['model', 'recipe']).size().to_dict()}"
    cells = cells.dropna(subset=["per_1k_s"])
    timing = (cells.groupby(["model", "task_type"])["per_1k_s"]
              .agg(median="median", p25=lambda s: s.quantile(0.25), p75=lambda s: s.quantile(0.75),
                   n="size"))
    score = model_gap.set_index(["model", "task_type"])["gap_all_median_pct"].rename("score")
    df = timing.join(score, how="inner").reset_index()
    df = df[df["task_type"].isin(strata)]
    from adjustText import adjust_text
    from matplotlib.lines import Line2D
    tasks = [t for t in strata if t in set(df["task_type"])]
    fig, axes = plt.subplots(1, len(tasks), figsize=(plot_style.ESI_WIDTH, 3.3), sharex=True,
                             layout="constrained")
    ylabel = {"regression": "RMSE above best (%, ↓)",
              "classification": "BA below best (pp, ↓)"}
    for ax, task in zip(np.atleast_1d(axes), tasks):
        ax.set_xscale("log")
        texts = []
        for _, r in df[df["task_type"] == task].iterrows():
            color = plot_style.FAMILY_COLORS.get(families.get(r["model"]), "0.3")
            ax.plot(r["median"], r["score"], "o", ms=3.5, color=color, alpha=0.9, zorder=3)
            texts.append(ax.text(r["median"], r["score"], _mname(r["model"]), fontsize=5.5, color=color))
        ax.set_title(PANEL_LABEL[task])
        ax.set_xlabel("training + prediction time per 1,000 spectra (s)")
        ax.set_xlim(0.5 * df["median"].min(), 2 * df["median"].max())
        front = pareto_front(df[df["task_type"] == task])
        ax.step(front["median"], front["score"], where="post", color="0.5", ls=":", lw=0.9, zorder=1)
        sub = df[df["task_type"] == task]["score"]
        pad = 0.08 * (sub.max() - sub.min())
        ax.set_ylim(sub.max() + pad, sub.min() - pad)  # inverted: closer to the best is higher
        ax.set_ylabel(ylabel[task])
        pts = df[df["task_type"] == task]  # markers to keep labels off
        adjust_text(texts, x=pts["median"].to_numpy(), y=pts["score"].to_numpy(), ax=ax,
                    expand=(1.3, 1.6), force_text=(0.3, 0.6), force_static=(0.4, 0.8), max_move=None, iter_lim=3000,
                    arrowprops=dict(arrowstyle="-", color="0.6", lw=0.5))
    fam_handles = [Line2D([], [], color=c, marker="o", ls="", label=f)
                   for f, c in plot_style.FAMILY_COLORS.items() if f in set(families.reindex(df["model"]))]
    fig.legend(handles=fam_handles, loc="outside lower center", ncols=len(fam_handles))
    # faster (left) and closer to the best (top, inverted axis): the better corner is the top left;
    # a short straight arrow into it, labeled next to its head
    for ax in np.atleast_1d(axes):
        ax.annotate("", xy=(0.035, 0.955), xytext=(0.15, 0.81), xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.22", color="0.3", lw=1.1,
                                    shrinkA=0, shrinkB=0))
        ax.text(0.075, 0.955, "better", transform=ax.transAxes, ha="left", va="center", fontsize=6.5,
                color="0.3", style="italic")
    _save(fig, out_dir / "speed_vs_score.pdf")
    df.to_csv(out_dir / "speed_vs_score_points.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis-dir",
                    default=str(REPO_ROOT / "results" / "main_grid" / "analysis"))
    ap.add_argument("--out-dir", default=None, help="Default: <analysis-dir>/figures")
    ap.add_argument("--extra-cell-scores", nargs="*", default=[],
                    help="Per-fold CSVs for cells not in the local cell_scores.csv cache (the same "
                         "files passed to analyze_prep_effects_kfold.py --extra-cell-scores); "
                         "used for training times in speed_vs_score.pdf. Missing files are skipped.")
    ap.add_argument("--mark-preliminary", action="store_true",
                    help="Stamp a diagonal watermark on every figure.")
    args = ap.parse_args()
    ppe._MARK_PRELIMINARY = args.mark_preliminary

    analysis_dir = Path(args.analysis_dir)
    out_dir = Path(args.out_dir) if args.out_dir else analysis_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_cd_diagrams(_load(analysis_dir, "cd_friedman_nemenyi.csv"),
                     _load(analysis_dir, "cd_average_ranks.csv"), out_dir)
    plot_recipe_elo(_load(analysis_dir, "recipe_elo.csv"), out_dir)

    families = (_load(analysis_dir, "within_cell_ranks.csv")
                .groupby("model")["model_family"].first())
    recipes = _load(analysis_dir, "recipe_summary.csv")
    within = _load(analysis_dir, "within_model_summary.csv")
    plot_win_rate(recipes, out_dir, STRATA)
    plot_aggregation_robustness(recipes, out_dir, STRATA)
    plot_within_norm_heatmaps(within, families, out_dir, STRATA)
    plot_oracle_vs_used(_load(analysis_dir, "oracle_vs_used.csv"), families, out_dir, STRATA)
    extra = [Path(p) for p in args.extra_cell_scores if Path(p).is_file()]
    cells = analysis_dir / "cell_scores.csv"   # in the published tree: the fold scores next to the analysis
    cells = cells if cells.is_file() else analysis_dir.parent / "fold_scores.csv.gz"
    cells = _with_extra_cells(pd.read_csv(cells, low_memory=False), extra)
    times = pd.read_csv(analysis_dir.parent / "native_effects" / "fit_times.csv.gz",
                        usecols=["rel_path", "time_train_s", "time_infer_s", "n_train", "n_test"])
    assert set(times["rel_path"]) == set(cells["rel_path"]), "fit_times.csv.gz is not for this cell file"
    cells = cells.drop(columns=["time_train_s", "time_infer_s"]).merge(times, on="rel_path", validate="1:1")
    plot_speed_vs_score(cells, pd.read_csv(analysis_dir.parent / "native_effects" / "model_gap.csv"),
                        families, out_dir, STRATA)
    print(f"Written figures to {out_dir}")


if __name__ == "__main__":
    main()
