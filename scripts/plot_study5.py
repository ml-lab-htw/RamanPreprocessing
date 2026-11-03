#!/usr/bin/env python
"""Study 5 / 3b / 4b / 4c figures, from ``scripts/analyze_study5_kfold.py``'s CSVs.

Written to ``<analysis-dir>/figures/``:

  family_heatmap_{rmse,log_loss}.png  family x recipe mean normalised benefit over `none` (equal
                                      weight per dataset). Cell marks: + consistent-helps,
                                      - consistent-hurts, blank inconsistent, "d" descriptive
                                      (two datasets), "s" single dataset. Rows carry the
                                      dataset count.
  sugar_snr_contrast.png              3b: per recipe, benefit over `none` on high and low SNR
                                      Sugar (mean over models and targets).
  sugar_region_by_recipe.png          4b: region benefit (400-1800 minus global) per base recipe,
                                      one panel per SNR arm, per-model points by family.
  sugar_region_by_model.png           4b: region benefit per model, mean over recipes and targets.
  sugar_region_scatter.png            4b: normalised score, global vs 400-1800, per cell.
  lange_msc_region.png                4c: restricted minus full MSC fitting region per target,
                                      per-model points, for plain MSC and bc_sg_msc.

Usage
-----
    python scripts/plot_study5.py --config configs/dataset_specific_ablation/manifest.json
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
import seaborn as sns  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
import plot_style  # noqa: E402

REPO_ROOT = SCRIPTS_DIR.parent
RECIPE_NAMES = json.loads((REPO_ROOT / "configs" / "preprocessing_display_names.json").read_text())
MODEL_NAMES = {k: v for k, v in json.loads(
    (REPO_ROOT / "configs" / "model_display_names.json").read_text()).items() if not k.startswith("_")}
METRIC_LABEL = {"rmse": "Regression (RMSE)", "log_loss": "Multiclass classification (log loss)",
                "balanced_accuracy": "Classification (balanced accuracy)"}
VERDICT_MARK = {"consistent-helps": "+", "consistent-hurts": "−", "inconsistent": ""}
DIVERGING = LinearSegmentedColormap.from_list(
    "okabe_ito_div", [plot_style.OKABE_ITO[5], "#FFFFFF", plot_style.OKABE_ITO[4]])


def _rname(recipe: str) -> str:
    return RECIPE_NAMES.get(recipe, recipe)


def _mname(model: str) -> str:
    return MODEL_NAMES.get(model, model)


def _load(analysis_dir: Path, name: str) -> pd.DataFrame:
    path = analysis_dir / name
    if not path.is_file():
        raise SystemExit(f"{path} not found -- run scripts/analyze_study5_kfold.py first.")
    return pd.read_csv(path)


def _save(fig, path: Path) -> None:
    fig.savefig(path, dpi=plot_style.DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def _family_legend(fig, families) -> None:
    present = [f for f in plot_style.FAMILY_ORDER if f in set(families)]
    handles = [Line2D([], [], marker="o", linestyle="", color=plot_style.FAMILY_COLORS[f], label=f)
               for f in present]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, -0.04), fontsize=8)


def _mark(verdict: str) -> str:
    if verdict.startswith("descriptive"):
        return "d"
    if verdict.startswith("not-applicable"):
        return "s"
    return VERDICT_MARK.get(verdict, "")


def plot_family_heatmaps(consistency: pd.DataFrame, out_dir: Path) -> None:
    for metric, df in consistency.groupby("metric"):
        pivot = df.pivot(index="family", columns="recipe", values="mean_benefit_vs_none")
        marks = df.pivot(index="family", columns="recipe", values="verdict").map(_mark)
        n_ds = df.groupby("family")["n_datasets"].max()
        pivot = pivot[pivot.mean().sort_values(ascending=False).index]
        pivot = pivot.loc[n_ds.reindex(pivot.index).sort_values(ascending=False).index]
        marks = marks.loc[pivot.index, pivot.columns]
        annot = pivot.round(2).astype(str).where(pivot.notna(), "") + marks.map(lambda m: f"\n{m}" if m else "")
        lim = float(np.nanmax(np.abs(pivot.to_numpy()))) or 1.0
        fig, ax = plt.subplots(figsize=(0.55 * pivot.shape[1] + 3.0, 0.5 * pivot.shape[0] + 2.0),
                               layout="constrained")
        sns.heatmap(pivot, annot=annot, fmt="", annot_kws={"fontsize": 6}, cmap=DIVERGING,
                    vmin=-lim, vmax=lim, linewidths=0.3, linecolor="0.9", ax=ax,
                    cbar_kws={"label": "Mean normalised benefit over none", "shrink": 0.8})
        ax.set_xticks(np.arange(pivot.shape[1]) + 0.5, [_rname(r) for r in pivot.columns],
                      rotation=90, fontsize=8)
        ax.set_yticks(np.arange(pivot.shape[0]) + 0.5,
                      [f"{f.replace('_', ' ')} (n={int(n_ds[f])})" for f in pivot.index], rotation=0, fontsize=8)
        ax.set_xlabel("Recipe")
        ax.set_ylabel(f"Family, {METRIC_LABEL.get(metric, metric)}")
        _save(fig, out_dir / f"family_heatmap_{metric}.png")


def plot_sugar_snr(contrast: pd.DataFrame, out_dir: Path) -> None:
    df = contrast.sort_values("mean_delta_low_minus_high", ascending=False)
    x = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    ax.bar(x - 0.2, df["mean_benefit_high"], width=0.4, color=plot_style.OKABE_ITO[4], label="High SNR (5 s)")
    ax.bar(x + 0.2, df["mean_benefit_low"], width=0.4, color=plot_style.OKABE_ITO[0], label="Low SNR (0.5 s)")
    ax.axhline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_xticks(x, [_rname(r) for r in df["recipe"]], rotation=90, fontsize=8)
    ax.set_ylabel("Normalised benefit over none")
    ax.legend(fontsize=8, frameon=False)
    _save(fig, out_dir / "sugar_snr_contrast.png")


def plot_sugar_region(cells: pd.DataFrame, out_dir: Path) -> None:
    arms = [a for a in ("high_snr", "low_snr") if a in set(cells["snr_arm"])]
    order = (cells.groupby("base_recipe")["region_benefit"].mean().sort_values(ascending=False).index)
    fig, axes = plt.subplots(len(arms), 1, figsize=(12, 3.6 * len(arms)), sharex=True, squeeze=False)
    for ax, arm in zip(axes[:, 0], arms):
        sub = cells[cells["snr_arm"].eq(arm)]
        per_model = sub.groupby(["base_recipe", "model", "model_family"])["region_benefit"].mean().reset_index()
        for i, recipe in enumerate(order):
            pts = per_model[per_model["base_recipe"].eq(recipe)]
            jitter = np.linspace(-0.25, 0.25, len(pts)) if len(pts) > 1 else [0.0]
            ax.scatter(i + np.asarray(jitter), pts["region_benefit"], s=14,
                       c=[plot_style.FAMILY_COLORS[f] for f in pts["model_family"]], zorder=3)
            ax.hlines(pts["region_benefit"].mean(), i - 0.35, i + 0.35, color="black", linewidth=1.2)
        ax.axhline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
        ax.set_ylabel(f"{arm.replace('_snr', '').capitalize()} SNR\n400–1800 minus global")
    axes[-1, 0].set_xticks(np.arange(len(order)), [_rname(r) for r in order], rotation=90, fontsize=8)
    _family_legend(fig, cells["model_family"])
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _save(fig, out_dir / "sugar_region_by_recipe.png")

    per_model = cells.groupby(["snr_arm", "model", "model_family"])["region_benefit"].mean().reset_index()
    models = per_model.groupby("model")["region_benefit"].mean().sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for j, arm in enumerate(arms):
        sub = per_model[per_model["snr_arm"].eq(arm)].set_index("model").reindex(models)
        ax.bar(np.arange(len(models)) + (j - 0.5) * 0.4, sub["region_benefit"], width=0.4,
               color=plot_style.OKABE_ITO[4 if arm == "high_snr" else 0],
               label=f"{arm.replace('_snr', '').capitalize()} SNR")
    ax.axhline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_xticks(np.arange(len(models)), [_mname(m) for m in models], rotation=45, ha="right")
    ax.set_ylabel("Region benefit (400–1800 minus global)")
    ax.legend(fontsize=8, frameon=False)
    _save(fig, out_dir / "sugar_region_by_model.png")

    fig, ax = plt.subplots(figsize=(6, 6), layout="constrained")
    for family, sub in cells.groupby("model_family"):
        ax.scatter(sub["norm_score_global"], sub["norm_score_400_1800"], s=8, alpha=0.6,
                   color=plot_style.FAMILY_COLORS[family], label=family)
    ax.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_xlabel("Normalised score, global input")
    ax.set_ylabel("Normalised score, 400–1800 cm$^{-1}$ input")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    _save(fig, out_dir / "sugar_region_scatter.png")


def plot_lange(cells: pd.DataFrame, names: list[str], out_dir: Path) -> None:
    contrasts = [("msc_1500_2000_vs_full", "MSC"), ("bc_sg_msc_1500_2000_vs_full", "BC + SG + MSC")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, squeeze=False)
    for ax, (col, title) in zip(axes[0], contrasts):
        targets = sorted(cells["target_idx"].unique())
        for i, t in enumerate(targets):
            pts = cells[cells["target_idx"].eq(t)]
            jitter = np.linspace(-0.25, 0.25, len(pts)) if len(pts) > 1 else [0.0]
            ax.scatter(i + np.asarray(jitter), pts[f"delta_{col}"], s=14,
                       c=[plot_style.FAMILY_COLORS[f] for f in pts["model_family"]], zorder=3)
            ax.hlines(pts[f"delta_{col}"].mean(), i - 0.35, i + 0.35, color="black", linewidth=1.2)
        ax.axhline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
        ax.set_xticks(np.arange(len(targets)),
                      [names[int(t)] if int(t) < len(names) else str(t) for t in targets],
                      rotation=45, ha="right", fontsize=8)
        ax.set_title(title)
    axes[0, 0].set_ylabel("Normalised score, 1500–2000 fit minus full fit")
    _family_legend(fig, cells["model_family"])
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    _save(fig, out_dir / "lange_msc_region.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "dataset_specific_ablation" / "manifest.json"))
    ap.add_argument("--analysis-dir", default=str(REPO_ROOT / "results" / "region_and_family_checks" / "analysis"))
    args = ap.parse_args()
    plot_style.apply()
    analysis_dir = Path(args.analysis_dir)
    out_dir = analysis_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((REPO_ROOT / "configs" / "dataset_metadata.json").read_text())

    plot_family_heatmaps(_load(analysis_dir, "family_consistency.csv"), out_dir)
    plot_sugar_snr(_load(analysis_dir, "sugar_snr_contrast.csv"), out_dir)
    plot_sugar_region(_load(analysis_dir, "sugar_region_cells.csv"), out_dir)
    plot_lange(_load(analysis_dir, "lange_msc_cells.csv"),
               metadata.get("bioprocess_substrates", {}).get("target_names", []), out_dir)


if __name__ == "__main__":
    main()
