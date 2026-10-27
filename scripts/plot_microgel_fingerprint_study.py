from typing import Dict, List, Tuple, Optional

#!/usr/bin/env python3
"""Plot the microgel fingerprint-region study results (RamanBench-style normalised scores).

Outputs: microgel_fp_delta_by_recipe.png, microgel_fp_delta_by_model.png, microgel_fp_scatter.png

Standalone:
    python scripts/plot_microgel_fingerprint_study.py --results-dir results/analysis/microgel_fp/
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from plot_style import FAMILY_COLORS, FAMILY_ORDER, DPI, apply, placeholder_watermark

apply()

# Paper display names for model labels (same config as the Study 1 figures).
MODEL_NAMES = {k: v for k, v in json.loads(
    (REPO_ROOT / "configs" / "model_display_names.json").read_text()).items() if not k.startswith("_")}


def _family_legend(fig, families) -> None:
    """Figure-level legend for the family colours used by the per-model markers."""
    from matplotlib.lines import Line2D
    present = [f for f in FAMILY_ORDER if f in set(families)]
    handles = [Line2D([], [], marker="o", linestyle="", color=FAMILY_COLORS.get(f, "#cccccc"), label=f)
               for f in present]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, -0.02))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default=str(REPO_ROOT / "results" / "analysis" / "microgel_fp"))
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir) if args.out_dir else results_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load results
    effect_file = results_dir / "microgel_fp_effect.csv"
    if not effect_file.exists():
        print(f"ERROR: {effect_file} not found. Run analyze_microgel_fingerprint_study.py first.")
        sys.exit(1)

    df = pd.read_csv(effect_file)
    preliminary = df["model"].nunique() < 8

    # Plot 1: delta by recipe, coloured by family
    fig, ax = plt.subplots(figsize=(12, 5))
    recipe_order = df.groupby("recipe")["delta_norm"].mean().sort_values(ascending=False).index
    for recipe in recipe_order:
        recipe_data = df[df["recipe"] == recipe]
        for _, row in recipe_data.iterrows():
            color = FAMILY_COLORS.get(row["family"], "#cccccc")
            x = list(recipe_order).index(recipe)
            ax.errorbar(x, row["delta_norm"],
                       yerr=[[row["delta_norm"] - row["delta_norm_ci_lo"]], [row["delta_norm_ci_hi"] - row["delta_norm"]]],
                       fmt="o", color=color, alpha=0.6, markersize=4)
    ax.axhline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_xticks(range(len(recipe_order)))
    ax.set_xticklabels(recipe_order, rotation=45, ha="right")
    ax.set_ylabel("Fingerprint benefit\n(normalised score, fingerprint − global)")
    ax.grid(True, alpha=0.3)
    _family_legend(fig, df["family"])
    if preliminary:
        placeholder_watermark(fig, "PRELIMINARY — PLS ONLY")
    plt.tight_layout(rect=(0, 0.05, 1, 1))
    plt.savefig(out_dir / "microgel_fp_delta_by_recipe.png", dpi=DPI)
    print(f"wrote {out_dir / 'microgel_fp_delta_by_recipe.png'}")
    plt.close()

    # Plot 2: preprocessing × fingerprint interaction.  Positive values mean
    # the recipe increases the fingerprint advantage relative to no prep.
    interaction_file = results_dir / "microgel_fp_interaction.csv"
    if interaction_file.exists():
        interaction = pd.read_csv(interaction_file)
        interaction_order = interaction.groupby("recipe")["interaction_norm"].mean().sort_values(ascending=False)
        # Seed-bootstrap 95% intervals of the model-averaged interaction (2026-10-21), written by
        # analyze_microgel_fingerprint_study.py from the same seed resamples as the per-cell CIs.
        ci_file = results_dir / "microgel_fp_interaction_by_recipe.csv"
        yerr = None
        if ci_file.exists():
            ci = pd.read_csv(ci_file).set_index("recipe").reindex(interaction_order.index)
            yerr = [(interaction_order - ci["interaction_norm_ci_lo"]).clip(lower=0).to_numpy(),
                    (ci["interaction_norm_ci_hi"] - interaction_order).clip(lower=0).to_numpy()]
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.bar(range(len(interaction_order)), interaction_order.values, color="#0072B2",
               yerr=yerr, ecolor="0.35", capsize=2)
        ax.axhline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.6)
        ax.set_xticks(range(len(interaction_order)))
        ax.set_xticklabels(interaction_order.index, rotation=45, ha="right")
        ax.set_ylabel("Change in fingerprint benefit vs no\npreprocessing (normalised score)")
        if preliminary:
            placeholder_watermark(fig, "PRELIMINARY — PLS ONLY")
        plt.tight_layout()
        plt.savefig(out_dir / "microgel_fp_interaction_by_recipe.png", dpi=DPI)
        print(f"wrote {out_dir / 'microgel_fp_interaction_by_recipe.png'}")
        plt.close()

    # Plot 3: delta by model (subset of recipes for clarity)
    key_recipes = ["none", "sg", "bc", "bc_sg_snv", "all", "prep_ensemble"]
    key_recipes = [r for r in key_recipes if r in df["recipe"].unique()]
    fig, axes = plt.subplots(1, len(key_recipes), figsize=(15, 4), sharey=True)
    if len(key_recipes) == 1:
        axes = [axes]
    for ax, recipe in zip(axes, key_recipes):
        recipe_data = df[df["recipe"] == recipe].sort_values("delta_norm", ascending=False)
        for i, (_, row) in enumerate(recipe_data.iterrows()):
            color = FAMILY_COLORS.get(row["family"], "#cccccc")
            ax.errorbar(i, row["delta_norm"],
                       yerr=[[row["delta_norm"] - row["delta_norm_ci_lo"]], [row["delta_norm_ci_hi"] - row["delta_norm"]]],
                       fmt="o", color=color, markersize=6)
        ax.axhline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
        ax.set_xticks(range(len(recipe_data)))
        ax.set_xticklabels([MODEL_NAMES.get(m, m) for m in recipe_data["model"]], rotation=45, ha="right", fontsize=8)
        ax.set_title(recipe)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Fingerprint benefit\n(normalised score, fingerprint − global)")
    _family_legend(fig, df["family"])
    if preliminary:
        placeholder_watermark(fig, "PRELIMINARY — PLS ONLY")
    plt.tight_layout(rect=(0, 0.06, 1, 1))
    plt.savefig(out_dir / "microgel_fp_delta_by_model.png", dpi=DPI)
    print(f"wrote {out_dir / 'microgel_fp_delta_by_model.png'}")
    plt.close()

    # Plot 4: scatter RMSE global vs fingerprint
    fig, ax = plt.subplots(figsize=(8, 8))
    for family in FAMILY_ORDER:
        family_data = df[df["family"] == family]
        color = FAMILY_COLORS.get(family, "#cccccc")
        ax.scatter(family_data["norm_global"], family_data["norm_fingerprint"],
                  color=color, label=family, alpha=0.6, s=50)
    # y=x diagonal
    lims = [ax.get_xlim(), ax.get_ylim()]
    lo = min(lims[0][0], lims[1][0])
    hi = max(lims[0][1], lims[1][1])
    ax.plot([lo, hi], [lo, hi], "k--", linewidth=0.8, alpha=0.5, label="fingerprint = global")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Normalised score (global spectrum)")
    ax.set_ylabel("Normalised score (fingerprint region)")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.gca().set_aspect("equal")
    if preliminary:
        placeholder_watermark(fig, "PRELIMINARY — PLS ONLY")
    plt.tight_layout()
    plt.savefig(out_dir / "microgel_fp_scatter.png", dpi=DPI)
    print(f"wrote {out_dir / 'microgel_fp_scatter.png'}")
    plt.close()


if __name__ == "__main__":
    main()
