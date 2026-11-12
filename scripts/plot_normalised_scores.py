r"""Illustration of the two normalised scores (paper, Metrics and aggregation; one column).

Synthetic numbers on one classification task: the same configuration is normalised against all
configurations on the task (global score) and against its model's own recipes (within-model
score). The pool sizes follow the benchmark: the models of ``configs/models/study1_active.json``
and the recipes of ``generate_prep_configs.PRIMARY_ANALYSIS_RECIPES``. The script prints both
scores of the highlighted configuration, which the caption quotes.

    python scripts/plot_normalised_scores.py --out figures/normalised_scores.pdf
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import plot_style
from generate_prep_configs import PRIMARY_ANALYSIS_RECIPES

REPO_ROOT = Path(__file__).resolve().parents[1]
INK2 = "#555555"


def phi(m, pool):
    med, best = np.median(pool), pool.max()
    return float(np.clip((m - med) / (best - med), 0, 1))


def illustration(n_models: int, n_recipes: int, seed: int = 3):
    """Synthetic balanced accuracies on one task: the highlighted model is weak overall but
    clearly helped by one recipe, so its within-model score is high and its global score low."""
    rng = np.random.default_rng(seed)
    centres = np.linspace(0.62, 0.90, n_models - 1)
    others = np.concatenate([np.clip(c + rng.normal(0, 0.025, n_recipes), 0.5, 0.97) for c in centres])
    model = np.clip(0.70 + rng.normal(0, 0.018, n_recipes), 0.5, 0.97)
    model[0] = 0.695                       # none
    model[1] = model.max() + 0.045         # the recipe that helps this model
    return others, model


def score_panel(ax, values, highlight, star, med, best, colour, star_phi, title, pool_label):
    y = np.random.default_rng(0).uniform(-0.32, 0.32, len(values))
    ax.scatter(values, y, s=5, c=plot_style.NEUTRAL, alpha=0.55, lw=0, zorder=2)
    yh = np.random.default_rng(1).uniform(-0.32, 0.32, len(highlight))
    ax.scatter(highlight, yh, s=9, c=colour, lw=0, zorder=3)
    ax.scatter([star], [0], s=55, marker="*", c=colour, ec="black", lw=0.5, zorder=4)
    ax.grid(False)
    ax.axvspan(ax.get_xlim()[0], med, color="#ececec", lw=0, zorder=0)
    ax.text(ax.get_xlim()[0] + 0.004, -0.42, "below median: 0", ha="left", va="bottom",
            fontsize=5.6, color=INK2)
    for x, lab in ((med, r"median $\rightarrow$ 0"), (best, r"best $\rightarrow$ 1")):
        ax.axvline(x, color="black", lw=0.8, ls="--" if x == med else "-", zorder=1)
        ax.text(x, 0.47, lab, ha="center", va="bottom", fontsize=6.0,
                bbox=dict(fc="white", ec="none", pad=0.6))
    ax.set_ylim(-0.45, 0.62)
    ax.set_yticks([])
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)
    head = ax.text(0.0, 1.03, title, transform=ax.transAxes, ha="left", va="bottom", fontsize=7.0,
                   fontweight="bold")
    ax.annotate(f"  {pool_label}", xy=(1, 0), xycoords=head, ha="left", va="bottom", fontsize=6.2,
                color=INK2)
    ax.annotate(rf"$\phi={star_phi:.2f}$", (star, 0), xytext=(8, -12), textcoords="offset points",
                fontsize=6.6, fontweight="bold", ha="left", va="center")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="figures/normalised_scores.pdf",
                    help="Output file; the extension (.pdf or .png) sets the format")
    ap.add_argument("--models", default=str(REPO_ROOT / "configs" / "models" / "study1_active.json"),
                    help="Model roster; its length sets the number of models in the pool")
    args = ap.parse_args()
    n_models = len(json.loads(Path(args.models).read_text()))
    n_recipes = len(PRIMARY_ANALYSIS_RECIPES)

    plot_style.apply()
    plt.rcParams["pdf.fonttype"] = 42  # embed TrueType fonts, as journals ask
    fig = plt.figure(figsize=(plot_style.COLUMN_WIDTH, 2.4))

    others, model = illustration(n_models, n_recipes)
    pool = np.concatenate([others, model])
    star = model[1]
    colour = plot_style.FAMILY_COLORS["Chemometric"]
    global_phi, within_phi = phi(star, pool), phi(star, model)

    ag = fig.add_axes([0.03, 0.625, 0.94, 0.29])
    aw = fig.add_axes([0.03, 0.215, 0.94, 0.29], sharex=ag)
    ag.set_xlim(min(pool.min(), 0.55) - 0.01, pool.max() + 0.02)
    score_panel(ag, others, model, star, np.median(pool), pool.max(), colour, global_phi,
                "Global score", f"against all {len(pool)} configurations")
    score_panel(aw, np.array([]), model, star, np.median(model), model.max(), colour, within_phi,
                "Within-model score", f"against the same model's {n_recipes} recipes")
    plt.setp(ag.get_xticklabels(), visible=False)
    aw.set_xlabel("balanced accuracy (higher is better)", fontsize=6.3, labelpad=2)
    for a in (ag, aw):
        a.tick_params(labelsize=6)

    handles = [
        Line2D([], [], ls="", marker="o", ms=3.4, mfc=colour, mec="none", label=f"one model's {n_recipes} recipes"),
        Line2D([], [], ls="", marker="*", ms=7, mfc=colour, mec="black", mew=0.5, label="one of them"),
        Line2D([], [], ls="", marker="o", ms=2.8, mfc=plot_style.NEUTRAL, mec="none", alpha=0.55,
               label="other models"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.015), ncol=3, fontsize=6.2,
               frameon=False, handletextpad=0.3, columnspacing=1.2, borderaxespad=0.2)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    print(f"Written {out}; highlighted configuration: global score {global_phi:.2f}, "
          f"within-model score {within_phi:.2f}")


if __name__ == "__main__":
    main()
