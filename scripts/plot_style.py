#!/usr/bin/env python
"""Shared visual style for every scripts/plot_*.py figure -- single source of truth so no two
figures in the paper drift apart in palette, theme, or DPI.

Import and call ``apply()`` once at the top of any plotting script, before creating figures.
Not a standalone script -- nothing to run directly.

Palette: Okabe & Ito (2008), the colorblind-safe 8-color qualitative palette (user preference).
Theme: seaborn "whitegrid" / "paper" context (user preference) -- print-appropriate, not a
talk/poster/notebook context.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

# Okabe-Ito, in the paper's own canonical order -- reuse this exact list/order everywhere a
# categorical color sequence is needed (models, recipes, tiers, ...), so the same category never
# gets a different color in two different figures purely because of draw order.
OKABE_ITO = [
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#009E73",  # bluish green
    "#F0E442",  # yellow
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#CC79A7",  # reddish purple
    "#000000",  # black
]

# Fixed domain -> color mapping (4 domains, dataset_metadata.json). Assigned once; reuse this
# exact mapping in every figure that colors by domain, never reassign per-figure.
DOMAIN_COLORS = {
    "Chemical": OKABE_ITO[0],
    "Biological": OKABE_ITO[2],
    "Medical": OKABE_ITO[6],
    "MaterialScience": OKABE_ITO[4],
}

# Fixed model-family -> color mapping (5 families, keyed by the exact strings in
# configs/models/model_metadata.json), for any figure that groups by family.
FAMILY_COLORS = {
    "Chemometric": OKABE_ITO[4],         # blue
    "Kernel methods": OKABE_ITO[5],      # vermillion
    "Tree ensembles": OKABE_ITO[6],      # reddish purple
    "Deep learning": OKABE_ITO[0],       # orange
    "Tabular foundation": OKABE_ITO[2],  # bluish green
}

# Canonical family order for panels / legends (fast families first, matching the
# scheduler fill order in cluster/scope_full.json).
FAMILY_ORDER = ["Chemometric", "Kernel methods", "Tree ensembles",
                "Deep learning", "Tabular foundation"]

# Roles, fixed for every figure. Data marks use Okabe-Ito only; NEUTRAL is the palette's grey (the
# ninth colour of R's "Okabe-Ito" palette), for marks that carry no category such as connectors or
# intervals that include zero. Text, axes and reference lines stay in dark ink.
NEUTRAL = "#999999"
BETTER = OKABE_ITO[4]   # blue
WORSE = OKABE_ITO[5]    # vermillion
RULE_COLORS = {"global": OKABE_ITO[1], "family": OKABE_ITO[0], "per_task": OKABE_ITO[4], "oracle": OKABE_ITO[7]}
LEVEL_COLORS = {"pair": NEUTRAL, "target": OKABE_ITO[4], "dataset": OKABE_ITO[0], "domain": OKABE_ITO[2]}
# Colour maps built from the same two poles: blue is always the better direction.
DIVERGING = LinearSegmentedColormap.from_list("okabe_ito_diverging", [WORSE, "#F7F7F7", BETTER])
SEQUENTIAL = LinearSegmentedColormap.from_list("okabe_ito_sequential", ["#FFFFFF", BETTER])

DPI = 150

# Print widths (inches) of the paper's figure slots. Figures are drawn at the width they are
# printed at, so the font sizes below are the printed sizes (the paper body text is 9 pt).
TEXT_WIDTH = 7.0    # main text, two-column figure* (18 cm text block)
COLUMN_WIDTH = 3.4  # main text, one column
ESI_WIDTH = 6.7     # ESI, single column (17 cm text block)


def apply() -> None:
    """Call once, before creating any figure."""
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams["axes.prop_cycle"] = plt.cycler(color=OKABE_ITO)
    plt.rcParams["font.size"] = 8
    plt.rcParams["axes.titlesize"] = 8.5
    plt.rcParams["axes.labelsize"] = 8
    plt.rcParams["xtick.labelsize"] = 7
    plt.rcParams["ytick.labelsize"] = 7
    plt.rcParams["legend.fontsize"] = 7
    plt.rcParams["legend.title_fontsize"] = 7
    plt.rcParams["figure.dpi"] = DPI
    plt.rcParams["savefig.dpi"] = DPI
    plt.rcParams["pdf.fonttype"] = 42  # embed TrueType fonts, as journals ask


def placeholder_watermark(fig, text: str = "PRELIMINARY — PILOT DATA, NOT FINAL") -> None:
    """Diagonal, low-opacity watermark for any figure generated from pilot-only or
    incomplete-full-grid data. Call after all axes are drawn, before savefig."""
    fig.text(
        0.5, 0.5, text,
        fontsize=28, color="gray", alpha=0.18,
        ha="center", va="center", rotation=30,
        transform=fig.transFigure, zorder=100,
    )
