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

DPI = 150


def apply() -> None:
    """Call once, before creating any figure."""
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams["axes.prop_cycle"] = plt.cycler(color=OKABE_ITO)
    plt.rcParams["font.size"] = 10
    plt.rcParams["axes.titlesize"] = 12
    plt.rcParams["axes.labelsize"] = 10
    plt.rcParams["figure.dpi"] = DPI
    plt.rcParams["savefig.dpi"] = DPI


def placeholder_watermark(fig, text: str = "PRELIMINARY — PILOT DATA, NOT FINAL") -> None:
    """Diagonal, low-opacity watermark for any figure generated from pilot-only or
    incomplete-full-grid data. Call after all axes are drawn, before savefig."""
    fig.text(
        0.5, 0.5, text,
        fontsize=28, color="gray", alpha=0.18,
        ha="center", va="center", rotation=30,
        transform=fig.transFigure, zorder=100,
    )
