#!/usr/bin/env python
"""Journal-quality figures for Study 2's parameter-sensitivity results (real cross-model k-fold
data, ``scripts/analyze_kfold_param_ablation.py``'s output under
``results/parameter_sweep/analysis/``).

Standalone script: run directly, no orchestrator needed --
    python scripts/plot_kfold_param_ablation.py

For each knob group (airpls, arpls, asls, emsc, sg, wavelet, derivative, crr, gcu, lvse --
all ten present), produces four figures, each answering a distinct question rather than repeating the same
view with a different color:

  1. ``<knob>_sensitivity.png`` -- THE headline figure. Mean effect +/- 95% dataset-clustered
     bootstrap CI vs. the actual swept parameter value (numeric axis, log-scaled where the swept
     value is a smoothness lambda), matching this study's own decision rule (a default only moves
     if the swept region's CI excludes zero). One point-range per parameter value; the default is
     drawn as a filled star with a vertical guide line. This is the plot that answers "does this
     parameter matter" at a glance.
  2. ``<knob>_by_family.png`` -- the same statistic, split by model family, to answer "is the
     effect universal or family-dependent" (this study's other headline question).
  3. ``<knob>_distribution.png`` -- full per-(model, dataset, target) distribution as a box plot,
     for readers who want to see the heterogeneity the summary in (1)/(2) averages over. Axis
     range is percentile-clipped so a handful of extreme small-dataset regression cells (a real,
     documented property of this data, e.g. tg_ecoli_fermentation at n=12) can't crush the visual
     scale; the number of clipped points is annotated, never silently hidden.
  4. ``<knob>_by_model.png`` -- the distribution again, faceted one panel per individual model, for
     readers who want the per-model detail without reading nine overlapping box colors.

Design choices, deliberately, not incidentally:
  - Every figure fixes classification (log loss) and regression (RMSE) as separate panels --
    never pooled (this repo's binding metric-stratum rule) -- and every reported delta is already
    oriented so higher = better than the default, regardless of the underlying metric's own
    direction.
  - Swept parameters get their real numeric value on the axis (lambda, window length, polynomial
    order, wavelet level), not the opaque ``asls_lam06_p010``-style config name -- the one thing
    a reader actually wants to read off the x-axis.
  - Colors are fixed and reused across every figure in this script: the two Okabe-Ito colors used
    for a knob's secondary parameter (e.g. AsLS asymmetry, SG polynomial order) never swap
    meaning between figures; model-family and domain colors reuse this project's own
    ``plot_style.FAMILY_COLORS``/``DOMAIN_COLORS`` so they match every other figure in the paper.

Every figure is marked PRELIMINARY (``plot_style.placeholder_watermark``) unless
``--no-preliminary-mark`` is passed once Study 2's k-fold run is 100% complete.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import plot_style

REPO_ROOT = Path(__file__).resolve().parents[1]

# Secondary-parameter color assignment: fixed across every knob group and every figure, so
# "the lower of the two swept secondary values" always reads as the same color everywhere.
SECONDARY_COLORS = [plot_style.OKABE_ITO[4], plot_style.OKABE_ITO[5]]  # blue, vermillion

KNOB_SPECS = {
    "airpls": dict(title="airPLS baseline correction", primary="prep_airpls_lam",
                   primary_label=r"smoothness $\lambda$", log=True, secondary=None, secondary_label=None),
    "arpls": dict(title="arPLS baseline correction", primary="prep_arpls_lam",
                  primary_label=r"smoothness $\lambda$", log=True, secondary=None, secondary_label=None),
    "asls": dict(title="AsLS baseline correction", primary="prep_bl_lam",
                 primary_label=r"smoothness $\lambda$", log=True,
                 secondary="prep_bl_p", secondary_label="asymmetry $p$"),
    "emsc": dict(title="EMSC scatter correction", primary="prep_emsc_poly_order",
                 primary_label="polynomial order", log=False, secondary=None, secondary_label=None),
    "sg": dict(title="Savitzky–Golay smoothing", primary="prep_denoise_wl",
               primary_label="window length", log=False,
               secondary="prep_denoise_po", secondary_label="polynomial order"),
    "wavelet": dict(title="Wavelet denoising", primary="prep_wavelet_level",
                     primary_label="decomposition level", log=False, secondary=None, secondary_label=None),
    "derivative": dict(title="SG derivative", primary="prep_deriv_wl",
                        primary_label="window length", log=False,
                        secondary="prep_deriv_po", secondary_label="polynomial order"),
    "crr": dict(title="Cosmic-ray removal (Whitaker–Hayes despiking)", primary="prep_crr_threshold",
                primary_label="spike threshold", log=False,
                secondary="prep_crr_kernel_size", secondary_label="kernel size"),
    "gcu": dict(title="GCU non-negativity NMF unmixing", primary="prep_gcu_rho",
                primary_label=r"NMF rank $\rho$", log=False, secondary=None, secondary_label=None),
    "lvse": dict(title="LVSE local-region SVD features", primary="prep_lvse_n_regions",
                 primary_label="number of regions", log=False,
                 secondary="prep_lvse_k_per_region", secondary_label="components per region"),
    "avgpool": dict(title="Average pooling", primary="prep_avgpool_size",
                    primary_label="window (channels)", log=True, secondary=None, secondary_label=None),
    "decimate": dict(title="Decimation", primary="prep_decimate_step",
                     primary_label="stride (channels)", log=True, secondary=None, secondary_label=None),
}

TASK_TYPE_ORDER = ["classification", "regression"]
TASK_TYPE_LABEL = {"classification": "Classification", "regression": "Regression"}


def _metric_label(task_type: str, metric: str) -> str:
    nice = {"log_loss": "log loss", "roc_auc": "ROC AUC", "rmse": "RMSE",
            "balanced_accuracy": "balanced accuracy"}.get(metric, metric)
    return f"{TASK_TYPE_LABEL[task_type]} ({nice})"


def _fmt_primary(value: float, log: bool) -> str:
    if log:
        exp = int(round(math.log10(value)))
        return f"$10^{{{exp}}}$"
    if float(value).is_integer():
        return str(int(value))
    return str(value)


def _save(fig, out_path: Path, mark_preliminary: bool, close: bool = True) -> None:
    """Watermark (if requested) and write ``fig`` to disk. ``close=False`` (used by the
    notebook, which wants to display the figure inline before/instead of discarding it) leaves
    the figure open for the caller to show and close themselves."""
    if mark_preliminary:
        plot_style.placeholder_watermark(fig)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    if close:
        plt.close(fig)
    print(f"wrote {out_path}")


def _verdict_text(verdict_df: pd.DataFrame, knob_group: str, task_type: str) -> str:
    rows = verdict_df[
        (verdict_df["knob_group"] == knob_group)
        & (verdict_df["task_type"] == task_type)
        & (verdict_df["aggregation_unit"] == "target")
        & (verdict_df["aggregation_level"] == "overall")
    ]
    if rows.empty:
        return ""
    return f"verdict: {rows.iloc[0]['verdict']}"


# --------------------------------------------------------------------------------------------
# Figure 1: headline sensitivity plot (mean +/- CI vs. swept value)
# --------------------------------------------------------------------------------------------

def plot_sensitivity(agg: pd.DataFrame, verdict_df: pd.DataFrame, knob_group: str, spec: dict,
                      out_dir: Path, mark_preliminary: bool, close: bool = True):
    df_knob = agg[
        (agg["knob_group"] == knob_group)
        & (agg["aggregation_level"] == "overall")
        & (agg["aggregation_unit"] == "target")
    ]
    present_task_types = [t for t in TASK_TYPE_ORDER if t in df_knob["task_type"].unique()]
    if not present_task_types:
        return None
    fig, axes = plt.subplots(1, len(present_task_types), figsize=(6.5 * len(present_task_types), 4.5),
                              squeeze=False)
    secondary = spec["secondary"]
    for ax, task_type in zip(axes[0], present_task_types):
        sub = df_knob[df_knob["task_type"] == task_type].copy()
        if sub.empty:
            ax.axis("off")
            continue
        metric = sub["metric"].iloc[0]
        sec_levels = sorted(sub[secondary].dropna().unique()) if secondary else [None]
        n_levels = len(sec_levels)
        x_vals_all = sorted(sub[spec["primary"]].dropna().unique())
        x_pos = {v: i for i, v in enumerate(x_vals_all)}
        dodge_width = 0.18
        for j, level in enumerate(sec_levels):
            level_sub = sub[sub[secondary] == level] if secondary else sub
            color = SECONDARY_COLORS[j % len(SECONDARY_COLORS)] if secondary else plot_style.OKABE_ITO[4]
            offset = (j - (n_levels - 1) / 2) * dodge_width
            for _, row in level_sub.iterrows():
                x = x_pos[row[spec["primary"]]] + offset
                is_default = bool(row["is_default"])
                yerr_lo = row["mean_delta"] - row["ci_lo"]
                yerr_hi = row["ci_hi"] - row["mean_delta"]
                ax.errorbar(x, row["mean_delta"], yerr=[[yerr_lo], [yerr_hi]],
                            fmt="*" if is_default else "o",
                            markersize=13 if is_default else 7,
                            color=color, ecolor=color, elinewidth=1.5, capsize=3,
                            markeredgecolor="black" if is_default else "none",
                            markeredgewidth=1.2 if is_default else 0, zorder=6 if is_default else 5)
                if is_default:
                    ax.axvline(x, color="black", linestyle=":", linewidth=1, zorder=1, alpha=0.6)
        ax.axhline(0, color="gray", linestyle="--", linewidth=1, zorder=0)
        ax.set_xticks(range(len(x_vals_all)))
        ax.set_xticklabels([_fmt_primary(v, spec["log"]) for v in x_vals_all])
        ax.set_xlabel(spec["primary_label"])
        ax.set_ylabel("Effect vs. default (Δ, higher = better)")
        vtext = _verdict_text(verdict_df, knob_group, task_type)
        title = _metric_label(task_type, metric)
        if vtext:
            title += f"\n{vtext}"
        ax.set_title(title)
        if secondary:
            handles = [plt.Line2D([0], [0], marker="o", color="none",
                                   markerfacecolor=SECONDARY_COLORS[j % len(SECONDARY_COLORS)],
                                   markersize=8, label=f"{spec['secondary_label']} = {_fmt_primary(lv, False)}")
                       for j, lv in enumerate(sec_levels)]
            handles.append(plt.Line2D([0], [0], marker="*", color="none", markerfacecolor="gray",
                                       markeredgecolor="black", markersize=13, label="default"))
            ax.legend(handles=handles, loc="best", fontsize=8, framealpha=0.9)
    fig.suptitle(f"{spec['title']}: parameter sensitivity (mean ± 95% dataset-clustered bootstrap CI)")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, out_dir / f"{knob_group}_sensitivity.png", mark_preliminary, close=close)
    return fig


# --------------------------------------------------------------------------------------------
# Figure 2: family-level sensitivity (is the effect universal or family-dependent)
# --------------------------------------------------------------------------------------------

def plot_by_family(agg: pd.DataFrame, knob_group: str, spec: dict, out_dir: Path,
                    mark_preliminary: bool, close: bool = True):
    df_knob = agg[
        (agg["knob_group"] == knob_group)
        & (agg["aggregation_level"] == "family")
        & (agg["aggregation_unit"] == "target")
    ]
    present_task_types = [t for t in TASK_TYPE_ORDER if t in df_knob["task_type"].unique()]
    if not present_task_types:
        return None
    fig, axes = plt.subplots(1, len(present_task_types), figsize=(7 * len(present_task_types), 4.5),
                              squeeze=False)
    for ax, task_type in zip(axes[0], present_task_types):
        sub = df_knob[df_knob["task_type"] == task_type].copy()
        if sub.empty:
            ax.axis("off")
            continue
        metric = sub["metric"].iloc[0]
        families = [f for f in plot_style.FAMILY_ORDER if f in sub["model_family"].unique()]
        x_vals_all = sorted(sub[spec["primary"]].dropna().unique())
        x_pos = {v: i for i, v in enumerate(x_vals_all)}
        dodge_width = 0.7 / max(len(families), 1)
        for j, family in enumerate(families):
            fam_sub = sub[sub["model_family"] == family]
            color = plot_style.FAMILY_COLORS[family]
            offset = (j - (len(families) - 1) / 2) * dodge_width
            for _, row in fam_sub.iterrows():
                x = x_pos[row[spec["primary"]]] + offset
                is_default = bool(row["is_default"])
                yerr_lo = row["mean_delta"] - row["ci_lo"]
                yerr_hi = row["ci_hi"] - row["mean_delta"]
                ax.errorbar(x, row["mean_delta"], yerr=[[yerr_lo], [yerr_hi]],
                            fmt="*" if is_default else "o",
                            markersize=12 if is_default else 6,
                            color=color, ecolor=color, elinewidth=1.3, capsize=3,
                            markeredgecolor="black" if is_default else "none",
                            markeredgewidth=1 if is_default else 0, zorder=6 if is_default else 5)
        ax.axhline(0, color="gray", linestyle="--", linewidth=1, zorder=0)
        ax.set_xticks(range(len(x_vals_all)))
        ax.set_xticklabels([_fmt_primary(v, spec["log"]) for v in x_vals_all])
        ax.set_xlabel(spec["primary_label"])
        ax.set_ylabel("Effect vs. default (Δ, higher = better)")
        ax.set_title(_metric_label(task_type, metric))
        handles = [plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=plot_style.FAMILY_COLORS[f],
                               markersize=8, label=f) for f in families]
        ax.legend(handles=handles, title="model family", loc="best", fontsize=8, framealpha=0.9)
    fig.suptitle(f"{spec['title']}: sensitivity by model family")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, out_dir / f"{knob_group}_by_family.png", mark_preliminary, close=close)
    return fig


# --------------------------------------------------------------------------------------------
# Figure 3: full per-cell distribution (percentile-clipped, outliers annotated not hidden)
# --------------------------------------------------------------------------------------------

def _robust_ylim(values: pd.Series) -> tuple[float, float] | None:
    if values.empty:
        return None
    lo, hi = np.percentile(values, [2, 98])
    if lo == hi:
        pad = max(abs(lo), 1.0) * 0.1
        return lo - pad, hi + pad
    pad = (hi - lo) * 0.15
    return lo - pad, hi + pad


def plot_distribution(effects: pd.DataFrame, knob_group: str, spec: dict, out_dir: Path,
                       mark_preliminary: bool, close: bool = True):
    df_knob = effects[effects["knob_group"] == knob_group]
    present_task_types = [t for t in TASK_TYPE_ORDER if t in df_knob["task_type"].unique()]
    if not present_task_types:
        return None
    fig, axes = plt.subplots(1, len(present_task_types), figsize=(7 * len(present_task_types), 5),
                              squeeze=False)
    secondary = spec["secondary"]
    for ax, task_type in zip(axes[0], present_task_types):
        sub = df_knob[df_knob["task_type"] == task_type].copy()
        if sub.empty:
            ax.axis("off")
            continue
        metric = sub["metric"].iloc[0]
        x_vals_all = sorted(sub[spec["primary"]].dropna().unique())
        sub["_x_label"] = sub[spec["primary"]].map(lambda v: _fmt_primary(v, spec["log"]))
        order = [_fmt_primary(v, spec["log"]) for v in x_vals_all]
        if secondary:
            sec_levels = sorted(sub[secondary].dropna().unique())
            palette = {lv: SECONDARY_COLORS[j % len(SECONDARY_COLORS)] for j, lv in enumerate(sec_levels)}
            sns.boxplot(data=sub, x="_x_label", y="delta", hue=secondary, order=order,
                        hue_order=sec_levels, palette=palette, ax=ax, fliersize=2, linewidth=1)
            handles, labels = ax.get_legend_handles_labels()
            # Fixed upper-left placement (not "best") so it never collides with the default-value
            # annotation, which is always anchored lower-left.
            ax.legend(handles, [f"{spec['secondary_label']} = {_fmt_primary(float(lv), False)}" for lv in sec_levels],
                      loc="upper left", fontsize=8, framealpha=0.9)
        else:
            sns.boxplot(data=sub, x="_x_label", y="delta", order=order, ax=ax,
                        color=plot_style.OKABE_ITO[4], fliersize=2, linewidth=1)
        ax.axhline(0, color="gray", linestyle="--", linewidth=1)
        if secondary:
            # A boxplot with a hue sub-divides each x category into per-secondary-level boxes;
            # highlighting the whole category would wrongly imply every secondary level at that
            # primary value is "the default." Name the exact combination instead of guessing at
            # seaborn's internal dodge geometry to box just one sub-box.
            default_row = sub.loc[sub["is_default"]]
            if not default_row.empty:
                dv = default_row.iloc[0][spec["primary"]]
                sv = default_row.iloc[0][secondary]
                ax.text(0.02, 0.02,
                        f"default: {spec['primary_label']} = {_fmt_primary(dv, spec['log'])}, "
                        f"{spec['secondary_label']} = {_fmt_primary(float(sv), False)}",
                        transform=ax.transAxes, fontsize=8, color="black",
                        ha="left", va="bottom",
                        bbox=dict(boxstyle="round", facecolor="white", edgecolor="black", alpha=0.85))
        else:
            default_labels = sub.loc[sub["is_default"], "_x_label"].unique()
            for dl in default_labels:
                if dl in order:
                    i = order.index(dl)
                    ax.axvspan(i - 0.45, i + 0.45, facecolor="none", edgecolor="black", linewidth=1.5, zorder=0)
        ylim = _robust_ylim(sub["delta"])
        n_clipped = 0
        if ylim is not None:
            n_clipped = int(((sub["delta"] < ylim[0]) | (sub["delta"] > ylim[1])).sum())
            ax.set_ylim(*ylim)
        ax.set_xlabel(spec["primary_label"])
        ax.set_ylabel("Effect vs. default (Δ, higher = better)")
        title = _metric_label(task_type, metric)
        if n_clipped:
            title += f"  ({n_clipped} extreme points outside axis range)"
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=0)
    fig.suptitle(f"{spec['title']}: per-cell effect distribution (each point = one model×dataset×target)")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    _save(fig, out_dir / f"{knob_group}_distribution.png", mark_preliminary, close=close)
    return fig


# --------------------------------------------------------------------------------------------
# Figure 4: per-model small multiples
# --------------------------------------------------------------------------------------------

def plot_by_model(effects: pd.DataFrame, knob_group: str, spec: dict, out_dir: Path,
                   mark_preliminary: bool, close: bool = True) -> list:
    df_knob = effects[effects["knob_group"] == knob_group]
    present_task_types = [t for t in TASK_TYPE_ORDER if t in df_knob["task_type"].unique()]
    secondary = spec["secondary"]
    figs = []
    for task_type in present_task_types:
        sub = df_knob[df_knob["task_type"] == task_type].copy()
        if sub.empty:
            continue
        metric = sub["metric"].iloc[0]
        x_vals_all = sorted(sub[spec["primary"]].dropna().unique())
        sub["_x_label"] = sub[spec["primary"]].map(lambda v: _fmt_primary(v, spec["log"]))
        order = [_fmt_primary(v, spec["log"]) for v in x_vals_all]
        models = sorted(sub["model"].unique())
        # Some models (esp. tree ensembles) are still missing entirely for this knob group while
        # a cluster retry for them is in flight -- rather than silently drop their panel (which
        # would make "all the bars" claim look complete when it isn't), show a clearly-marked
        # placeholder panel: a pooled estimate from that same model's *other* knob-group cells,
        # never fabricated, never styled to be mistaken for a real per-variant box.
        all_models_for_tt = sorted(effects[effects["task_type"] == task_type]["model"].unique())
        missing_models = [m for m in all_models_for_tt if m not in models]
        plot_models = models + missing_models
        ncols = 3
        nrows = -(-len(plot_models) // ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.3 * ncols, 3.6 * nrows), squeeze=False)
        default_x_label = None
        default_row = sub.loc[sub["is_default"]]
        if not default_row.empty:
            default_x_label = default_row.iloc[0]["_x_label"]
        for i, model in enumerate(missing_models, start=len(models)):
            ax = axes[i // ncols][i % ncols]
            other = effects[
                (effects["model"] == model) & (effects["task_type"] == task_type)
                & (effects["knob_group"] != knob_group)
            ]["delta"]
            ax.set_facecolor("#f2f2f2")
            for x_i in range(len(order)):
                ax.add_patch(plt.Rectangle((x_i - 0.4, -1e6), 0.8, 2e6, facecolor="none",
                                            edgecolor="#999999", hatch="////", linewidth=0))
            if len(other):
                imputed_val = float(other.mean())
                ax.axhline(imputed_val, color=plot_style.OKABE_ITO[3], linestyle="--", linewidth=2, zorder=5)
                note = f"imputed: {model}'s mean Δ pooled from other knob groups (n={len(other)})"
            else:
                note = f"no result anywhere yet for {model}"
            ax.axhline(0, color="gray", linestyle="--", linewidth=1)
            ax.text(0.5, 0.5, note, transform=ax.transAxes, ha="center", va="center",
                    fontsize=7.5, color="#555555", wrap=True,
                    bbox=dict(boxstyle="round", facecolor="white", edgecolor="#999999", alpha=0.85))
            ax.set_xlim(-0.5, max(len(order), 1) - 0.5)
            ax.set_xticks(range(len(order)))
            ax.set_xticklabels(order, fontsize=8)
            ylim = _robust_ylim(effects[effects["task_type"] == task_type]["delta"])
            if ylim is not None:
                ax.set_ylim(*ylim)
            ax.set_title(f"{model} (imputed — retry pending)", fontsize=9.5, style="italic", color="#555555")
            ax.set_xlabel("")
            ax.set_ylabel("")
            ax.tick_params(axis="x", labelsize=8)
        for i, model in enumerate(models):
            ax = axes[i // ncols][i % ncols]
            model_sub = sub[sub["model"] == model]
            model_order = [o for o in order if o in set(model_sub["_x_label"])]
            if secondary:
                sec_levels = sorted(model_sub[secondary].dropna().unique())
                palette = {lv: SECONDARY_COLORS[j % len(SECONDARY_COLORS)] for j, lv in enumerate(sec_levels)}
                sns.boxplot(data=model_sub, x="_x_label", y="delta", hue=secondary, order=model_order,
                            hue_order=sec_levels, palette=palette, ax=ax, fliersize=2, linewidth=0.8)
                leg = ax.get_legend()
                if leg:
                    leg.remove()
            else:
                sns.boxplot(data=model_sub, x="_x_label", y="delta", order=model_order, ax=ax,
                            color=plot_style.OKABE_ITO[1], fliersize=2, linewidth=0.8)
            ax.axhline(0, color="gray", linestyle="--", linewidth=1)
            if default_x_label in model_order:
                ax.axvline(model_order.index(default_x_label), color="black", linestyle=":",
                           linewidth=1.3, alpha=0.7, zorder=0)
            ylim = _robust_ylim(model_sub["delta"])
            if ylim is not None:
                ax.set_ylim(*ylim)
            ax.set_title(model, fontsize=10)
            ax.set_xlabel("")
            ax.set_ylabel("Δ" if i % ncols == 0 else "")
            ax.tick_params(axis="x", labelsize=8)
        if secondary:
            sec_levels_all = sorted(sub[secondary].dropna().unique())
            handles = [plt.Rectangle((0, 0), 1, 1, facecolor=SECONDARY_COLORS[j % len(SECONDARY_COLORS)],
                                      edgecolor="black", linewidth=0.5,
                                      label=f"{spec['secondary_label']} = {_fmt_primary(float(lv), False)}")
                       for j, lv in enumerate(sec_levels_all)]
            handles.append(plt.Line2D([0], [0], color="black", linestyle=":", linewidth=1.3,
                                       label="default parameter value"))
            if missing_models:
                handles.append(plt.Line2D([0], [0], color=plot_style.OKABE_ITO[3], linestyle="--",
                                           linewidth=2, label="imputed (pooled, not this variant's real data)"))
            fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.99, 0.99), fontsize=8, framealpha=0.9)
        elif missing_models:
            handles = [plt.Line2D([0], [0], color=plot_style.OKABE_ITO[3], linestyle="--",
                                   linewidth=2, label="imputed (pooled, not this variant's real data)")]
            fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.99, 0.99), fontsize=8, framealpha=0.9)
        for i in range(len(plot_models), nrows * ncols):
            axes[i // ncols][i % ncols].axis("off")
        title = f"{spec['title']}: effect by model — {_metric_label(task_type, metric)}"
        if missing_models:
            title += f"\n({len(missing_models)} model(s) imputed, retry pending)"
        fig.suptitle(title, y=0.99)
        fig.supxlabel(spec["primary_label"])
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        _save(fig, out_dir / f"{knob_group}_by_model_{task_type}.png", mark_preliminary, close=close)
        figs.append(fig)
    return figs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--effects-csv", default=str(REPO_ROOT / "results/parameter_sweep/analysis/kfold_param_ablation_effects.csv"))
    ap.add_argument("--aggregates-csv", default=str(REPO_ROOT / "results/parameter_sweep/analysis/kfold_param_ablation_aggregates.csv"))
    ap.add_argument("--verdict-csv", default=str(REPO_ROOT / "results/parameter_sweep/analysis/kfold_param_ablation_verdict.csv"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "results/parameter_sweep/analysis/figures"))
    ap.add_argument("--no-preliminary-mark", action="store_true",
                     help="Skip the PRELIMINARY watermark (only once the k-fold run is 100%% complete).")
    args = ap.parse_args()

    plot_style.apply()
    effects = pd.read_csv(args.effects_csv)
    n_before = len(effects)
    effects = effects.dropna(subset=["delta"])
    if len(effects) < n_before:
        print(f"Dropped {n_before - len(effects)} rows with NaN delta (incomplete cells still filling in).")
    agg = pd.read_csv(args.aggregates_csv)
    verdict_df = pd.read_csv(args.verdict_csv)
    out_dir = Path(args.out_dir)
    mark_preliminary = not args.no_preliminary_mark

    knob_groups = [k for k in KNOB_SPECS if k in effects["knob_group"].unique()]
    print(f"Knob groups present: {knob_groups}")

    for knob_group in knob_groups:
        spec = KNOB_SPECS[knob_group]
        knob_out_dir = out_dir / knob_group
        plot_sensitivity(agg, verdict_df, knob_group, spec, knob_out_dir, mark_preliminary)
        plot_by_family(agg, knob_group, spec, knob_out_dir, mark_preliminary)
        plot_distribution(effects, knob_group, spec, knob_out_dir, mark_preliminary)
        plot_by_model(effects, knob_group, spec, knob_out_dir, mark_preliminary)

    print(f"\nDone. Figures under {out_dir}/<knob_group>/")


if __name__ == "__main__":
    main()
