#!/usr/bin/env python
"""ESI figure of the quality-proxy check (Spectral quality section).

(a) Three example spectra, one per dataset at low, medium and high proxy: in each dataset the spectrum
    whose proxy is closest to the dataset median (``scripts/extract_quality_examples.py``). Scaled to
    [0, 1] and offset for display; the proxy is a ratio, so scaling does not change it. The spread
    q95 - q05 of the lowest-quality spectrum and a zoom on its channel-to-channel noise show the two
    parts of the proxy.
(b) The fit behind one slope: per dataset, the deep networks' gain of ``decimate`` over ``none`` in
    regression (``spectral_quality_dataset_benefits.csv``) against the dataset's proxy, with the
    slope estimated within application domains by ``analyze_prep_effects._quality_slope`` (asserted
    against ``spectral_quality_effects.csv``), drawn through the mean of all datasets.
    The example is the regression slope whose interval lies furthest above zero.

    python scripts/plot_quality_proxy.py --config configs/dataset_metadata.json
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
from mpl_toolkits.axes_grid1.inset_locator import mark_inset  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import plot_style  # noqa: E402
from analyze_prep_effects import _quality_slope  # noqa: E402

EXAMPLES = {  # dataset -> (label, color); low to high quality
    "sugar_mixtures_low_snr": ("Sugar mixtures, short acquisition", plot_style.WORSE),
    "sugar_mixtures_high_snr": ("Sugar mixtures, long acquisition", plot_style.OKABE_ITO[0]),
    "bioprocess_analytes_kaiser": ("Bioprocess analytes, Kaiser", plot_style.BETTER),
}
TASK, FAMILY, RECIPE = "regression", "Deep learning", "decimate"


def pct(b):
    """Change in RMSE against ``none`` (%, negative = better) from the gain b = -log(RMSE recipe / RMSE none)."""
    return 100.0 * (np.exp(-np.asarray(b, dtype=float)) - 1.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "configs/dataset_metadata.json", help="dataset metadata with the stored proxies (checked against the examples)")
    ap.add_argument("--analysis-dir", type=Path, default=REPO_ROOT / "results/main_grid/analysis")
    ap.add_argument("--examples", type=Path, default=REPO_ROOT / "results/spectral_quality/example_spectra.csv")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results/paper_figures/quality_proxy.pdf")
    a = ap.parse_args()

    spectra = pd.read_csv(a.examples)
    assert list(spectra["dataset"].unique()) == list(EXAMPLES), spectra["dataset"].unique()
    meta = json.loads(a.config.read_text())
    for ds, med in spectra.groupby("dataset")["proxy_dataset_median_db"].first().items():
        assert abs(med - meta[ds]["spectral_quality_proxy_db"]) < 0.01, (ds, med, meta[ds]["spectral_quality_proxy_db"])
    ben = pd.read_csv(a.analysis_dir / "spectral_quality_dataset_benefits.csv")
    ben = ben[(ben.task_type == TASK) & (ben.model_family == FAMILY) & (ben.recipe == RECIPE)].copy()
    eff = pd.read_csv(a.analysis_dir / "spectral_quality_effects.csv")
    eff = eff[(eff.task_type == TASK) & (eff.model_family == FAMILY) & (eff.recipe == RECIPE)].iloc[0]
    beta = _quality_slope(ben)
    assert abs(beta - eff["quality_beta_per_10db"]) < 1e-9, (beta, eff["quality_beta_per_10db"])
    assert set(EXAMPLES) <= set(ben["dataset"]), set(EXAMPLES) - set(ben["dataset"])
    print(f"(b) {TASK} {FAMILY} {RECIPE}: slope {beta:+.4f} per 10 dB "
          f"[{eff.quality_beta_ci_low:+.4f}, {eff.quality_beta_ci_high:+.4f}], {len(ben)} datasets", flush=True)

    plot_style.apply()
    fig, (ax_s, ax_q) = plt.subplots(1, 2, figsize=(plot_style.ESI_WIDTH, 3.0), gridspec_kw={"width_ratios": [2, 1]})

    # (a) example spectra, low quality at the bottom; labels above each trace
    gap = 1.5
    for k, (ds, (label, col)) in enumerate(EXAMPLES.items()):
        s = spectra[spectra.dataset == ds].sort_values("raman_shift")
        x, y = s["raman_shift"].to_numpy(), s["intensity"].to_numpy()
        sc = lambda v: (v - y.min()) / (y.max() - y.min()) + k * gap  # noqa: E731
        ax_s.plot(x, sc(y), color=col, lw=0.6)
        q = s["proxy_spectrum_db"].iloc[0]
        ax_s.text(x.min(), k * gap + 1.06, f"{label}: {q:.0f} dB", ha="left", va="bottom", fontsize=7, color="0.15")
        if k == 0:  # the two parts of the proxy on the noisiest spectrum
            lo, hi = sc(np.percentile(y, 5)), sc(np.percentile(y, 95))
            for v in (lo, hi):
                ax_s.plot([x.min(), x.max()], [v, v], color="0.35", lw=0.6, ls=":")
            xa = 3080.0
            ax_s.annotate("", xy=(xa, hi), xytext=(xa, lo),
                          arrowprops=dict(arrowstyle="<->", color="0.15", lw=0.8, shrinkA=0, shrinkB=0))
            ax_s.text(xa + 50, (lo + hi) / 2 + 0.08, "spread\n" + r"$x_{(95)} - x_{(5)}$", fontsize=7, ha="left", va="center",
                      color="0.15")
            w = (x > 2300) & (x < 2400)
            ins = ax_s.inset_axes([2150, 0.42, 750, 0.62], transform=ax_s.transData)
            ins.plot(x[w], sc(y)[w], color=col, lw=0.7)
            ins.set_xticks([]), ins.set_yticks([])
            ax_s.text(2525, 1.07, r"noise $\hat{\sigma}$ (zoom)", fontsize=7, ha="center", va="bottom", color="0.15")
            mark_inset(ax_s, ins, loc1=3, loc2=4, fc="none", ec="0.5", lw=0.5)
    ax_s.set_yticks([])
    ax_s.set_ylim(-0.08, len(EXAMPLES) * gap + 0.05)
    ax_s.set_xlabel(r"Raman shift (cm$^{-1}$)")
    ax_s.set_ylabel("Intensity (scaled, offset)")
    ax_s.set_title("(a) Spectra at low, medium and high quality", loc="left")
    ax_s.grid(axis="y", visible=False)

    # (b) per-dataset gains against quality; the slope is estimated within domains (domain-centred),
    # drawn through the mean of all datasets so the panel does not need the domains
    xq, yq = ben.spectral_quality_proxy_db, ben.benefit_vs_none
    ax_q.scatter(xq, pct(yq), s=16, facecolor="white", edgecolor="0.25", lw=0.7, zorder=3)
    xs = np.linspace(xq.min(), xq.max(), 50)
    ax_q.plot(xs, pct(yq.mean() + beta * (xs - xq.mean()) / 10.0), color="0.25", lw=1.0, zorder=2)
    for ds, (_, col) in EXAMPLES.items():
        r = ben[ben.dataset == ds].iloc[0]
        ax_q.scatter(r.spectral_quality_proxy_db, pct(r.benefit_vs_none), s=22, color=col, edgecolor="white",
                     lw=0.5, zorder=4)
    ax_q.axhline(0, color="0.3", lw=0.8)
    ax_q.set_xlabel("Quality proxy (dB)")
    ax_q.set_ylabel("$\\Delta$RMSE (%, \u2193)")
    ax_q.set_title("(b) Deep networks, decimate", loc="left")

    fig.tight_layout(w_pad=1.0)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, bbox_inches="tight")
    print(f"-> {a.out}", flush=True)


if __name__ == "__main__":
    main()
