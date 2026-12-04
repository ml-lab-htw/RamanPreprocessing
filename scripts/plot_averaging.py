#!/usr/bin/env python
"""ESI figure of the two averaging checks (Spectral quality section).

Both panels show the same contrast: the RMSE of a model trained on averaged spectra against that of
the model trained on the single spectra with its predictions averaged over the same spectra, both
scored on the same averaged unit. As % RMSE (the paper's measure): 100 (exp(-x) - 1) for the analyses'
x = log(RMSE predictions averaged / RMSE spectra averaged); positive = averaging the spectra is worse.

  (a) replicate spectra of one instrument (``analyze_replicate_averaging.py``, ``benefit_log``):
      per model family, the median over the (model, recipe, target) cells of the 10 primary-tier
      datasets with a dataset-clustered 95% bootstrap interval, computed by the analysis's own
      ``_aggregate``; "All models" reproduces the summary's headline and interval (asserted).
  (b) spectra of one sample from N instruments (``analyze_cross_instrument_averaging.py``,
      ``spec_vs_pred_N``): per model family the median over (model, recipe, target) cells, as the
      analysis's ``by_model_family.csv``; three targets of one mixture design, so no intervals.

    python scripts/plot_averaging.py --config configs/dataset_specific_ablation/replicate_averaging_snr_scaffold.json
"""
from __future__ import annotations

import argparse
import binascii
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import plot_style  # noqa: E402
from analyze_replicate_averaging import _aggregate  # noqa: E402

LABEL = {"Chemometric": "Chemometric", "Kernel methods": "SVM", "Tree ensembles": "Tree ensembles",
         "Deep learning": "Deep networks", "Tabular foundation": "TFMs"}
N_INSTRUMENTS = (2, 4, 8)


def pct(x):
    """% RMSE of averaged spectra against averaged predictions from the log ratio x."""
    return 100.0 * (np.exp(-np.asarray(x, dtype=float)) - 1.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "configs/dataset_specific_ablation/replicate_averaging_snr_scaffold.json", help="replicate-averaging scaffold (primary-tier datasets)")
    ap.add_argument("--replicate-dir", type=Path, default=REPO_ROOT / "results/spectral_quality/replicate_averaging/analysis")
    ap.add_argument("--cross-dir", type=Path, default=REPO_ROOT / "results/spectral_quality/cross_instrument_averaging/analysis")
    ap.add_argument("--n-bootstrap", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results/paper_figures/averaging.pdf")
    a = ap.parse_args()
    primary = set(json.loads(a.config.read_text())["primary_tier_datasets"])

    # (a) replicate averaging, per dataset, then the median over datasets
    c = pd.read_csv(a.replicate_dir / "cells.csv")
    c = c[c["tier"].eq("primary")]
    assert set(c["dataset"]) == primary, sorted(set(c["dataset"]) ^ primary)
    rows = []
    for fam in ["All models"] + plot_style.FAMILY_ORDER:
        sub = c if fam == "All models" else c[c["model_family"].eq(fam)]
        if sub.empty:
            continue
        # the summary's seed key for all models, so its interval is reproduced exactly
        key = "main|primary|all|benefit_log" if fam == "All models" else f"main|primary|{fam}|benefit_log"
        r = _aggregate(sub, "benefit_log", a.n_bootstrap, key)
        rows.append((fam, r["median"], r["ci_lo"], r["ci_hi"], r["n_datasets"]))
        print(f"(a) {fam}: median log ratio {r['median']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] "
              f"({pct(r['median']):+.1f}% RMSE) over {r['n_datasets']} datasets", flush=True)
    summ = pd.read_csv(a.replicate_dir / "summary.csv")
    head = summ[(summ.run == "main") & (summ.tier == "primary") & (summ.recipe == "all") & (summ.measure == "benefit_log")].iloc[0]
    assert np.allclose(rows[0][1:4], head[["median", "ci_lo", "ci_hi"]].astype(float)), (rows[0], head.to_dict())

    # (b) cross-instrument averaging over N instruments
    fam_tab = pd.read_csv(a.cross_dir / "by_model_family.csv").set_index(["model_family", "measure"])["median"]
    all_tab = pd.read_csv(a.cross_dir / "summary.csv").query("run == 'main'").set_index("measure")["median"]
    fams_b = [f for f in plot_style.FAMILY_ORDER if (f, "spec_vs_pred_2") in fam_tab.index]

    plot_style.apply()
    ylabel = "$\\Delta$RMSE (%, \u2193)"
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(plot_style.ESI_WIDTH, 2.6), sharey=True,
                                     gridspec_kw={"width_ratios": [1, 1.15]})
    xa = np.arange(len(rows))
    for xi, (fam, m, lo, hi, n) in zip(xa, rows):
        col = "black" if fam == "All models" else plot_style.FAMILY_COLORS[fam]
        excl = lo > 0 or hi < 0
        ax_a.plot([xi, xi], pct([lo, hi]), color=col, lw=1.2)
        ax_a.plot(xi, pct(m), "o", ms=5, color=col, mfc=col if excl else "white", mew=1.2)
    ax_a.set_xticks(xa, [LABEL.get(f, f).replace(" ", "\n") for f, *_ in rows])
    ax_a.set_xlim(-0.5, len(rows) - 0.5)
    ax_a.axhline(0, color="0.3", lw=0.8)
    ax_a.set_ylabel(ylabel)
    ax_a.set_title("(a) Replicate spectra, one instrument", loc="left")
    ax_a.grid(axis="x", visible=False)

    xs = np.array(N_INSTRUMENTS)
    for fam in fams_b:
        ax_b.plot(xs, pct([fam_tab[(fam, f"spec_vs_pred_{n}")] for n in xs]), "o-", ms=4, lw=1.2,
                  color=plot_style.FAMILY_COLORS[fam], label=LABEL[fam])
    ax_b.plot(xs, pct([all_tab[f"spec_vs_pred_{n}"] for n in xs]), "o-", ms=5, lw=2.0, color="black", label="All models")
    ax_b.axhline(0, color="0.3", lw=0.8)
    ax_b.set_xscale("log", base=2)
    ax_b.set_xticks(xs, [str(n) for n in xs])
    ax_b.minorticks_off()
    ax_b.set_xlabel("Instruments averaged per sample")
    ax_b.set_title("(b) One sample on several instruments", loc="left")
    ax_b.legend(frameon=False, fontsize=6.5, loc="upper left", ncol=1)
    for n in xs:
        print(f"(b) N={n}: all models {pct(all_tab[f'spec_vs_pred_{n}']):+.1f}% "
              + ", ".join(f"{LABEL[f]} {pct(fam_tab[(f, f'spec_vs_pred_{n}')]):+.1f}%" for f in fams_b), flush=True)

    fig.tight_layout()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, bbox_inches="tight")
    print(f"-> {a.out}", flush=True)


if __name__ == "__main__":
    main()
