#!/usr/bin/env python
"""Example spectra for the spectral-quality figure of the ESI (``scripts/plot_quality_proxy.py``).

For each given dataset, reads the seed-0 split cache as ``compute_spectral_quality.py`` does (target
0, train and test combined), computes the per-spectrum quality proxy with the same function, and
keeps the one spectrum whose proxy is closest to the dataset's median, so the example is typical of
its dataset. Run where the dataset cache is; the output is small and is published.

    python scripts/extract_quality_examples.py --cache-dir .cache/raman_bench \\
        --datasets sugar_mixtures_low_snr sugar_mixtures_high_snr succinic_acid_species \\
        --out results/spectral_quality/example_spectra.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compute_spectral_quality import _read_spectra, spectrum_quality_db  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = []
    for i, ds in enumerate(a.datasets, 1):
        paths = [a.cache_dir / "datasets_processed" / "seed_0" / f"{ds}_0_{s}.pkl" for s in ("train", "test")]
        frame = pd.read_pickle(paths[0])
        shift = np.array([float(c) for c in frame.columns if c != "target"])
        spectra = np.concatenate([_read_spectra(p) for p in paths], axis=0)
        # same proxy per spectrum; spectra that the proxy drops (flat, non-finite) are never chosen
        amp = np.nanpercentile(spectra, 95, axis=1) - np.nanpercentile(spectra, 5, axis=1)
        d = np.diff(spectra, axis=1)
        mad = np.nanmedian(np.abs(d - np.nanmedian(d, axis=1, keepdims=True)), axis=1)
        q = 20.0 * np.log10(amp / (mad / (0.6744897501960817 * np.sqrt(2.0))))
        valid = spectrum_quality_db(spectra)
        assert np.allclose(np.sort(q[np.isfinite(q)]), np.sort(valid)), ds
        med = float(np.median(valid))
        k = int(np.nanargmin(np.abs(q - med)))
        rows.append(pd.DataFrame({"dataset": ds, "proxy_dataset_median_db": med, "proxy_spectrum_db": q[k],
                                  "n_spectra": len(valid), "raman_shift": shift, "intensity": spectra[k]}))
        print(f"[{i}/{len(a.datasets)}] {ds}: {len(valid)} spectra, median {med:.1f} dB, chosen spectrum {q[k]:.1f} dB",
              flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(rows).to_csv(a.out, index=False)
    print(f"-> {a.out}", flush=True)


if __name__ == "__main__":
    main()
