#!/usr/bin/env python
"""Compute a robust empirical spectral-quality proxy for every dataset.

The benchmark corpus does not consistently provide dark spectra, replicate acquisitions,
or a known noise-only region, so this is deliberately not called an instrument SNR.  For
each raw spectrum x, the proxy is

    20 log10((q95(x) - q05(x)) / sigma_hf)

where sigma_hf = MAD(diff(x)) / (0.67448975 * sqrt(2)).  The dataset value is the median
over spectra.  The first-difference scaling is the standard Gaussian-noise correction;
MAD makes the estimate less sensitive to Raman peaks and cosmic-ray spikes.

The script reads the seed-0 processed split cache.  Target 0 is used once per dataset,
and its train and test partitions are combined, avoiding duplication in multi-target data.
Those cached frames contain the raw spectral channels plus a final target column.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
from pathlib import Path

import numpy as np

MAD_NORMAL = 0.6744897501960817
METHOD = "median_robust_dynamic_range_over_first_difference_mad_db"


def _read_spectra(path: Path) -> np.ndarray:
    with path.open("rb") as handle:
        frame = pickle.load(handle)
    if not hasattr(frame, "columns") or not hasattr(frame, "to_numpy"):
        raise TypeError(f"Expected a table-like cached frame in {path}, got {type(frame).__name__}")
    feature_columns = [column for column in frame.columns if column != "target"]
    return frame[feature_columns].to_numpy(dtype=np.float64, copy=False)


def spectrum_quality_db(spectra: np.ndarray) -> np.ndarray:
    """Return one robust quality value per spectrum, omitting invalid/flat rows."""
    amplitude = np.nanpercentile(spectra, 95, axis=1) - np.nanpercentile(spectra, 5, axis=1)
    differences = np.diff(spectra, axis=1)
    difference_median = np.nanmedian(differences, axis=1, keepdims=True)
    difference_mad = np.nanmedian(np.abs(differences - difference_median), axis=1)
    noise_sigma = difference_mad / (MAD_NORMAL * math.sqrt(2.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        quality = 20.0 * np.log10(amplitude / noise_sigma)
    return quality[np.isfinite(quality) & (amplitude > 0) & (noise_sigma > 0)]


def compute_dataset(cache_dir: Path, dataset_id: str, max_spectra: int) -> dict[str, float | int | str]:
    split_dir = cache_dir / "datasets_processed" / "seed_0"
    paths = [split_dir / f"{dataset_id}_0_{split}.pkl" for split in ("train", "test")]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing cached split(s): {', '.join(missing)}")
    spectra = np.concatenate([_read_spectra(path) for path in paths], axis=0)
    n_total = len(spectra)
    if n_total > max_spectra:
        # Deterministic coverage across the stored order; this is descriptive, not inferential.
        spectra = spectra[np.linspace(0, n_total - 1, max_spectra, dtype=int)]
    values = spectrum_quality_db(spectra)
    if not len(values):
        raise ValueError(f"No finite, non-flat spectra for {dataset_id}")
    return {
        "spectral_quality_proxy_db": round(float(np.median(values)), 6),
        "spectral_quality_proxy_iqr_db": round(
            float(np.percentile(values, 75) - np.percentile(values, 25)), 6
        ),
        "spectral_quality_n_spectra": int(len(values)),
        "spectral_quality_n_total": int(n_total),
        "spectral_quality_method": METHOD,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", default="configs/dataset_metadata.json")
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-spectra", type=int, default=10_000)
    args = parser.parse_args()

    metadata_path = Path(args.metadata)
    metadata = json.loads(metadata_path.read_text())
    failures: dict[str, str] = {}
    for dataset_id, entry in metadata.items():
        try:
            result = compute_dataset(Path(args.cache_dir), dataset_id, args.max_spectra)
            entry.update(result)
            print(f"{dataset_id:48s} {result['spectral_quality_proxy_db']:9.3f} dB")
        except (FileNotFoundError, TypeError, ValueError) as error:
            failures[dataset_id] = str(error)
            print(f"WARNING {dataset_id}: {error}")

    if failures:
        raise SystemExit(f"Refusing partial output: {len(failures)} dataset(s) failed")
    Path(args.output).write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(f"Written: {args.output} ({len(metadata)} datasets)")


if __name__ == "__main__":
    main()
