"""Add entries to ``configs/dataset_metadata.json`` for datasets it does not hold yet.

The 77 entries there came from raman_bench_paper's ``scripts/dataset_stats.py`` (fields) and
``scripts/compute_spectral_quality.py`` (the spectral-quality proxy). The benchmark from the
RamanBench v1 target list (``configs/datasets/benchmark_funnel.json``) adds datasets that are not
in that snapshot; this script computes the same fields for them from raman_data, as
``dataset_stats.py`` does when it loads from the original source, and the proxy with
``compute_spectral_quality.spectrum_quality_db`` on at most ``--max-spectra`` evenly spaced spectra.
Existing entries are never changed.

    python scripts/add_dataset_metadata.py chlorinated_samples cspp_serum_metabolites locust_phase_hemolymph
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from compute_spectral_quality import METHOD, spectrum_quality_db

REPO_ROOT = Path(__file__).resolve().parents[1]
MIN_SAMPLES_PER_CLASS = 9  # dataset_stats.py, RamanBench's splitting default


def entry(dataset_id: str, max_spectra: int = 10_000) -> dict:
    import raman_data
    from raman_data import datasets as D
    from raman_data.types import TASK_TYPE

    ds = raman_data.raman_data(dataset_id)
    info = D.get_dataset_info(dataset_id)
    rs = np.asarray(ds.raman_shifts, dtype=float)
    tg = np.asarray(ds.targets)
    n_samples, n_classes, filtered = int(ds.n_spectra), None, False
    if ds.task_type == TASK_TYPE.Classification:
        labels, counts = np.unique(tg.ravel(), return_counts=True)
        keep = labels[counts >= MIN_SAMPLES_PER_CLASS]
        n_classes = int(len(keep))
        mask = np.isin(tg.ravel(), keep)
        if mask.sum() < len(mask):
            filtered, n_samples = True, int(mask.sum())
    names = ds.target_names
    names = [names] if isinstance(names, str) else list(names or [])
    X = np.asarray(ds.spectra, dtype=np.float64)
    n_total = len(X)
    if n_total > max_spectra:
        X = X[np.linspace(0, n_total - 1, max_spectra, dtype=int)]
    q = spectrum_quality_db(X)
    return {
        "classes_filtered": filtered, "dataset_id": dataset_id, "display_name": info.name,
        "domain": info.application_type.name, "freq_max": float(rs.max()), "freq_min": float(rs.min()),
        "freq_range": float(rs.max() - rs.min()), "license": info.license or None, "n_classes": n_classes,
        "n_features": int(len(rs)), "n_samples": n_samples, "n_targets": 1 if tg.ndim == 1 else int(tg.shape[1]),
        "resolution": round(float(np.mean(np.abs(np.diff(rs)))), 2), "short_name": info.short_name or info.name,
        "spectral_quality_method": METHOD, "spectral_quality_n_spectra": int(len(q)),
        "spectral_quality_n_total": int(n_total),
        "spectral_quality_proxy_db": round(float(np.median(q)), 6),
        "spectral_quality_proxy_iqr_db": round(float(np.percentile(q, 75) - np.percentile(q, 25)), 6),
        "target_names": names, "task_type": ds.task_type.name,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--metadata", type=Path, default=REPO_ROOT / "configs/dataset_metadata.json")
    a = ap.parse_args()
    md = json.loads(a.metadata.read_text())
    assert not set(a.datasets) & set(md), f"already present: {sorted(set(a.datasets) & set(md))}"
    for i, d in enumerate(a.datasets, 1):
        md[d] = entry(d)
        print(f"[{i}/{len(a.datasets)}] {d}: {md[d]['n_samples']} spectra, {md[d]['n_features']} channels, "
              f"{md[d]['task_type']}, quality {md[d]['spectral_quality_proxy_db']:.1f} dB", flush=True)
    a.metadata.write_text(json.dumps(md, indent=2, sort_keys=True) + "\n")  # the file's own format
    print(f"{len(a.datasets)} entries added -> {a.metadata} ({len(md)} datasets)", flush=True)


if __name__ == "__main__":
    main()
