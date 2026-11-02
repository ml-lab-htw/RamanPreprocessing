#!/usr/bin/env python
r"""Compute dataset meta-features for the recipe-selector experiment (v3 set; the published
file is results/descriptor_selector/meta_features_v3.csv).

EXPLORATORY / NOT YET VALIDATED. Feeds scripts/analyze_recipe_selector.py, which tries to learn
an interpretable decision tree mapping a dataset's meta-features (computed here, from the RAW
unpreprocessed spectra -- i.e. the ``none`` recipe's representation, so meta-features never
assume a preprocessing choice has already been made) to which of the 23 primary-analysis recipes
performs best on that (dataset, target). Not integrated into the paper.

One row per (dataset, target_idx) already present in ``within_cell_ranks.csv`` (i.e. whatever
scope ``analyze_prep_effects.py`` was last run against -- pilot or full grid, whichever exists).
X is shared across all targets of the same dataset, so each dataset's spectra are loaded from
RamanBench ONCE and reused for every target_idx.

Three feature families, all at FULL wavenumber resolution -- no channel decimation (see "History"
below for why an earlier version decimated to 200 channels, and why that was reverted):

1. **pymfe** (``general``, ``statistical``, ``info-theory`` groups; ``mean``/``sd`` summaries;
   excludes pymfe's far more expensive ``model-based``/``complexity``/``concept``/``itemset``/
   ``clustering`` groups). Generic, domain-agnostic tabular meta-features -- pymfe doesn't know
   these are spectra.
2. **Raman-specific** (``_raman_specific_features``): peak count/prominence/width (via
   ``scipy.signal.find_peaks``/``peak_widths`` on the mean spectrum), dynamic range, a
   first-difference-based high-frequency-noise proxy and SNR proxy, and a crude baseline-drift
   estimate (endpoint difference over dynamic range) -- computed directly on the full-resolution
   mean spectrum, since these ARE meant to capture exactly the fine-grained, resolution-dependent
   structure (channel-to-channel noise, peak sharpness) that motivated dropping the decimation.
   Also merges in dataset_metadata.json's already-computed, domain-verified
   ``spectral_quality_proxy_db`` (same "median robust dynamic range over first-difference MAD, in
   dB" methodology used elsewhere in this repo -- reused rather than reimplemented) plus
   ``freq_min``/``freq_max``/``freq_range``/``resolution``/``n_classes``.
3. **Preprocessing-change probes** (``_preprocessing_change_features``, added 2026-09-29):
   how much do baseline correction / SG smoothing / a first derivative / SNV / MSC actually
   change THIS dataset's own spectra, measured directly on X -- no labels, no model fitting, no
   relationship to the recipe-effect grid. This is deliberately NOT "does recipe R help the
   downstream model" (that needs labels, and using it as an input to predict "which recipe helps
   the downstream model" would be circular); it is purely a property of the transform, so it is
   legitimately a-priori. Uses the same standalone building-block functions
   (``raman_bench.preprocessing.raman_preprocessing``) the primary-analysis recipes are built
   from, at their own documented defaults.

Spectra are subsampled to ``--max-samples`` rows (default 2000, seeded) -- this is a much milder
compromise than channel decimation: a random row subsample preserves the underlying distribution
unbiased, whereas decimating channels deterministically destroys specific fine-grained spectral
structure. Still a real (if lesser) information-loss choice, not claimed to be free.

History -- why channel decimation was tried, then reverted: an earlier version of this script
decimated to <=200 evenly-spaced channels, because a real run against ``bioprocess_substrates``
(p=1870) appeared to hang inside pymfe's combined ``mfe.extract()`` call (>20 minutes, no result).
Investigating further (rather than just keeping the decimation workaround) found the true cause:
requesting all three pymfe groups in ONE ``MFE(groups=[...])`` call has a real, large (>5x)
interaction-overhead blowup versus calling each group SEPARATELY and merging results (measured on
this exact dataset: 'general' 0.5s + 'info-theory' 26s + 'statistical' 201s = ~227s run
separately, versus >1200s and still not finished when requested together). This script now always
calls pymfe once per group, which fixes the actual bug -- so full wavenumber resolution no longer
needs the decimation workaround at all.

Standalone:
    python scripts/compute_meta_features.py --results-root results
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

MFE_GROUPS = ["general", "statistical", "info-theory"]
MFE_SUMMARY = ["mean", "sd"]

# Per dataset_id, merged into every target_idx row -- already-computed, domain-verified Raman
# properties this repo maintains elsewhere (configs/dataset_metadata.json), not recomputed here.
DATASET_METADATA_FIELDS = [
    "freq_min", "freq_max", "freq_range", "resolution",
    "spectral_quality_proxy_db", "n_classes",
]


def _load_dataset_metadata(path: Path) -> dict:
    return json.loads(path.read_text())


def _resolve_key(key: str, dataset_ids: list[str]) -> tuple[str, int]:
    """"<dataset_id>_<target_idx>" -> (dataset_id, target_idx), matching against the known
    dataset_id set (config keys can themselves contain underscores, so a naive rsplit is unsafe
    -- same reasoning as analyze_prep_effects._dataset_id_from_key, but that helper needs
    target_idx as an already-known input; here we only have the combined key)."""
    # Pipeline-A keys use one underscore ("<id>_<t>"), Pipeline-B (Study 1 k-fold) keys two
    # ("<id>__<t>"). Try the double separator first so "<id>__<t>" never parses as "<id>_" + "_<t>".
    candidates = []
    for sep in ("__", "_"):
        candidates += [(d, sep) for d in dataset_ids if key.startswith(d + sep)
                       and key[len(d) + len(sep):].isdigit()]
    if not candidates:
        raise ValueError(f"key {key!r} does not match any known dataset_id + '_'/'__' + target_idx")
    # Longest dataset_id match wins (handles one dataset_id being a prefix of another).
    dataset_id, sep = max(candidates, key=lambda c: len(c[0]))
    target_idx = int(key[len(dataset_id) + len(sep):])
    return dataset_id, target_idx


def _pymfe_features(X: np.ndarray, y: np.ndarray) -> dict:
    """Each pymfe group computed and extracted SEPARATELY, then merged -- see module docstring's
    "History" section for why (a real >5x interaction blowup when groups are requested together
    in one MFE(groups=[...]) call, not just a slow-but-linear cost)."""
    from pymfe.mfe import MFE

    feat = {}
    for group in MFE_GROUPS:
        mfe = MFE(groups=[group], summary=MFE_SUMMARY)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # pymfe warns on singular per-class covariance --
                                              # expected given highly collinear Raman channels.
            mfe.fit(X, y)
            names, values = mfe.extract()
        feat.update(zip(names, values))
    return feat


def _preprocessing_change_features(X: np.ndarray) -> dict:
    """Label-free, non-circular probe: how much does each BUILDING-BLOCK preprocessing
    operation actually change this dataset's own spectra, measured directly on X with no
    labels, no model fitting, and no relationship to the recipe-effect grid (Study 1/2). This is
    NOT "does recipe R help the downstream model" (that needs labels and IS the thing Idea 1
    tries to predict -- using it as an input would be circular); it is purely a property of the
    transform applied to this dataset's own spectra, so it is legitimately a-priori.

    Uses the same standalone building-block functions
    (raman_bench.preprocessing.raman_preprocessing) the primary-analysis recipes are built from,
    at their own documented defaults (the same defaults stated at first use in the paper's
    theoretical-framework section) -- not a reimplementation. One representative operation per
    mechanism (baseline correction, SG smoothing, a first derivative, SNV, MSC), not all 23 full
    recipe combinations.

    Two kinds of magnitude metric per operation, both label-free and cheap (NOT a full pymfe
    re-extraction before/after -- that would be 5 ops x 2 x up to ~230s per pymfe pass, far too
    expensive for what's meant to be a cheap a-priori probe):
      - raw-space: mean relative L2 change and mean cosine dissimilarity (1 - cosine similarity)
        between original and transformed spectra. Relative L2 is large for anything that rescales
        (e.g. SNV) more or less by construction; cosine dissimilarity captures a shape change
        independent of scale, so it is the more comparable one across scale-changing vs.
        scale-preserving operations.
      - meta-feature-space: the delta (new - orig) in a small set of cheap, interpretable
        descriptors -- skewness, kurtosis (via scipy.stats, not a full pymfe pass), and the
        `_raman_specific_features` set (dynamic range, HF-noise/SNR proxy, peak count/prominence/
        width, baseline drift) -- computed on the ORIGINAL vs. TRANSFORMED mean spectrum. This is
        the more directly interpretable signal (e.g. "does baseline correction actually reduce
        this dataset's own baseline-drift number a lot"), suggested by the user as a sharper
        alternative to raw-space distance alone.
    """
    from scipy.stats import kurtosis as _kurtosis
    from scipy.stats import skew as _skew

    from raman_bench.preprocessing.raman_preprocessing import (
        baseline_correction_asls, denoise_savgol, multiplicative_scatter_correction_fit,
        multiplicative_scatter_correction_transform, savgol_derivative, snv,
    )

    def _raw_space_change(X_orig: np.ndarray, X_new: np.ndarray) -> tuple[float, float]:
        diff_norm = np.linalg.norm(X_new - X_orig, axis=1)
        orig_norm = np.linalg.norm(X_orig, axis=1)
        rel_l2 = float(np.mean(diff_norm / (orig_norm + 1e-12)))
        dot = np.sum(X_new * X_orig, axis=1)
        new_norm = np.linalg.norm(X_new, axis=1)
        cos_sim = dot / (orig_norm * new_norm + 1e-12)
        cos_dissim = float(np.mean(1.0 - cos_sim))
        return rel_l2, cos_dissim

    def _meta_space_change(X_orig: np.ndarray, X_new: np.ndarray) -> dict:
        orig_raman = _raman_specific_features(X_orig.mean(axis=0))
        new_raman = _raman_specific_features(X_new.mean(axis=0))
        delta = {f"d_{k}": new_raman[k] - orig_raman[k] for k in orig_raman}
        delta["d_skewness_mean"] = float(np.mean(_skew(X_new, axis=0))
                                          - np.mean(_skew(X_orig, axis=0)))
        delta["d_kurtosis_mean"] = float(np.mean(_kurtosis(X_new, axis=0))
                                          - np.mean(_kurtosis(X_orig, axis=0)))
        return delta

    ops = {
        "bc": lambda x: baseline_correction_asls(x),
        "sg": lambda x: denoise_savgol(x),
        "deriv": lambda x: savgol_derivative(x),
        "snv": lambda x: snv(x),
        "msc": lambda x: multiplicative_scatter_correction_transform(
            x, multiplicative_scatter_correction_fit(x)),
    }
    feat = {}
    for name, op in ops.items():
        try:
            X_new = op(X)
            rel_l2, cos_dissim = _raw_space_change(X, X_new)
            meta_delta = _meta_space_change(X, X_new)
        except Exception as e:  # noqa: BLE001 -- diagnostic feature, one failure (e.g. a
                                 # degenerate solve) must not abort the whole run; NaN is the
                                 # correct "not defined for this dataset" signal, same as pymfe's
                                 # own singular-covariance NaNs.
            print(f"    [warn] preprocessing-change probe {name!r} failed: {e}")
            rel_l2, cos_dissim = np.nan, np.nan
            meta_delta = {}
        feat[f"change_{name}_rel_l2"] = rel_l2
        feat[f"change_{name}_cos_dissim"] = cos_dissim
        for k, v in meta_delta.items():
            feat[f"change_{name}_{k}"] = v
    return feat


def _raman_specific_features(mean_spectrum: np.ndarray) -> dict:
    """Cheap, full-resolution, Raman-motivated meta-features on the (subsample-)mean spectrum --
    the extension point "prepare for more Raman-specific meta features" asked for. Deliberately
    simple/interpretable first pass, not a claim of completeness; add more here as candidates
    come up (e.g. a proper baseline-curvature estimate, a fingerprint-vs-highwavenumber energy
    ratio once a verified physical axis is available).
    """
    from scipy.signal import find_peaks, peak_widths

    spec = np.asarray(mean_spectrum, dtype=float)
    dynamic_range = float(spec.max() - spec.min())
    first_diff = np.diff(spec)
    hf_noise_mad = float(np.median(np.abs(first_diff - np.median(first_diff))))
    snr_proxy = dynamic_range / (hf_noise_mad + 1e-12)

    peaks, props = find_peaks(spec, prominence=max(dynamic_range * 0.02, 1e-12))
    n_peaks = int(len(peaks))
    mean_prominence = float(np.mean(props["prominences"])) if n_peaks else 0.0
    if n_peaks:
        widths = peak_widths(spec, peaks)[0]
        mean_width = float(np.mean(widths))
    else:
        mean_width = 0.0
    baseline_drift = float(abs(spec[-1] - spec[0]) / (dynamic_range + 1e-12))

    return {
        "raman_dynamic_range": dynamic_range,
        "raman_hf_noise_mad": hf_noise_mad,
        "raman_snr_proxy": snr_proxy,
        "raman_n_peaks": n_peaks,
        "raman_mean_peak_prominence": mean_prominence,
        "raman_mean_peak_width": mean_width,
        "raman_baseline_drift": baseline_drift,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", default=str(REPO_ROOT / "results"))
    ap.add_argument("--cell-ranks", default=None,
                     help="Path to within_cell_ranks.csv (default: <results-root>/analysis/"
                          "within_cell_ranks.csv)")
    ap.add_argument("--dataset-metadata", default=str(REPO_ROOT / "configs" / "dataset_metadata.json"))
    ap.add_argument("--max-samples", type=int, default=2000,
                     help="Row subsample cap (seeded) -- see module docstring for why this is "
                          "kept (unlike the reverted channel decimation).")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--regression-bins", type=int, default=5,
                     help="Quantile bins for a regression target in pymfe's supervised features")
    ap.add_argument("--workers", type=int, default=1,
                     help="Datasets computed in parallel (one process each)")
    ap.add_argument("--out", default=None, help="Default: <results-root>/analysis/meta_features.csv")
    args = ap.parse_args()

    results_root = Path(args.results_root)
    out_dir = results_root / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) if args.out else out_dir / "meta_features.csv"

    cell_ranks_path = Path(args.cell_ranks) if args.cell_ranks else out_dir / "within_cell_ranks.csv"
    if not cell_ranks_path.is_file():
        raise SystemExit(f"{cell_ranks_path} not found -- run analyze_prep_effects.py first.")
    cells = pd.read_csv(cell_ranks_path)
    keys = cells[["key", "task_type"]].drop_duplicates()
    print(f"{len(keys)} (dataset, target) keys in scope, from {cell_ranks_path}")

    dataset_metadata = _load_dataset_metadata(Path(args.dataset_metadata))
    dataset_ids = list(dataset_metadata)
    keys["dataset_id_target"] = keys["key"].apply(lambda k: _resolve_key(k, dataset_ids))
    keys["dataset_id"] = keys["dataset_id_target"].apply(lambda t: t[0])
    keys["target_idx"] = keys["dataset_id_target"].apply(lambda t: t[1])
    keys = keys.drop(columns=["dataset_id_target"])

    # Resume: keys already in --out are kept and not recomputed (the run writes after every
    # dataset, so an interrupted run loses at most the datasets in flight).
    done_rows = []
    if out_path.is_file():
        prev = pd.read_csv(out_path)
        done_rows = prev.to_dict("records")
        keys = keys[~keys["key"].isin(set(prev["key"]))]
        print(f"Resuming: {len(prev)} key(s) already in {out_path}, {len(keys)} left")

    jobs = [(dataset_id, sub[["key", "target_idx", "task_type"]].to_dict("records"),
             dataset_metadata.get(dataset_id, {}), args.max_samples, args.seed,
             args.regression_bins)
            for dataset_id, sub in keys.groupby("dataset_id")]
    rows = list(done_rows)
    if args.workers <= 1:
        results = (_dataset_rows(*job) for job in jobs)
        for new_rows in results:
            rows.extend(new_rows)
            _write(rows, out_path)
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(_dataset_rows, *job): job[0] for job in jobs}
            for fut in as_completed(futures):
                try:
                    rows.extend(fut.result())
                except Exception as exc:  # one bad dataset must not lose the others
                    print(f"[{futures[fut]}] FAILED: {exc!r}", flush=True)
                    continue
                _write(rows, out_path)

    if not rows:
        raise SystemExit("No meta-features computed -- check dataset loading above.")
    out = _write(rows, out_path)
    print(f"\nWritten: {out_path} ({len(out)} rows, {out.shape[1] - len(ID_COLS)} meta-features)")


ID_COLS = ["key", "dataset_id", "target_idx", "task_type", "n_samples_used", "n_channels_used"]


def _write(rows: list[dict], out_path: Path) -> pd.DataFrame:
    out = pd.DataFrame(rows)
    out = out[ID_COLS + [c for c in out.columns if c not in ID_COLS]]
    out.to_csv(out_path, index=False)
    return out


def _dataset_rows(dataset_id: str, targets: list[dict], dsmeta: dict, max_samples: int,
                  seed: int, regression_bins: int) -> list[dict]:
    """Meta-feature rows for every in-scope target of one dataset (one process per dataset)."""
    import time

    from raman_bench.benchmark import RamanBenchmark

    bench = RamanBenchmark(dataset_names_classification=[], dataset_names_regression=[])
    print(f"[{dataset_id}] loading...", flush=True)
    dataset = bench._load_raman_dataset(dataset_id)
    if dataset is None:
        print(f"[{dataset_id}] FAILED to load -- skipping {len(targets)} target(s)", flush=True)
        return []
    dsmeta_feat = {f"meta_{f}": dsmeta.get(f) for f in DATASET_METADATA_FIELDS}

    rows = []
    for row in targets:
        target_idx = int(row["target_idx"])
        df = dataset.to_dataframe(target_idx)
        # The rows the benchmark itself trains on: no missing label, no NaN spectral value
        # (raman_bench.experiment_utils.prepare_task_dataframe drops both before any split).
        df = df[df.iloc[:, -1].notna() & df.iloc[:, :-1].notna().all(axis=1)]
        if len(df) > max_samples:
            df = df.sample(n=max_samples, random_state=seed)
        X = df.iloc[:, :-1].to_numpy(dtype=float)
        y = df.iloc[:, -1].to_numpy()
        if row["task_type"] == "regression":
            # pymfe's supervised features treat y as class labels; a continuous target would
            # make every distinct value its own class. Quantile-bin it for pymfe only.
            y = pd.qcut(pd.Series(y.astype(float)), q=regression_bins, labels=False,
                        duplicates="drop").to_numpy()

        t0 = time.time()
        feat = _pymfe_features(X, y)
        feat.update(_raman_specific_features(X.mean(axis=0)))
        feat.update(_preprocessing_change_features(X))
        feat.update(dsmeta_feat)
        feat.update({"key": row["key"], "dataset_id": dataset_id,
                     "target_idx": target_idx, "task_type": row["task_type"],
                     "n_samples_used": len(df), "n_channels_used": X.shape[1]})
        rows.append(feat)
        n_nan = sum(1 for v in feat.values() if isinstance(v, float) and np.isnan(v))
        print(f"[{dataset_id}] target {target_idx}: {len(feat)} features, "
              f"{n_nan} NaN, {time.time() - t0:.1f}s", flush=True)
    return rows


if __name__ == "__main__":
    main()
