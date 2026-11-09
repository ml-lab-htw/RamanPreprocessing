#!/usr/bin/env python
r"""Descriptor-selector meta-features (v4): general toolboxes combined with spectroscopy-specific descriptors.

Exploratory; reported in the ESI section on choosing a recipe from dataset descriptors (docs/studies.md, Descriptor selector). Adds five
families to the v3 set of scripts/compute_meta_features.py (pymfe general/statistical/info-theory,
seven mean-spectrum Raman features, label-free preprocessing-change probes); the selector merges
both files on ``key``.

1. ``ax_*`` spectral axis and data state: channel spacing in cm^-1, the width of the main grid's
   nine-channel SG window in cm^-1, coverage of the fingerprint (400-1800) and C-H stretch
   (2800-3100) regions, and whether the spectra arrive already normalised or baseline-corrected
   (share of negative values, spread of row means, norms and standard deviations).
2. ``sp_*`` spectroscopy descriptors, each tied to what a recipe step corrects:
   - scatter (MSC regression of every spectrum on the mean spectrum: spread of slope and offset,
     fit R^2), PC1 share and effective rank raw / after SNV / after the first derivative, and the
     median correlation between spectra under the same three representations;
   - baseline (AsLS at the main grid's lambda=1e5 on a subsample): baseline height relative to
     the spectrum, its curvature, how much its shape varies between spectra, and the share of
     the mean spectrum explained by a cubic;
   - noise (second-difference MAD): SNR distribution, noise relative to the row SD, the lag-1
     autocorrelation of the SG residual (near zero for white noise, high for noise already
     smoothed) and the high-frequency power share;
   - spikes: share of spectra with a median-filter residual above 12 robust SD (cosmic rays);
   - peaks on the baseline-corrected mean spectrum: count, density per 100 cm^-1, median FWHM in
     channels and in cm^-1, and FWHM relative to the SG windows (9 smoothing, 11 derivative).
3. ``c22m_*`` / ``c22s_*``: catch22 (Lubba et al. 2019, the canonical hctsa subset) on the mean
   spectrum and averaged over a subsample of single spectra; a spectrum is treated as a 1-D signal.
4. ``mfe2_*``: pymfe's ``landmarking``, ``model-based``, ``clustering`` and ``complexity`` groups,
   which v3 skipped, on a 20-component PCA of the standardised raw spectra (complexity on at most
   500 rows; it is quadratic in n).
5. ``sup_*`` supervised preprocessing probes, i.e. preprocessing-specific landmarkers: a cheap
   model fitted under eight transforms (raw, snv, msc, emsc, bc_snv, sg, sg_d1_snv, sg_d2_snv,
   built from RamanBench's own building blocks at the main grid's defaults) with fresh 3-fold
   shuffled CV (seed 2026, independent of the benchmark's folds). Classification: logistic
   regression on PCA-30 and kNN (k=5) on PCA-30, balanced accuracy. Regression: PLS (up to 10
   components) and kNN on PCA-30, R^2. Per probe model the eight scores are also normalised like
   the benchmark (best=1, median=0, floored at 0: ``*_norm``). These probes use the labels, as
   pymfe's supervised features and landmarkers do; they cost a few seconds per dataset, not the
   grid. Folds are per spectrum, so on the six subject-structured datasets the probe scores are
   optimistic in absolute terms; only their differences between transforms are used.

Run in the ``raman_bench`` conda env with catch22 on the path:
    pip install --target <dir> pycatch22
    PYTHONPATH=<dir> python scripts/compute_meta_features_v4.py --workers 6
"""
from __future__ import annotations

import os

# One BLAS thread per process: with --workers the default thread pools oversubscribe the cores
# (a 1716 x 534 SVD took 130 s that way).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

ID_COLS = ["key", "dataset_id", "target_idx", "task_type"]
SEED = 0
PROBE_SEED = 2026
BASELINE_ROWS = 100
CATCH22_ROWS = 100
PROBE_ROWS = 1000
MFE_ROWS = 1000
COMPLEXITY_ROWS = 500
TRANSFORMS = ["raw", "snv", "msc", "emsc", "bc_snv", "sg", "sg_d1_snv", "sg_d2_snv"]


def _subsample(n: int, k: int, seed: int = SEED) -> np.ndarray:
    return np.arange(n) if n <= k else np.sort(np.random.default_rng(seed).choice(n, k, replace=False))


def _axis_features(w: np.ndarray) -> dict:
    spacing = np.abs(np.diff(w))
    med = float(np.median(spacing)) if len(spacing) else np.nan
    lo, hi = float(np.min(w)), float(np.max(w))
    return {
        "ax_n_channels": len(w), "ax_spacing_cm": med,
        "ax_spacing_irregularity": float(np.std(spacing) / med) if med > 0 else np.nan,
        "ax_range_cm": hi - lo, "ax_sg9_window_cm": 9 * med,
        "ax_frac_fingerprint": float(np.mean((w >= 400) & (w <= 1800))),
        "ax_has_ch_stretch": float(np.any((w >= 2800) & (w <= 3100))),
    }


def _state_features(X: np.ndarray) -> dict:
    means, sds, norms = X.mean(axis=1), X.std(axis=1), np.linalg.norm(X, axis=1)

    def cv(v):
        return float(np.std(v) / (abs(np.mean(v)) + 1e-12))

    return {
        "ax_frac_negative": float(np.mean(X < 0)),
        "ax_row_mean_cv": cv(means), "ax_row_sd_cv": cv(sds), "ax_row_l2_cv": cv(norms),
        "ax_row_mean_over_sd": float(np.median(np.abs(means) / (sds + 1e-12))),
        "ax_log10_scale": float(np.log10(np.median(np.abs(X)) + 1e-12)),
        "ax_row_min_over_range": float(np.median(X.min(axis=1) / (np.ptp(X, axis=1) + 1e-12))),
    }


def _eff_rank(X: np.ndarray, k: int = 50) -> tuple[float, float]:
    """PC1 variance share and effective rank (exp entropy of the top-k eigenvalue shares), from
    the smaller of the two Gram matrices of at most 1000 rows."""
    Xc = X[_subsample(len(X), 1000)]
    Xc = Xc - Xc.mean(axis=0)
    G = Xc @ Xc.T if Xc.shape[0] < Xc.shape[1] else Xc.T @ Xc
    s = np.sort(np.clip(np.linalg.eigvalsh(G), 0, None))[::-1][:k]
    p = s / s.sum()
    return float(p[0]), float(np.exp(-(p * np.log(p + 1e-300)).sum()))


def _median_corr(X: np.ndarray, k: int = 200) -> float:
    Z = X[_subsample(len(X), k)]
    Z = (Z - Z.mean(axis=1, keepdims=True)) / (Z.std(axis=1, keepdims=True) + 1e-12)
    C = Z @ Z.T / Z.shape[1]
    return float(np.median(C[np.triu_indices(len(Z), 1)]))


def _spectroscopy_features(X: np.ndarray, w: np.ndarray) -> dict:
    from scipy.ndimage import median_filter
    from scipy.signal import find_peaks, peak_widths, savgol_filter

    from raman_bench.preprocessing.raman_preprocessing import (
        baseline_correction_asls, savgol_derivative, snv,
    )

    f = {}
    ref = X.mean(axis=0)
    # Scatter: x_i = a_i + b_i * ref.
    A = np.column_stack([np.ones_like(ref), ref])
    coef, *_ = np.linalg.lstsq(A, X.T, rcond=None)
    fit = (A @ coef).T
    r2 = 1 - ((X - fit) ** 2).sum(axis=1) / (((X - X.mean(axis=1, keepdims=True)) ** 2).sum(axis=1) + 1e-12)
    f["sp_msc_slope_cv"] = float(np.std(coef[1]) / (abs(np.mean(coef[1])) + 1e-12))
    f["sp_msc_offset_rel"] = float(np.std(coef[0]) / (np.std(ref) + 1e-12))
    f["sp_msc_r2_median"] = float(np.median(r2))
    f["sp_msc_r2_p10"] = float(np.percentile(r2, 10))
    reps = {"raw": X, "snv": snv(X)}
    try:
        reps["d1"] = savgol_derivative(X)
    except Exception:  # noqa: BLE001 -- too few channels for the window
        pass
    for name, R in reps.items():
        f[f"sp_pc1_share_{name}"], f[f"sp_eff_rank_{name}"] = _eff_rank(R)
        f[f"sp_corr_median_{name}"] = _median_corr(R)

    # Baseline on a subsample.
    Xs = X[_subsample(len(X), BASELINE_ROWS)]
    corrected = baseline_correction_asls(Xs)
    base = Xs - corrected
    ptp = np.ptp(Xs, axis=1) + 1e-12
    f["sp_baseline_ptp_ratio"] = float(np.median(np.ptp(base, axis=1) / ptp))
    f["sp_baseline_area_ratio"] = float(np.median(
        (base - base.min(axis=1, keepdims=True)).sum(axis=1)
        / ((Xs - Xs.min(axis=1, keepdims=True)).sum(axis=1) + 1e-12)))
    f["sp_baseline_curvature"] = float(np.median(
        np.abs(np.diff(base, 2, axis=1)).mean(axis=1) * base.shape[1] ** 2 / ptp))
    bn = base - base.mean(axis=1, keepdims=True)
    bn /= np.linalg.norm(bn, axis=1, keepdims=True) + 1e-12
    f["sp_baseline_shape_sd"] = float(np.mean(bn.std(axis=0)) * np.sqrt(bn.shape[1]))
    t = np.linspace(-1, 1, len(ref))
    poly = np.polyval(np.polyfit(t, ref, 3), t)
    f["sp_poly3_r2_mean"] = float(1 - ((ref - poly) ** 2).sum() / (((ref - ref.mean()) ** 2).sum() + 1e-12))

    # Noise.
    sigma = np.median(np.abs(np.diff(Xs, 2, axis=1) - np.median(np.diff(Xs, 2, axis=1), axis=1,
                                                                       keepdims=True)), axis=1)
    sigma = sigma / 0.6745 / np.sqrt(6) + 1e-12
    signal = np.percentile(corrected, 99, axis=1) - np.percentile(corrected, 1, axis=1)
    snr_db = 20 * np.log10(np.maximum(signal, 1e-12) / sigma)
    f["sp_snr_db_median"] = float(np.median(snr_db))
    f["sp_snr_db_iqr"] = float(np.subtract(*np.percentile(snr_db, [75, 25])))
    f["sp_noise_over_sd"] = float(np.median(sigma / (Xs.std(axis=1) + 1e-12)))
    win = min(11, Xs.shape[1] - (1 - Xs.shape[1] % 2))
    resid = Xs - savgol_filter(Xs, win, 3, axis=1)
    rc = resid - resid.mean(axis=1, keepdims=True)
    f["sp_resid_lag1_autocorr"] = float(np.median(
        (rc[:, 1:] * rc[:, :-1]).sum(axis=1) / ((rc ** 2).sum(axis=1) + 1e-12)))
    P = np.abs(np.fft.rfft(Xs - Xs.mean(axis=1, keepdims=True), axis=1)) ** 2
    f["sp_hf_power_share"] = float(np.median(P[:, P.shape[1] // 2:].sum(axis=1) / (P.sum(axis=1) + 1e-12)))

    # Spikes (cosmic rays): isolated residuals of a 5-point median filter.
    mres = Xs - median_filter(Xs, size=(1, 5), mode="nearest")
    mad = 1.4826 * np.median(np.abs(mres - np.median(mres, axis=1, keepdims=True)), axis=1) + 1e-12
    zmax = np.abs(mres).max(axis=1) / mad
    f["sp_frac_rows_spike"] = float(np.mean(zmax > 12))
    f["sp_log10_spike_z_median"] = float(np.log10(np.median(zmax) + 1e-12))

    # Peaks of the baseline-corrected mean spectrum.
    m = corrected.mean(axis=0)
    noise_m = float(np.median(sigma)) / np.sqrt(len(Xs))
    peaks, _ = find_peaks(m, prominence=max(5 * noise_m, 0.02 * np.ptp(m)))
    spacing = float(np.median(np.abs(np.diff(w))))
    f["sp_n_peaks"] = len(peaks)
    f["sp_peak_density_100cm"] = len(peaks) / (np.ptp(w) / 100) if np.ptp(w) > 0 else np.nan
    if len(peaks):
        fwhm = peak_widths(m, peaks, rel_height=0.5)[0]
        f["sp_fwhm_channels"] = float(np.median(fwhm))
        f["sp_fwhm_cm"] = float(np.median(fwhm) * spacing)
        f["sp_fwhm_over_sg9"] = float(np.median(fwhm) / 9)
        f["sp_fwhm_over_d11"] = float(np.median(fwhm) / 11)
        f["sp_frac_narrow_peaks"] = float(np.mean(fwhm < 5))
    else:
        for k in ["sp_fwhm_channels", "sp_fwhm_cm", "sp_fwhm_over_sg9", "sp_fwhm_over_d11",
                  "sp_frac_narrow_peaks"]:
            f[k] = np.nan
    return f


def _catch22_features(X: np.ndarray) -> dict:
    import pycatch22

    f = {}
    res = pycatch22.catch22_all(list(X.mean(axis=0)))
    f.update({f"c22m_{n}": v for n, v in zip(res["names"], res["values"])})
    vals = [pycatch22.catch22_all(list(r))["values"] for r in X[_subsample(len(X), CATCH22_ROWS)]]
    f.update({f"c22s_{n}": float(np.nanmean(v)) for n, v in zip(res["names"], np.array(vals).T)})
    return f


def _mfe2_features(X: np.ndarray, y: np.ndarray) -> dict:
    from pymfe.mfe import MFE
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    idx = _subsample(len(X), MFE_ROWS)
    Xp = PCA(n_components=min(20, len(idx) - 1, X.shape[1]), random_state=SEED).fit_transform(
        StandardScaler().fit_transform(X[idx]))
    yp = y[idx]
    f = {}
    for group in ["landmarking", "model-based", "clustering", "complexity"]:
        rows = _subsample(len(Xp), COMPLEXITY_ROWS) if group == "complexity" else np.arange(len(Xp))
        try:
            mfe = MFE(groups=[group], summary=["mean", "sd"], random_state=SEED)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mfe.fit(Xp[rows], yp[rows])
                names, values = mfe.extract()
            f.update({f"mfe2_{n}": v for n, v in zip(names, values)})
        except Exception as exc:  # noqa: BLE001 -- one group must not lose the others
            print(f"    [warn] pymfe {group}: {exc!r}", flush=True)
    return f


def _transform(name: str, X: np.ndarray) -> np.ndarray:
    from raman_bench.preprocessing import raman_preprocessing as rp

    if name == "raw":
        return X
    if name == "snv":
        return rp.snv(X)
    if name == "msc":
        return rp.multiplicative_scatter_correction_transform(X, rp.multiplicative_scatter_correction_fit(X))
    if name == "emsc":
        return rp.emsc_transform(X, rp.emsc_fit(X))
    if name == "bc_snv":
        return rp.snv(rp.baseline_correction_asls(X))
    if name == "sg":
        return rp.denoise_savgol(X)
    if name == "sg_d1_snv":
        return rp.snv(rp.savgol_derivative(X, deriv=1))
    if name == "sg_d2_snv":
        return rp.snv(rp.savgol_derivative(X, window_length=15, polyorder=3, deriv=2))
    raise ValueError(name)


def _probe_features(X: np.ndarray, y: np.ndarray, regression: bool, groups: np.ndarray | None = None) -> dict:
    """``groups`` (replicate or subject ids) makes the probes' 3-fold CV grouped, as the benchmark's
    folds are (``compute_fold_descriptors.py``); ``None`` keeps the
    shuffled per-spectrum folds of the original v4 run."""
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold, cross_val_score
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    idx = _subsample(len(X), PROBE_ROWS)
    X, y = X[idx], y[idx]
    groups = None if groups is None else groups[idx]
    n_pc = max(2, min(30, int(len(X) * 2 / 3) - 1, X.shape[1]))
    if regression:
        cv = (KFold(3, shuffle=True, random_state=PROBE_SEED) if groups is None
              else GroupKFold(3, shuffle=True, random_state=PROBE_SEED))
        probes = {"pls": lambda: make_pipeline(StandardScaler(), PLSRegression(
                      n_components=max(1, min(10, n_pc)), scale=False)),
                  "knn": lambda: make_pipeline(StandardScaler(), PCA(n_pc, random_state=SEED),
                                               KNeighborsRegressor(5))}
        scoring = "r2"
    else:
        _, counts = np.unique(y, return_counts=True)
        if groups is not None:
            cv = StratifiedGroupKFold(3, shuffle=True, random_state=PROBE_SEED)
        elif counts.min() >= 3:
            cv = StratifiedKFold(3, shuffle=True, random_state=PROBE_SEED)
        else:
            cv = KFold(3, shuffle=True, random_state=PROBE_SEED)
        probes = {"logreg": lambda: make_pipeline(StandardScaler(), PCA(n_pc, random_state=SEED),
                                                  LogisticRegression(C=1.0, max_iter=3000)),
                  "knn": lambda: make_pipeline(StandardScaler(), PCA(n_pc, random_state=SEED),
                                               KNeighborsClassifier(5))}
        scoring = "balanced_accuracy"
    scores = {p: {} for p in probes}
    for t in TRANSFORMS:
        try:
            Xt = _transform(t, X)
            Xt = np.where(np.isfinite(Xt), Xt, 0.0)
        except Exception as exc:  # noqa: BLE001
            print(f"    [warn] transform {t}: {exc!r}", flush=True)
            continue
        for p, make in probes.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    scores[p][t] = float(np.mean(cross_val_score(make(), Xt, y, cv=cv, scoring=scoring,
                                                                 groups=groups)))
                except Exception as exc:  # noqa: BLE001
                    print(f"    [warn] probe {p}/{t}: {exc!r}", flush=True)
    f = {}
    for p, sc in scores.items():
        if not sc:
            continue
        v = pd.Series(sc)
        if regression:
            v = v.clip(lower=-1.0)  # R^2 can explode on tiny folds
        med, best = v.median(), v.max()
        for t in TRANSFORMS:
            s = v.get(t, np.nan)
            f[f"sup_{p}_{t}"] = s
            f[f"sup_{p}_{t}_minus_raw"] = s - v.get("raw", np.nan)
            f[f"sup_{p}_{t}_norm"] = (float(np.clip((s - med) / (best - med), 0, 1))
                                      if best - med > 1e-9 and np.isfinite(s) else 0.0)
        f[f"sup_{p}_range"] = float(best - v.min())
    return f


def _dataset_rows(dataset_id: str, targets: list[dict]) -> list[dict]:
    from raman_bench.benchmark import RamanBenchmark

    bench = RamanBenchmark(dataset_names_classification=[], dataset_names_regression=[])
    dataset = bench._load_raman_dataset(dataset_id)
    if dataset is None:
        print(f"[{dataset_id}] FAILED to load", flush=True)
        return []
    rows, shared = [], None
    for row in targets:
        t0 = time.time()
        df = dataset.to_dataframe(int(row["target_idx"]))
        # Original sources carry the subject ID as a '_group_id' column; it is not a channel.
        df = df.drop(columns=[c for c in df.columns if str(c).startswith("_")])
        df = df[df.iloc[:, -1].notna() & df.iloc[:, :-1].notna().all(axis=1)]
        X_all = df.iloc[:, :-1].to_numpy(dtype=float)
        y_all = df.iloc[:, -1].to_numpy()
        w = np.asarray([float(c) for c in df.columns[:-1]])
        X = X_all[_subsample(len(X_all), 2000)]
        y = y_all[_subsample(len(X_all), 2000)]
        regression = row["task_type"] == "regression"
        y_cls = (pd.qcut(pd.Series(y.astype(float)), q=5, labels=False, duplicates="drop").to_numpy()
                 if regression else pd.factorize(y)[0])
        feat = {}
        # Label-free families are identical for every target of a dataset with the same rows.
        if shared is None or shared[0] != len(X_all):
            lf = {}
            for fam, fn in [("axis", lambda: {**_axis_features(w), **_state_features(X)}),
                            ("spectro", lambda: _spectroscopy_features(X, w)),
                            ("catch22", lambda: _catch22_features(X))]:
                try:
                    lf.update(fn())
                except Exception as exc:  # noqa: BLE001
                    print(f"  [{dataset_id}] {fam} failed: {exc!r}", flush=True)
            shared = (len(X_all), lf)
        feat.update(shared[1])
        feat.update(_mfe2_features(X, y_cls))
        try:
            feat.update(_probe_features(X, y.astype(float) if regression else y_cls, regression))
        except Exception as exc:  # noqa: BLE001
            print(f"  [{dataset_id}] probes failed: {exc!r}", flush=True)
        feat.update({"key": row["key"], "dataset_id": dataset_id,
                     "target_idx": int(row["target_idx"]), "task_type": row["task_type"]})
        rows.append(feat)
        print(f"[{dataset_id}] target {row['target_idx']}: {len(feat)} features, "
              f"{time.time() - t0:.0f}s", flush=True)
    return rows


def main() -> None:
    from compute_meta_features import _load_dataset_metadata, _resolve_key

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell-ranks", default=str(REPO_ROOT / "results/main_grid/analysis/within_cell_ranks.csv"))
    ap.add_argument("--dataset-metadata", default=str(REPO_ROOT / "configs/dataset_metadata.json"))
    ap.add_argument("--datasets", nargs="*", help="Only these datasets (testing)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default=str(REPO_ROOT / "results/descriptor_selector/meta_features_v4.csv"))
    args = ap.parse_args()

    keys = pd.read_csv(args.cell_ranks, usecols=["key", "task_type"]).drop_duplicates()
    ids = list(_load_dataset_metadata(Path(args.dataset_metadata)))
    keys[["dataset_id", "target_idx"]] = keys["key"].apply(lambda k: pd.Series(_resolve_key(k, ids)))
    if args.datasets:
        keys = keys[keys["dataset_id"].isin(args.datasets)]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if out.is_file():  # resume
        prev = pd.read_csv(out)
        rows = prev.to_dict("records")
        keys = keys[~keys["key"].isin(set(prev["key"]))]
    jobs = [(d, sub.to_dict("records")) for d, sub in keys.groupby("dataset_id")]
    print(f"{len(keys)} targets in {len(jobs)} datasets to compute", flush=True)

    def write():
        df = pd.DataFrame(rows)
        df[ID_COLS + [c for c in df.columns if c not in ID_COLS]].to_csv(out, index=False)

    if args.workers <= 1:
        for job in jobs:
            rows.extend(_dataset_rows(*job))
            write()
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(args.workers) as pool:
            futs = {pool.submit(_dataset_rows, *job): job[0] for job in jobs}
            for fut in as_completed(futs):
                try:
                    rows.extend(fut.result())
                except Exception as exc:  # noqa: BLE001
                    print(f"[{futs[fut]}] FAILED: {exc!r}", flush=True)
                    continue
                write()
    write()
    print(f"Written {out}: {len(rows)} rows")


if __name__ == "__main__":
    main()
