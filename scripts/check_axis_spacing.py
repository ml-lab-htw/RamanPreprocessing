#!/usr/bin/env python
r"""Are the Raman-shift axes of the analyzed datasets equally spaced?

The preprocessing pipeline receives only the intensities, so rubberband and EMSC use the channel
position (``np.arange`` / ``np.linspace(-1, 1, p)``) as the axis (ESI S2.1). That equals the
physical axis up to an affine map only if the channels are equally spaced. Per dataset this script
reports the spacing between neighboring channels (mean, min, max, coefficient of variation) and
the deviation of the axis from the straight line fitted through it (max |residual|, in mean
spacings and as a share of the axis span).

    python scripts/check_axis_spacing.py            # benchmark + small-data datasets

Axes come from the RamanBench HF mirror the fits load (``--mirror``, the numeric column names of
the parquet file); a dataset missing from the mirror is loaded with ``raman_data``.

Output: results/benchmark_funnel/axis_spacing.csv
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
MIRROR = REPO_ROOT / ".cache_v1/datasets_mirror/datasets--HTW-KI-Werkstatt--RamanBench/snapshots"


def _is_number(s: str) -> bool:
    try:
        float(s)
    except ValueError:
        return False
    return True


def mirror_axis(mirror: Path, dataset: str) -> np.ndarray | None:
    """Raman-shift axis from the mirror's parquet column names, None if the dataset is not mirrored."""
    import pyarrow.parquet as pq

    files = sorted(mirror.glob(f"*/{dataset}/data/*.parquet"))
    if not files:
        return None
    return np.array([float(c) for c in pq.read_schema(files[0]).names if _is_number(c)])


def axis_stats(rs: np.ndarray) -> dict:
    """Spacing and linearity of one Raman-shift axis (any direction, any units)."""
    rs = np.asarray(rs, dtype=float)
    d = np.diff(rs)
    monotonic = bool(np.all(d > 0) or np.all(d < 0))
    a = np.abs(d)
    j = np.arange(len(rs))
    resid = rs - np.polyval(np.polyfit(j, rs, 1), j)
    span = abs(rs[-1] - rs[0])
    return {
        "n_channels": len(rs), "first": rs[0], "last": rs[-1], "monotonic": monotonic,
        "spacing_mean": a.mean(), "spacing_min": a.min(), "spacing_max": a.max(),
        "spacing_cv": a.std() / a.mean(), "spacing_max_rel_dev": np.abs(a - a.mean()).max() / a.mean(),
        "nonlin_max_spacings": np.abs(resid).max() / a.mean(), "nonlin_max_share_of_span": np.abs(resid).max() / span,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", type=Path, default=REPO_ROOT / "results/benchmark_funnel/benchmark.json")
    ap.add_argument("--small-data", type=Path, default=REPO_ROOT / "results/benchmark_funnel/tiny.json")
    ap.add_argument("--mirror", type=Path, default=MIRROR)
    ap.add_argument("--suites", nargs="+", choices=["benchmark", "small_data"], default=["benchmark", "small_data"])
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results/benchmark_funnel/axis_spacing.csv")
    args = ap.parse_args()

    import raman_data

    paths = {"benchmark": args.benchmark, "small_data": args.small_data}
    suites = {s: json.loads(paths[s].read_text()) for s in args.suites}
    todo = [(s, d) for s, by_task in suites.items() for task in ("classification", "regression") for d in by_task[task]]
    rows, t0 = [], time.time()
    for i, (suite, d) in enumerate(todo, 1):
        rs, source = mirror_axis(args.mirror, d), "mirror"
        if rs is None:
            rs, source = raman_data.raman_data(d).raman_shifts, "raman_data"
        rows.append({"suite": suite, "dataset": d, "source": source, **axis_stats(rs)})
        print(f"[{i}/{len(todo)}] {d}: p={rows[-1]['n_channels']}, spacing cv={rows[-1]['spacing_cv']:.4f}, "
              f"nonlinearity {rows[-1]['nonlin_max_spacings']:.2f} spacings, {time.time() - t0:.0f} s", flush=True)
    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    pd.set_option("display.width", 220)
    print(df.sort_values("nonlin_max_spacings", ascending=False).round(4).to_string(index=False), flush=True)
    uneven = df[df["spacing_cv"] > 0.01]
    print(f"done: {len(df)} datasets; {int((~df['monotonic']).sum())} non-monotonic axes; "
          f"{len(uneven)} with spacing CV > 1%; max nonlinearity {df['nonlin_max_spacings'].max():.2f} mean spacings "
          f"({100 * df['nonlin_max_share_of_span'].max():.2f}% of the span) -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
