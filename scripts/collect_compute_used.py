#!/usr/bin/env python
r"""Compute of the fits that enter the paper's analyses, per analysis and device, and per model.

Reads the per-fit list ``results/compute/fits.csv.gz`` (one row per fit an analysis reads: the
analysed repeat, refits in place of the fits they replaced, each fit counted once under the first
analysis that uses it) and writes the summaries and the paper's compute table. Only training time
is reported: the refits recorded no inference time. Besides the table it writes ``compute_numbers.tex``
(total fits and hours, the sweep's and the tree ensembles' shares, GPU hours) for the text.

    python scripts/collect_compute_used.py --out-dir <new dir>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
TREES = {"RF", "GBM", "XGB"}


def report(df: pd.DataFrame, out: Path, out_table: Path) -> None:
    """Summary CSVs and the paper's table from the per-fit list."""
    order = list(dict.fromkeys(df["analysis"]))
    agg = dict(n_models=("model", "nunique"), n_targets=("key", "nunique"), n_fits=("key", "size"),
               train_h=("time_train_s", lambda s: s.sum() / 3600))
    by_a = df.groupby(["analysis", "device"]).agg(**agg).reset_index()
    by_a["o"] = by_a["analysis"].map(order.index)
    by_a = by_a.sort_values(["o", "device"], ascending=[True, False]).drop(columns="o")
    by_m = df.groupby(["model", "device"]).agg(n_targets=("key", "nunique"), n_fits=("key", "size"),
                                                train_h=("time_train_s", lambda s: s.sum() / 3600)).reset_index()
    by_m = by_m.sort_values("train_h", ascending=False)
    by_a.to_csv(out / "compute_by_analysis.csv", index=False)
    by_m.to_csv(out / "compute_by_model.csv", index=False)
    tot = dict(models=df["model"].nunique(), targets=df["key"].nunique(), fits=len(df),
               train=df["time_train_s"].sum() / 3600)
    print(by_a.round(1).to_string(index=False))
    print(f"Total: {tot['fits']:,} fits, {tot['train']:,.1f} h training; GPU models "
          f"{df.loc[df['device'] == 'GPU', 'time_train_s'].sum() / 3600:,.1f} h")
    print(by_m.round(2).to_string(index=False))

    fmt = lambda x: f"{x:,.0f}"  # noqa: E731
    gpu_h = df.loc[df["device"] == "GPU", "time_train_s"].sum() / 3600
    share = lambda m: 100 * by_a.loc[by_a["analysis"] == m, "train_h"].sum() / tot["train"]  # noqa: E731
    lines = [
        r"\begin{table}[htbp]", r"\centering",
        rf"\caption{{\textbf{{The parameter sweep takes most of the {tot['train']:,.0f} training hours ({share('Parameter sweep'):.0f}\%), and the benchmark about {share('Benchmark'):.0f}\%.}}".replace(",", "{,}", 1),
        r"Only fits whose results enter a reported analysis are counted, each once.",
        r"A fit is one training run of a (model, recipe or parameter variant, target, fold or seed) configuration; hours are summed wall-clock training times (all bag folds), without queueing, data loading or failed attempts.",
        r"Other checks: tuned model hyperparameters, replicate and cross-instrument averaging, and the spectral-quality and spectral-region checks.}",
        r"\label{tab:compute_resources}", r"\small", r"\begin{tabular}{lrrr}", r"\toprule",
        r"Analysis & Fits & CPU hours & GPU hours \\", r"\midrule"]
    # One row each for the benchmark, the parameter sweep and the small-data ablation, the other
    # analyses pooled; CPU and GPU training hours in separate columns.
    main_rows = [r for r in ["Benchmark", "Parameter sweep", "Small data"] if r in order]  # merged: no small-data row
    assert {"Benchmark", "Parameter sweep"} <= set(main_rows), order
    row_of = df["analysis"].where(df["analysis"].isin(main_rows), "Other checks")
    per = df.groupby(row_of).agg(n_fits=("key", "size"))
    hours = df.pivot_table(index=row_of, columns="device", values="time_train_s", aggfunc="sum") / 3600
    hcell = lambda x: "--" if pd.isna(x) else fmt(x)  # noqa: E731
    for a_name in main_rows + ["Other checks"]:
        r = per.loc[a_name]
        lines.append(f"{a_name} & {r.n_fits:,} & "
                     f"{hcell(hours.loc[a_name].get('CPU'))} & {hcell(hours.loc[a_name].get('GPU'))} \\\\")
    cpu_tot = df.loc[df["device"] == "CPU", "time_train_s"].sum() / 3600
    lines += [r"\midrule", f"Total & {tot['fits']:,} & {fmt(cpu_tot)} & {fmt(gpu_h)} \\\\",
              r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    out_table.write_text("\n".join(lines).replace("Sugar and MSC checks &", r"Sugar and \acrshort{msc} checks &"))
    print(f"wrote {out_table}")
    big = lambda x: f"{x:,.0f}".replace(",", "{,}")  # noqa: E731
    trees = 100 * df.loc[df["model"].isin(TREES), "time_train_s"].sum() / 3600 / tot["train"]
    numbers = out_table.with_name("compute_numbers.tex")
    numbers.write_text("\n".join([
        rf"\newcommand{{\computeFits}}{{{big(tot['fits'])}}}", rf"\newcommand{{\computeHours}}{{{big(tot['train'])}}}",
        rf"\newcommand{{\computeSweepShare}}{{{share('Parameter sweep'):.0f}}}", rf"\newcommand{{\computeTreeShare}}{{{trees:.0f}}}",
        rf"\newcommand{{\computeGpuHours}}{{{big(gpu_h)}}}", ""]))
    print(f"wrote {numbers}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fits", type=Path, default=REPO_ROOT / "results/compute/fits.csv.gz")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results/compute")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report(pd.read_csv(args.fits), args.out_dir, args.out_dir / "compute_resources.tex")


if __name__ == "__main__":
    main()
