#!/usr/bin/env python
r"""ESI overview table of the main grid's datasets and targets, with the source publications.

Based on ``raman_bench_paper/scripts/generate_dataset_tables.py::generate_overview_table`` (the
RamanBench paper's "RamanBench Overview" table): one row per dataset group, groups formed by a
shared two-token id prefix, rows ordered by application domain. Differences: only the datasets and
targets the main grid analyses (read from its cell scores, not from a config), no per-dataset
detail column but a citation column, and markers for provider preprocessing and subsampling.
Spectral statistics come from ``configs/dataset_metadata.json``.

    python scripts/write_dataset_overview_table.py \
        --cell-scores results/main_grid/fold_scores.csv.gz
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]

# Source publication(s) per dataset group, keyed by the two-token prefix or the dataset id. Taken
# from the RamanBench paper's DATASET_CITATIONS; keys renamed where the paper's references.bib
# already holds the work under another key. ht_raman_bio_catalysis_axp was first released with
# RamanBench. The three serum SERS sets are the Figshare deposits that Xue et al. 2025 cites as its
# data; both fuel sets cite both papers, as their dataset cards ask.
CITATIONS = {
    "adenine": "fornasaro2020surface",
    "alzheimer": "bertazioli2024integrated",
    "amino_acids": "rini2020efficient",
    "bacteria_identification": "ho_rapid_2019",
    "bioprocess_analytes": "lange2025comparing",
    "bioprocess_substrates": "lange2026deep",
    "cancer_cell": "erzina2020precise",
    "comfile_stroke": "xue2025deep",
    "covid19_salvia": "bertazioli2024integrated",
    # Both E. coli sets come from Lange et al. 2025,
    # doi 10.1002/bit.70006 (RamanBench paper: lange2025setup).
    "ecoli_fermentation": "lange2025setup",
    "ecoli_metabolites_dig4bio": "lange2025setup",
    "flow_microgel_synthesis": "kaven2024data",
    "fuel_benchtop": "voigt2019using,legner2019using",
    "fuel_handheld": "voigt2019using,legner2019using",
    "head_neck_cancer": "koster2022headneck",
    "ht_raman_bio_catalysis_axp": "koddenbrock2026ramanbench",
    "microgel_size": "koronaki2024nonlinear",
    "mlrod": "berlanga2022convolutional",
    "parkinson": "bertazioli2024integrated",
    "ralstonia_fermentations": "lange2024data",
    "rruff_mineral_raw": "lafuentepower",
    "serum_alzheimer_disease": "xue2025deep",
    # Spectra acquired in Bi et al. 2024; released (Figshare "ComFilE for PCa") with Xue et al. 2025.
    "serum_prostate_cancer": "xue2025deep,bi2024sersomes",
    "succinic_acid_species": "echtermeyer2021inline",
    "sugar_mixtures_low_snr": "georgiev2024hyperspectral",
    "synthetic_organic_pigments_raw": "fremout2012identification",
    "wheat_lines": "sen2023differentiation",
    "yeast_fermentation": "legner2019application",
}
# Group names where the prettified prefix reads badly.
GROUP_NAMES = {
    "adenine": "Adenine SERS Trial",
    "amino_acids": "Amino Acid LC",
    "bioprocess_analytes": "Bioprocess Analytes",
    "cancer_cell": "Cancer Cell Metabolite",
    "microgel_size": "Microgel Size",
}
DOMAINS = [("MaterialScience", "Materials science"), ("Biological", "Biology"),
           ("Medical", "Medicine"), ("Chemical", "Chemistry")]
# Provider preprocessing per source (docs/dataset_provenance_audit.md, Microgel: the variant names
# of the RWTH loader); footnote c of the table.
PROVIDER_STEPS = {
    "microgel_size": r"Microgel Size: linear-fit or rubber-band baseline, in some variants min-max or \acrshort{snv} normalisation",
    "amino_acids": r"Amino Acid LC: solvent and fluorescence background removal and \acrshort{sg} smoothing",
    "cancer_cell": r"Cancer Cell Metabolite: \acrshort{asls} baseline and min-max scaling",
    "bacteria_identification": r"Pathogenic Bacteria: fifth-order polynomial baseline, cropping to 382--1792~cm$^{-1}$ and min-max normalisation",
}
SUBSAMPLED = {"mlrod", "wheat_lines", "bacteria_identification"}   # 30,000 spectra, see Methods
# Classification datasets with subject identifiers, split by subject (grouped stratified k-fold).
SUBJECT_GROUPED = {"alzheimer", "parkinson", "covid19_salvia", "comfile_stroke",
                   "serum_alzheimer_disease", "serum_prostate_cancer"}


def _group_key(ds: str, datasets: list[str]) -> str:
    """Shared prefix (adenine, amino_acids, ...) if another analysed dataset has it, else the id."""
    for p in sorted(GROUP_NAMES, key=len, reverse=True):
        if ds.startswith(p + "_") and sum(d.startswith(p + "_") for d in datasets) >= 2:
            return p
    return ds


def _esc(s: str) -> str:
    return s.replace("&", r"\&").replace("_", r"\_").replace("%", r"\%")


def _num(x: float) -> str:
    """Thousands separator written as {,}, the paper's convention."""
    return f"{x:,.0f}".replace(",", "{,}")


def _wn(x: float) -> str:
    """Wavenumber, with a typeset minus for the few axes that start below zero."""
    return f"${x:.0f}$" if round(x) < 0 else f"{x:.0f}"


def _span(lo: float, hi: float) -> str:
    return _num(lo) if lo == hi else f"{_num(lo)}--{_num(hi)}"


def build(cells: pd.DataFrame, meta: dict, processed: set[str]) -> str:
    targets = cells.groupby("dataset")["key"].nunique()
    datasets = sorted(targets.index)
    groups: dict[str, list[str]] = defaultdict(list)
    for d in datasets:
        groups[_group_key(d, datasets)].append(d)
    missing = sorted(g for g in groups if g not in CITATIONS)
    assert not missing, f"no citation for {missing}"

    rows_by_domain: dict[str, list[tuple[str, str]]] = defaultdict(list)
    partly_processed = False
    processed_groups = {g for g, ds in groups.items() if set(ds) & processed}
    assert processed_groups == set(PROVIDER_STEPS), (processed_groups, set(PROVIDER_STEPS))
    for g, ds in groups.items():
        m = [meta[d] for d in ds]
        assert len({x["domain"] for x in m}) == 1 and len({x["task_type"] for x in m}) == 1, g
        name = GROUP_NAMES.get(g) if len(ds) > 1 else None
        name = name or _esc(m[0]["display_name"]).replace("R. eutropha", r"\textit{R.~eutropha}")
        name = name.replace("E. Coli", r"\textit{E.~coli}")
        marks = ""
        if any(x["classes_filtered"] for x in m):
            marks += r"$^{a}$"
        if set(ds) & SUBSAMPLED:
            marks += r"$^{b}$"
        if set(ds) & SUBJECT_GROUPED:
            assert set(ds) <= SUBJECT_GROUPED, g
            marks += r"$^{d}$"
        if set(ds) & processed:
            marks += r"$^{c}$" if set(ds) <= processed else r"$^{c'}$"
            partly_processed |= not set(ds) <= processed
        task = "Class." if m[0]["task_type"] == "Classification" else "Regr."
        feats = [x["n_features"] for x in m]
        row = (f"{name}{marks} & {task} & {len(ds)} & {int(targets[ds].sum())} & "
               f"{_num(sum(x['n_samples'] for x in m))} & {_span(min(feats), max(feats))} & "
               f"{_wn(min(x['freq_min'] for x in m))}--{_wn(max(x['freq_max'] for x in m))} & "
               f"\\citep{{{CITATIONS[g]}}} \\\\")
        rows_by_domain[m[0]["domain"]].append((name.lower(), row))

    n_ds, n_tg = len(datasets), int(targets.sum())
    n_sp = sum(meta[d]["n_samples"] for d in datasets)
    lines = [
        r"\begin{table*}[tbp]",
        r"\centering",
        r"\caption{\textbf{The main grid's " + str(n_ds) + " datasets and " + str(n_tg)
        + r" targets, grouped by source and ordered by application domain.}",
        r"Descriptions of the datasets, their acquisition and their targets are in the cited publications and in RamanBench~\citep{koddenbrock2026ramanbench}.",
        r"Datasets: variants of one source (instruments, substrates, spectral regions or provider preprocessing), each a separate dataset; Targets: analysed targets (one per classification dataset); Spectra: before the class filter and subsampling; Features and Range: over the variants.",
        r"$^{a}$~Classes with fewer than nine spectra dropped; $^{b}$~subsampled to 30{,}000 spectra; $^{c}$~preprocessed by the provider"
        + (r" ($^{c'}$: some variants)" if partly_processed else "") + " ("
        + "; ".join(PROVIDER_STEPS[g] for g in sorted(PROVIDER_STEPS)) + r"); $^{d}$~split by subject.}",
        r"\label{tab:datasets}",
        r"\small",
        r"\begin{tabular}{@{}lcrrrrcl@{}}",
        r"\toprule",
        r"Dataset & Task & Datasets & Targets & Spectra & Features & Range (cm$^{-1}$) & Ref. \\",
        r"\midrule",
    ]
    first = True
    for dom, label in DOMAINS:
        if not rows_by_domain.get(dom):
            continue
        if not first:
            lines.append(r"\midrule")
        first = False
        lines.append(r"\multicolumn{8}{@{}l}{\textit{" + label + r"}} \\")
        lines += [r for _, r in sorted(rows_by_domain[dom])]
    unknown = set(rows_by_domain) - {d for d, _ in DOMAINS}
    assert not unknown, unknown
    lines += [r"\midrule",
              rf"Total & & {n_ds} & {n_tg} & {_num(n_sp)} & & & \\",
              r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell-scores", default=str(REPO_ROOT / "results/main_grid/fold_scores.csv.gz"))
    ap.add_argument("--metadata", default=str(REPO_ROOT / "configs/dataset_metadata.json"))
    ap.add_argument("--sample-series", default=str(REPO_ROOT / "configs/datasets/sample_series.json"))
    ap.add_argument("--out", default=str(REPO_ROOT / "results/paper_tables/datasets.tex"))
    args = ap.parse_args()
    cells = pd.read_csv(args.cell_scores, usecols=["dataset", "key"]).drop_duplicates()
    meta = json.loads(Path(args.metadata).read_text())
    processed = set(json.loads(Path(args.sample_series).read_text())["source_processed"])
    tex = build(cells, meta, processed)
    Path(args.out).write_text(tex)
    print(f"wrote {args.out}: {cells['dataset'].nunique()} datasets, {cells['key'].nunique()} targets")


if __name__ == "__main__":
    main()
