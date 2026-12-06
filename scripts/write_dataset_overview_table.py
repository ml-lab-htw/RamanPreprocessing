#!/usr/bin/env python
r"""ESI overview table of the benchmark's datasets and targets, with the source publications.

Based on ``raman_bench_paper/scripts/generate_dataset_tables.py::generate_overview_table`` (the
RamanBench paper's "RamanBench Overview" table): one row per dataset group, groups formed by a
shared two-token id prefix, rows ordered by application domain. Differences: only the datasets and
targets of the benchmark (``benchmark.json`` of ``scripts/build_benchmark_funnel.py``), no
per-dataset detail column but a citation column, and markers for subsampling and subject splits.
Spectral statistics come from ``configs/dataset_metadata.json``.

    python scripts/write_dataset_overview_table.py --benchmark results/benchmark_funnel/benchmark.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_revision_configs import NO_PHYSICAL_AXIS  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
SERS = set(json.loads((REPO_ROOT / "configs/datasets/sers_study1.json").read_text())["datasets"])

# Source publication(s) per dataset group, keyed by the two-token prefix or the dataset id. Taken
# from the RamanBench paper's DATASET_CITATIONS; keys renamed where the paper's references.bib
# already holds the work under another key. ht_raman_bio_catalysis_axp was first released with
# RamanBench. The three serum SERS sets are the Figshare deposits that Xue et al. 2025 cites as its
# data; both fuel sets cite both papers, as their dataset cards ask.
CITATIONS = {
    # titrations (small-data targets, main benchmark), as succinic acid
    "acetic_acid_species": "echtermeyer2021inline",
    "citric_acid_species": "echtermeyer2021inline",
    "formic_acid_species": "echtermeyer2021inline",
    "itaconic_acid_species": "echtermeyer2021inline",
    "levulinic_acid_species": "echtermeyer2021inline",
    "microgel_synthesis": "kaven2021line",
    # no publication: data records
    "streptococcus_thermophilus_fermentation_kaiser": "streptococcus2026kaiser",
    "ait_glucose_blood_sers": "ait2024glucose",
    "adenine": "fornasaro2020surface",
    "alzheimer": "bertazioli2024integrated",
    "amino_acids": "rini2020efficient",
    "bacteria_identification": "ho_rapid_2019",
    "bioprocess_analytes": "lange2025comparing",
    "bioprocess_substrates": "lange2026deep",
    "cancer_cell": "erzina2020precise",
    "chlorinated_samples": "flanagan2023comparative",
    "comfile_stroke": "xue2025deep",
    "covid19_salvia": "bertazioli2024integrated",
    "cspp_serum_metabolites": "esposito2021label",
    # The E. coli sets come from Lange et al. 2025,
    # doi 10.1002/bit.70006 (RamanBench paper: lange2025setup).
    "ecoli_fermentation": "lange2025setup",
    "ecoli_metabolites": "lange2025setup",  # as in the RamanBench paper's DATASET_CITATIONS
    "ecoli_metabolites_dig4bio": "lange2025setup",
    "flow_microgel_synthesis": "kaven2024data",
    "fuel_benchtop": "voigt2019using,legner2019using",
    "fuel_handheld": "voigt2019using,legner2019using",
    "head_neck_cancer": "koster2022headneck",
    "ht_raman_bio_catalysis_axp": "koddenbrock2026ramanbench",
    "locust_phase_hemolymph": "holman2026datasets",  # Zenodo data record, no article yet
    "microgel_size": "koronaki2024nonlinear",
    "microgel_size_raw_global": "koronaki2024nonlinear",
    "mlrod": "berlanga2022convolutional",
    "parkinson": "bertazioli2024integrated",
    "ralstonia_fermentations": "lange2024data",
    "rruff_mineral_raw": "lafuentepower",
    "serum_alzheimer_disease": "xue2025deep",
    # Spectra acquired in Bi et al. 2024; released (Figshare "ComFilE for PCa") with Xue et al. 2025.
    "serum_prostate_cancer": "xue2025deep,bi2024sersomes",
    "succinic_acid_species": "echtermeyer2021inline",
    "sugar_mixtures_high_snr": "georgiev2024hyperspectral",
    "sugar_mixtures_low_snr": "georgiev2024hyperspectral",
    "synthetic_organic_pigments_raw": "fremout2012identification",
    "wheat_lines": "sen2023differentiation",
    "yeast_fermentation": "legner2019application",
}
# Group names where the prettified prefix reads badly.
GROUP_NAMES = {
    "adenine": "Adenine SERS Trial",
    "bioprocess_analytes": "Bioprocess Analytes",
}
DOMAINS = [("MaterialScience", "Materials science"), ("Biological", "Biology"),
           ("Medical", "Medicine"), ("Chemical", "Chemistry")]
SUBSAMPLED = {"mlrod", "wheat_lines"}   # 30,000 spectra, see Methods
# Classification datasets with subject or specimen identifiers, split by them (grouped stratified
# k-fold); the last two are new in the RamanBench v1 benchmark (group ids from raman_data).
SUBJECT_GROUPED = {"alzheimer", "parkinson", "covid19_salvia", "comfile_stroke",
                   "serum_alzheimer_disease", "serum_prostate_cancer",
                   "cspp_serum_metabolites", "locust_phase_hemolymph",
                   "ait_glucose_blood_sers"}  # regression, folds grouped by blood sample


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


def _range(lo: float, hi: float) -> str:
    """Raman-shift range; "a to b" where the axis starts below zero, so the minus is not read as a dash."""
    return f"{_wn(lo)} to {_wn(hi)}" if round(lo) < 0 else f"{_wn(lo)}--{_wn(hi)}"


def _span(lo: float, hi: float) -> str:
    return _num(lo) if lo == hi else f"{_num(lo)}--{_num(hi)}"


# Dataset families (sample_series.json): the column names the family of a
# row whose datasets share samples or a measurement campaign with other datasets of the benchmark.
FAMILY_NAMES = {"fuel": "Gasoline", "bioprocess": "Bioprocess", "sugar_mixtures": "Sugar", "microgel_size": "Microgel",
                "adenine": "Adenine", "amino_acids": "Amino acids", "cancer_cell": "Cancer cell",
                "pd_ad_saliva": "Saliva", "ecoli": r"\textit{E.~coli}", "acid_titrations": "Acid titration"}


def build(cells: pd.DataFrame, meta: dict, uneven: set[str]) -> str:
    """``uneven``: datasets whose channels are not equally spaced in Raman shift (mark d)."""
    from sample_series import series_map
    series = series_map()
    fam_size = defaultdict(int)
    for d in cells["dataset"].unique():
        fam_size[series.get(d, d)] += 1
    targets = cells.groupby("dataset")["key"].nunique()
    datasets = sorted(targets.index)
    groups: dict[str, list[str]] = defaultdict(list)
    for d in datasets:
        groups[_group_key(d, datasets)].append(d)
    missing = sorted(g for g in groups if g not in CITATIONS)
    assert not missing, f"no citation for {missing}"

    rows_by_domain: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for g, ds in groups.items():
        m = [meta[d] for d in ds]
        assert len({x["domain"] for x in m}) == 1 and len({x["task_type"] for x in m}) == 1, g
        name = GROUP_NAMES.get(g) if len(ds) > 1 else None
        name = name or _esc(m[0]["display_name"]).replace("R. eutropha", r"\textit{R.~eutropha}")
        name = name.replace("E. Coli", r"\textit{E.~coli}")
        name = name.replace("Streptococcus thermophilus Fermentations", r"\textit{Streptococcus thermophilus} Ferm.")  # fits the column (Overleaf 2026-12-05)
        marks = []
        if any(x["classes_filtered"] for x in m):
            marks.append("a")
        if set(ds) & SUBSAMPLED:
            marks.append("b")
        if set(ds) & SUBJECT_GROUPED:
            assert set(ds) <= SUBJECT_GROUPED, g
            marks.append("c")
        if set(ds) & uneven:
            marks.append("d")
        if set(ds) & SERS:  # mark the SERS datasets
            assert set(ds) <= SERS, g
            marks.append("e")
        marks = f"$^{{{','.join(marks)}}}$" if marks else ""
        task = "Class." if m[0]["task_type"] == "Classification" else "Regr."
        fams = {series.get(d, d) for d in ds}
        assert len(fams) == 1, (g, fams)
        fam = fams.pop()
        family = FAMILY_NAMES[fam] if fam_size[fam] > 1 else "--"
        feats = [x["n_features"] for x in m]
        row = (f"{name}{marks} & {task} & {family} & {len(ds)} & {int(targets[ds].sum())} & "
               f"{_num(sum(x['n_samples'] for x in m))} & {_span(min(feats), max(feats))} & "
               f"{'--' if set(ds) <= NO_PHYSICAL_AXIS else _range(min(x['freq_min'] for x in m), max(x['freq_max'] for x in m))} & "
               f"\\citep{{{CITATIONS[g]}}} \\\\")
        rows_by_domain[m[0]["domain"]].append((name.lower(), row))

    n_ds, n_tg = len(datasets), int(targets.sum())
    n_sp = sum(meta[d]["n_samples"] for d in datasets)
    lines = [
        r"\begin{table*}[tbp]",
        r"\centering",
        # caption as in the paper
        r"\caption{\textbf{The benchmark's " + str(n_ds) + " datasets and " + str(n_tg) + r" targets.}",
        r"Descriptions of the datasets, their acquisition and their targets are in the cited publications.",
        r"Family: datasets that share samples or a measurement campaign form one dataset family (--: a family of one dataset).",
        r"$^{a}$~Classes with fewer than nine spectra dropped; $^{b}$~subsampled to 30{,}000 spectra;",
        r"$^{c}$~split by subject or specimen;",
        r"$^{d}$~channels not equally spaced in Raman shift;",
        r"$^{e}$~surface-enhanced Raman scattering.",
        r"}",
        r"\label{tab:datasets}",
        r"\footnotesize",  # \small is 42 pt too wide since the Family column
        r"\begin{tabular}{@{}lclrrrrcl@{}}",
        r"\toprule",
        r"Dataset & Task & Family & Datasets & Targets & Spectra & Features & Range (cm$^{-1}$) & Ref. \\",
        r"\midrule",
    ]
    first = True
    for dom, label in DOMAINS:
        if not rows_by_domain.get(dom):
            continue
        if not first:
            lines.append(r"\midrule")
        first = False
        lines.append(r"\multicolumn{9}{@{}l}{\textit{" + label + r"}} \\")
        lines += [r for _, r in sorted(rows_by_domain[dom])]
    unknown = set(rows_by_domain) - {d for d, _ in DOMAINS}
    assert not unknown, unknown
    lines += [r"\midrule",
              rf"Total & & & {n_ds} & {n_tg} & {_num(n_sp)} & & & \\",
              r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", default=str(REPO_ROOT / "results/benchmark_funnel/benchmark.json"))
    ap.add_argument("--add", nargs="*", default=[str(REPO_ROOT / "results/benchmark_funnel/tiny.json")],
                    help="targets added to --benchmark (default: the small-data targets, part of the benchmark)")
    ap.add_argument("--metadata", default=str(REPO_ROOT / "configs/dataset_metadata.json"))
    ap.add_argument("--axis-spacing", default=str(REPO_ROOT / "results/benchmark_funnel/axis_spacing.csv"),
                    help="scripts/check_axis_spacing.py output; spacing CV above 1%% marks a dataset as uneven")
    ap.add_argument("--out", default=str(REPO_ROOT / "results/paper_tables/datasets.tex"))
    args = ap.parse_args()
    parts = [json.loads(Path(p).read_text()) for p in [args.benchmark, *args.add]]
    cells = pd.DataFrame([{"dataset": d, "key": f"{d}__{i}"} for b in parts for task in ("classification", "regression")
                          for d, idx in b[task].items() for i in idx]).drop_duplicates()
    meta = json.loads(Path(args.metadata).read_text())
    ax = pd.read_csv(args.axis_spacing)
    missing = set(cells["dataset"]) - set(ax["dataset"])
    assert not missing, f"no axis-spacing row for {sorted(missing)}"
    uneven = set(ax.loc[ax["spacing_cv"] > 0.01, "dataset"])
    tex = build(cells, meta, uneven)
    Path(args.out).write_text(tex)
    print(f"wrote {args.out}: {cells['dataset'].nunique()} datasets, {cells['key'].nunique()} targets, "
          f"{len(uneven & set(cells['dataset']))} with unequally spaced channels")


if __name__ == "__main__":
    main()
