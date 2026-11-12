#!/usr/bin/env python3
"""Dataset provenance and licence table for every dataset the published analyses use.

For each dataset this collects the size, task and domain (``configs/dataset_metadata.json``), the
licence recorded there, the data source and original publication that ``raman_data`` records
(``DatasetInfo.metadata``: ``source``, ``paper``, ``bibtex``), and the results folders that hold
its scores. Folder membership is read from the shipped score files (for the family and region
checks and the small-data ablation, from their manifests), so it lists what was analysed.

Licences are grouped for the availability statement:
- ``open``: CC BY, CC0 or MIT;
- ``restricted``: non-commercial, Optica OAPA or research-use-only terms;
- ``unclear``: no licence stated by the provider ("Requested from authors", "Authors contacted",
  "Free access").

Needs ``raman-data``. Writes a CSV, a Markdown table and a BibTeX file of the source publications:

    python scripts/write_dataset_provenance.py
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "results"

# Results folder -> score files whose ``key`` column lists the analysed datasets.
SCORE_FILES = {
    "main_grid": [RESULTS / "main_grid/fold_scores.csv.gz"],
    "parameter_sweep, parameter_selection": [RESULTS / "parameter_sweep/fold_scores.csv.gz",
                                             RESULTS / "parameter_sweep/method_alone_fold_scores.csv.gz"],
    "spectral_quality/replicate_averaging": [RESULTS / "spectral_quality/replicate_averaging/scores.csv.gz"],
    "region_and_family_checks/microgel_region": [
        RESULTS / "region_and_family_checks/microgel_region/fits/microgel_fp_none/metrics/regression_metrics.csv"],
}
SMALL_DATA_MANIFEST = REPO_ROOT / "configs/small_n_study/manifest_bench_v1.json"
# The family and region checks read only the manifest's datasets, without its excluded families
# (their score file holds more).
FAMILY_MANIFEST = REPO_ROOT / "configs/dataset_specific_ablation/manifest.json"
CROSS_INSTRUMENT_RUNNER = REPO_ROOT / "scripts/run_cross_instrument_averaged.py"
ORDER = ["main_grid", "parameter_sweep, parameter_selection", "spectral_quality/replicate_averaging",
         "spectral_quality/cross_instrument_averaging", "region_and_family_checks/microgel_region",
         "region_and_family_checks", "small_data"]
OPEN = re.compile(r"(?i)^(cc[ -]?by(?![ -]?nc)|cc0|mit)")
RESTRICTED = re.compile(r"(?i)(nc|oapa|research use only)")


def _datasets_from_scores(path: Path) -> set[str]:
    """Dataset ids from the ``key`` column (``<dataset>__<target>``, or ``<dataset>_<target>`` in
    the holdout runner's metrics). Rows of the ``none`` recipe are skipped: the parameter sweep's
    score file also carries ``none`` fits of datasets outside its subset."""
    has_recipe = "recipe" in pd.read_csv(path, nrows=0).columns
    scores = pd.read_csv(path, usecols=["key", "recipe"] if has_recipe else ["key"], low_memory=False)
    if has_recipe:
        scores = scores[scores["recipe"] != "none"]
    return {re.sub(r"__?\d+$", "", k) for k in scores["key"].dropna().unique()}


def _cross_instrument_datasets() -> set[str]:
    """The eight instruments of the bioprocess series, read from the runner."""
    tree = ast.parse(CROSS_INSTRUMENT_RUNNER.read_text())
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in {"INSTRUMENTS", "DATASET_PREFIX"}:
                values[node.targets[0].id] = ast.literal_eval(node.value)
    return {values["DATASET_PREFIX"] + i for i in values["INSTRUMENTS"]}


def folders_by_dataset() -> dict[str, list[str]]:
    used: dict[str, set[str]] = {}
    for folder, paths in SCORE_FILES.items():
        for path in paths:
            for dataset in _datasets_from_scores(path):
                used.setdefault(dataset, set()).add(folder)
    for dataset in _cross_instrument_datasets():
        used.setdefault(dataset, set()).add("spectral_quality/cross_instrument_averaging")
    fam = json.loads(FAMILY_MANIFEST.read_text())
    # Families of provider-preprocessed datasets are not analysed (manifest key excluded_families).
    excluded = {d for f in fam.get("excluded_families", {}).get("families", [])
                for d in fam["families"][f]["datasets"]}
    for dataset in ({e["dataset_id"] for e in fam["selection_table"]}
                    | {d for r in fam["verified_regions"].values() for d in r["datasets"]}) - excluded:
        used.setdefault(dataset, set()).add("region_and_family_checks")
    for e in json.loads(SMALL_DATA_MANIFEST.read_text())["selection_table"]:
        used.setdefault(e["dataset_id"], set()).add("small_data")
    return {d: sorted(s, key=ORDER.index) for d, s in used.items()}


def licence_class(licence: str) -> str:
    if not licence:
        return "unclear"
    if RESTRICTED.search(licence):
        return "restricted"
    return "open" if OPEN.match(licence.strip()) else "unclear"


def _as_list(value) -> list[str]:
    """raman_data stores one source/paper/bibtex as a string and several as a list."""
    if not value:
        return []
    return [str(v) for v in value] if isinstance(value, (list, tuple)) else [str(value)]


def _dois(urls: list[str]) -> list[str]:
    return [m.group(0).rstrip(".") for u in urls for m in [re.search(r"10\.\d{4,9}/\S+", u)] if m]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-metadata", default=str(REPO_ROOT / "configs" / "dataset_metadata.json"))
    ap.add_argument("--out-csv", default=str(RESULTS / "dataset_provenance.csv"))
    ap.add_argument("--out-md", default=str(REPO_ROOT / "docs" / "datasets.md"))
    ap.add_argument("--out-bib", default=str(REPO_ROOT / "docs" / "datasets.bib"))
    args = ap.parse_args()

    from raman_data import datasets as rd  # imported here so --help needs nothing

    metadata = json.loads(Path(args.dataset_metadata).read_text())
    rows, bib = [], {}
    for dataset, folders in sorted(folders_by_dataset().items()):
        meta = metadata[dataset]
        info = rd.get_dataset_info(dataset).metadata or {}
        for entry in _as_list(info.get("bibtex")):
            bib[entry] = None
        sources, papers = _as_list(info.get("source")), _as_list(info.get("paper"))
        rows.append({
            "dataset": dataset, "name": info.get("full_name") or meta.get("display_name", ""),
            "task_type": meta.get("task_type", ""), "n_samples": meta.get("n_samples"),
            "n_targets": meta.get("n_targets"), "domain": meta.get("domain", ""),
            "licence": meta.get("license", ""), "licence_class": licence_class(meta.get("license", "")),
            "source": " ".join(sources), "paper": " ".join(papers),
            "paper_doi": " ".join(_dois(papers)), "in_raman_data": bool(info), "results": "; ".join(folders),
        })
    table = pd.DataFrame(rows)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out_csv, index=False)
    Path(args.out_bib).write_text("\n\n".join(bib) + "\n")

    counts = table["licence_class"].value_counts().to_dict()
    lines = [
        "# Datasets",
        "",
        f"The {len(table)} datasets analysed in the paper, with the licence their provider states, the data source "
        "and the original publication, as recorded by [`raman-data`](https://github.com/ml-lab-htw/raman_data), "
        "which downloads them. The same table is in [`results/dataset_provenance.csv`](../results/dataset_provenance.csv) "
        f"and the publications are in `{Path(args.out_bib).name}`; `scripts/write_dataset_provenance.py` writes all three.",
        "",
        f"Licence classes: {counts.get('open', 0)} open (CC BY, CC0, MIT), "
        f"{counts.get('restricted', 0)} restricted (non-commercial, Optica OAPA or research use only), "
        f"{counts.get('unclear', 0)} without a licence stated by the provider. "
        "This repository ships only scores derived from the datasets, never the spectra.",
        "",
        "| Dataset | Task | n | Targets | Licence | Source | Publication | Results folders |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in table.itertuples():
        source = ", ".join(f"[link]({u})" for u in r.source.split()) if r.source else ""
        paper = ", ".join(f"[{d}](https://doi.org/{d})" for d in r.paper_doi.split()) if r.paper_doi else (
            ", ".join(f"[link]({u})" for u in r.paper.split()) if r.paper else "")
        lines.append(f"| `{r.dataset}` | {r.task_type} | {int(r.n_samples):,} | {int(r.n_targets)} | {r.licence} | "
                     f"{source} | {paper} | {r.results} |")
    Path(args.out_md).write_text("\n".join(lines) + "\n")
    print(table["licence_class"].value_counts().to_string())
    print(f"{len(table)} datasets -> {args.out_csv}, {args.out_md}, {args.out_bib}")


if __name__ == "__main__":
    main()
