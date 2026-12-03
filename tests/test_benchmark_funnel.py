"""Benchmark funnel (scripts/build_benchmark_funnel.py): counts, and the benchmark = fitted grid targets
that survive the funnel + configs/datasets/bench_v1_new_targets.json."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_benchmark_funnel import as_json, assign_steps, funnel  # noqa: E402

CFG = json.loads((ROOT / "configs/datasets/benchmark_funnel.json").read_text())
# Labelled spectra below the size floor in datasets with 50 or more spectra: the two Motor Octane Number targets.
LABELLED = {("fuel_benchtop", 1): 22, ("fuel_handheld", 1): 22}


def targets() -> pd.DataFrame:
    T = pd.DataFrame(json.loads((ROOT / CFG["target_list"]).read_text()))
    cls = set(json.loads((ROOT / CFG["classification_datasets"]).read_text()))
    T["task_type"] = np.where(T.dataset.isin(cls), "classification", "regression")
    T["step"] = assign_steps(T, CFG, LABELLED)
    return T


def test_funnel_counts():
    F = funnel(targets()).set_index("step")
    assert F.loc["ramanbench_v1", ["left_datasets", "left_targets"]].tolist() == [70, 162]
    assert list(F.index) == ["ramanbench_v1", "provider_preprocessed", "trivial", "not_learnable", "tiny"]
    assert F.loc["provider_preprocessed", ["removed_datasets", "removed_targets"]].tolist() == [19, 31]
    assert F.loc["not_learnable", "removed_targets"] == 8  # incl. serum_alzheimer_disease
    # Tiny ablation: no provider-preprocessed target, regression only, with the two MON targets.
    assert F.loc["tiny", ["removed_datasets", "removed_targets"]].tolist() == [8, 15]
    T = targets()
    tiny = T[T.step == "tiny"]
    assert (tiny.task_type == "regression").all() and {"fuel_benchtop", "fuel_handheld"} <= set(tiny.dataset)
    last = F.loc["tiny"]
    assert last[["left_datasets", "left_targets", "left_classification_targets", "left_regression_targets"]].tolist() == \
        [38, 103, 12, 91]


def test_benchmark_is_fitted_grid_plus_new_targets():
    T = targets()
    bench = {(d, i) for task in ("classification", "regression") for d, idx in as_json(T[T.step == ""])[task].items()
             for i in idx}
    md = json.loads((ROOT / "configs/dataset_metadata.json").read_text())
    tg = json.loads((ROOT / "configs/datasets/regression_study1_100target.targets.json").read_text())["targets"]
    grid = {(d, 0) for d in json.loads((ROOT / "configs/datasets/classification_study1_100target.json").read_text())}
    grid |= {(d, i) for d in json.loads((ROOT / "configs/datasets/regression_study1_100target.json").read_text())
             for i in tg.get(d, range(md[d]["n_targets"]))}
    new = json.loads((ROOT / "configs/datasets/bench_v1_new_targets.json").read_text())
    new = {(d, i) for task in ("classification", "regression") for d, idx in new[task].items() for i in idx}
    assert not new & grid
    assert bench == (grid & bench) | new
    assert len(grid & bench) == 86


def test_provider_list_matches_raman_data_where_the_loader_names_steps():
    """Every v1 dataset whose raman_data loader names provider preprocessing is in the config, except
    the Microgel variants that RamanBench v1 already dropped (only the raw one is in v1)."""
    from raman_data import datasets as D

    T = targets()
    # a loader may describe raw data in the same field ("Raw spectra as deposited.")
    steps = {d: D.get_dataset_info(d).embedded_preprocessing for d in T.dataset.unique()}
    flagged = {d for d, s in steps.items() if s and not s.lower().startswith("raw")}
    assert flagged == set(CFG["provider_preprocessed"])


def test_latex_table_matches_the_paper_file_format():
    from build_benchmark_funnel import latex_table

    t = latex_table(funnel(targets()), CFG["steps"])
    assert t.startswith("\\begin{tabularx}") and t.rstrip().endswith("\\end{tabularx}")
    assert "RamanBench v1 & " in t and "& -- & -- & 70 & 162 & 27 & 135 \\\\" in t
    assert "Provider preprocessing & " in t and "& 19 & 31 & 51 & 131 & 16 & 115 \\\\" in t
    assert "& 2 & 8 & 46 & 118 & 12 & 106 \\\\" in t  # not learnable, the last step since the merge
    assert "funnelbar" not in t
    assert "\\textbf{Main benchmark}" in t and "rowcolor" not in t
    assert t.count("$\\rightarrow$") == 0  # the small-data step (the only ablation pointer) is merged


def test_excluded_table_counts_match_the_funnel():
    import re

    from build_benchmark_funnel import excluded_table

    T = targets()
    t = excluded_table(T, CFG["steps"])
    F = funnel(T).set_index("step")
    for key, s in CFG["steps"].items():
        if key == "ramanbench_v1" or s.get("in_benchmark"):
            continue
        m = re.search(rf"^{re.escape(s['name'])} & (\d+) & ", t, re.M)
        assert m and int(m.group(1)) == F.loc[key, "removed_targets"], key


def test_main_grid_scope_is_the_benchmark():
    """DEFAULT_DATASET_LISTS (+ targets sidecar), which the main-grid analysis expects cells for, hold
    exactly the targets of results/benchmark_funnel/benchmark.json and of a fresh funnel run."""
    from build_kfold_jobspecs_study1 import DEFAULT_DATASET_LISTS, dataset_targets

    md = json.loads((ROOT / "configs/dataset_metadata.json").read_text())
    scope = {(d, i, t.lower()) for d, i, t in dataset_targets([str(ROOT / p) for p in DEFAULT_DATASET_LISTS], md, None)}
    stored = json.loads((ROOT / "results/benchmark_funnel/benchmark.json").read_text())
    T = targets()
    fresh = as_json(T[T.step == ""])
    for b in (stored, fresh):
        assert scope == {(d, i, task) for task in ("classification", "regression") for d, idx in b[task].items()
                         for i in idx}
    assert len(scope) == 103


def test_table_leaves_out_merged_small_data_step():
    """The small-data step removes nothing (its targets are in the benchmark): the table ends at 46 / 118."""
    from build_benchmark_funnel import latex_table
    t = latex_table(funnel(targets()), CFG["steps"])
    assert "Small data" not in t and "sec:tiny_setup" not in t
    assert "\\textbf{46} & \\textbf{118} & \\textbf{12} & \\textbf{106}" in t
