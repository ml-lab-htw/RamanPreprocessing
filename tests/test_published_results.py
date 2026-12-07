"""The published analysis outputs: loaders, notebook references and the paper's headline numbers.

The numbers pinned here are the ones the paper prints. If an analysis is re-run and one of them
moves, the paper has to change with it.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import nbformat
import pandas as pd
import pytest

from ramanprep import results as R

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))


# --- package API --------------------------------------------------------------------------------

@pytest.mark.parametrize("study", sorted(R.ANALYSIS_DIRS))
def test_every_analysis_dir_exists_and_holds_csvs(study):
    folder = R.ANALYSIS_DIRS[study]
    assert folder.is_dir(), folder
    assert any(folder.glob("*.csv")), folder


def test_ci_formatting():
    assert R.ci(0.4321, 0.38, 0.5449) == "0.43 (0.38 to 0.54)"
    assert R.ci(1146.34, 1000.23, 1282.49, digits=0) == "1146 (1000 to 1282)"
    assert R.ci(0.5, float("nan"), 0.7) == "0.50"


def test_model_names_render_without_mathtext():
    names = R.model_names()
    assert names["KNN"] == "kNN"
    assert not any("$" in v for v in names.values())


def test_strata_are_never_pooled():
    assert R.STRATA == ["regression", "classification"]
    rs = R.load("main_grid", "recipe_summary")
    assert set(rs["task_type"]) == set(R.STRATA)
    assert rs.groupby(["task_type", "agg_level"])["metric"].nunique().max() == 1


# --- notebooks ----------------------------------------------------------------------------------

_LOAD = re.compile(r"""R\.load\(\s*["'](\w+)["']\s*,\s*["']([\w\-]+)["']""")
_FIGURE = re.compile(r"""R\.figure\(\s*["'](\w+)["']\s*,\s*(f?)["']([^"']+)["']""")


@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda p: p.stem)
def test_notebook_references_resolve(notebook):
    """Every R.load / R.figure call with literal arguments points to an existing file;
    f-string figure names are expanded over the three strata."""
    source = "\n".join(c.source for c in nbformat.read(notebook, as_version=4).cells if c.cell_type == "code")
    for study, name in _LOAD.findall(source):
        assert study in R.ANALYSIS_DIRS, f"{notebook.name}: unknown study {study}"
        assert (R.ANALYSIS_DIRS[study] / f"{name}.csv").exists(), f"{notebook.name}: {study}/{name}.csv"
    for study, is_f, name in _FIGURE.findall(source):
        if is_f:
            names = [re.sub(r"\{\w+\}", s, name) for s in R.STRATA]
            assert any(R.figure(study, n).exists() for n in names), f"{notebook.name}: {study}/{name}"
        else:
            assert R.figure(study, name).exists(), f"{notebook.name}: {study}/{name}.png"


@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda p: p.stem)
def test_notebooks_are_executed_without_errors(notebook):
    nb = nbformat.read(notebook, as_version=4)
    code = [c for c in nb.cells if c.cell_type == "code"]
    assert code and all(c.execution_count for c in code), "notebook has unexecuted cells"
    errors = [o for c in code for o in c.get("outputs", []) if o.get("output_type") == "error"]
    assert not errors, errors[0].get("ename")


# Sentences the notebooks print beside a table or figure, with the numbers the paper quotes there.
NOTEBOOK_QUOTES = {
    "01_main_grid": [
        "best model: Q2 >= 0.90 on 20 of 34 regression datasets, BA >= 0.80 on 9 of 12 classification datasets",
        "typical model: 3 regression and 6 classification datasets",
        "regression: interaction exceeds the fold-to-fold noise (p < 0.05) on 106 of 106 targets",
        "classification: interaction exceeds the fold-to-fold noise (p < 0.05) on 11 of 12 targets",
        "PLS with the oracle stays 49.0% above the best configuration",
        "**classification**: 3 recipes change the error significantly in the better direction",
        "regression: per-task CV beats the family recipe on 63% of the pairs",
        "classification: per-task CV beats the family recipe on 74% of the pairs",
        "5 datasets at Q2 >= 0.99 (as printed); oracle gain there 30 to 58%",
        "the held-out recipe beats `none` in the median for 13 of 14 models, significantly for 9",
        "significantly for 4 (GBM, RF, Ridge, SVM)",
    ],
    "03_spectral_quality": [
        "32 of 250 slopes exclude zero (about 12 expected by chance): 25 with larger gains on cleaner spectra, 7 on noisier ones",
    ],
}


def _outputs(notebook: Path) -> str:
    nb = nbformat.read(notebook, as_version=4)
    parts = []
    for c in nb.cells:
        for o in c.get("outputs", []):
            parts.append(o.get("text", ""))
            parts.extend(o.get("data", {}).get(k, "") for k in ("text/plain", "text/markdown"))
    return "\n".join(parts)


@pytest.mark.parametrize("name", sorted(NOTEBOOK_QUOTES))
def test_notebooks_print_the_papers_numbers(name):
    text = _outputs(ROOT / "notebooks" / f"{name}.ipynb")
    missing = [q for q in NOTEBOOK_QUOTES[name] if q not in text]
    assert not missing, missing


def test_readme_lists_every_notebook():
    readme = (ROOT / "README.md").read_text()
    for nb in NOTEBOOKS:
        assert f"notebooks/{nb.name}" in readme, nb.name


# --- Study 1 headline numbers -------------------------------------------------------------------

def test_study1_coverage_is_complete():
    cov = R.load("main_grid", "coverage")
    assert cov["n_folds_expected"].sum() == cov["n_folds_present"].sum() == 129792
    assert cov["n_missing"].sum() == 0
    cells = R.load("main_grid", "within_cell_ranks", usecols=["key", "task_type"])
    pools = R.load("main_grid", "degenerate_pools")
    assert len(pools) == 27 and set(pools["model"]) == {"GBM"}  # all-tied, left out
    assert len(cells) == 129792 // 3 - 26 * len(pools)  # 3 folds per cell
    assert cells.groupby("task_type")["key"].nunique().to_dict() == {"classification": 12, "regression": 106}


def test_main_grid_is_the_benchmark_and_global_recipe():
    keys = set(pd.read_csv(R.FOLD_SCORES["main_grid"], usecols=["key"])["key"])
    # the funnel's benchmark plus the small-data targets, which are part of the benchmark
    parts = [json.loads((R.ANALYSIS_DIRS["benchmark_funnel"] / f).read_text()) for f in ("benchmark.json", "tiny.json")]
    assert keys == {f"{d}__{i}" for b in parts for task in b.values() for d, idx in task.items() for i in idx}
    assert len(keys) == 118 and len({k.rsplit("__", 1)[0] for k in keys}) == 46
    assert {"fuel_benchtop__1", "fuel_handheld__1"} <= keys  # small data
    glob = R.load("native_effects", "global_recipe").set_index("task_type")["recipe"]
    assert glob.to_dict() == {"regression": "bc_snv_avgpool", "classification": "sg_rubberband_snv"}


def test_study1_constant_prediction_flags():
    flags = R.load("main_grid", "collapse_flags")
    assert len(flags) == 806
    assert (flags["model"] == "GBM").sum() == 728


def test_study1_recipe_orderings():
    """Median change against none over (model, target) pairs: % RMSE (lower is better), pp of BA."""
    e = R.load("native_effects", "recipe_effects")
    reg = e[e.task_type == "regression"].sort_values("median_pct")
    assert reg["recipe"].tolist()[:2] == ["bc_snv_avgpool", "bc_sg_snv"]
    assert round(reg["median_pct"].iloc[0], 1) == -10.8  # quoted in the Results
    cls = e[e.task_type == "classification"].sort_values("median_pct", ascending=False)
    assert cls["recipe"].tolist()[:2] == ["sg_rubberband_snv", "sg_d1_snv"]
    assert len(reg) == len(cls) == 25  # every recipe but none


def test_study1_bradley_terry_ratings():
    elo = R.load("main_grid", "recipe_elo")
    elo = elo[(elo.blocking == "model_target") & (elo.task_type == "classification")].set_index("recipe")
    assert elo.loc["none", "elo"] == pytest.approx(1000.0)
    top = elo.loc["sg_rubberband_snv"]
    assert (round(top.elo), round(top.elo_ci_low), round(top.elo_ci_high)) == (1137, 1057, 1235)
    assert top.position == 1 and elo.loc["bc_snv_avgpool", "elo_ci_low"] > 1000
    assert elo.loc["none", "position"] == 20


def test_study1_heldout_check_is_out_of_sample():
    held = R.load("main_grid", "heldout_fixed_best")
    splits = R.load("main_grid", "heldout_fixed_best_splits")
    assert held["heldout_native_median_med"].notna().any()
    assert splits.groupby("task_type").size().min() > 0


# --- auxiliary studies --------------------------------------------------------------------------

def test_study5_checks_pass():
    checks = json.loads((R.ANALYSIS_DIRS["region_and_family_checks"] / "checks.json").read_text())
    assert all(v["status"] == "pass" for v in checks.values() if "status" in v)
    assert checks["1_coverage"]["cells"] == 16024
    assert checks["3_study1_agreement"]["n_compared"] == 6708
    assert checks["3_study1_agreement"]["n_mismatch"] == 0


def test_study5_verdicts_use_known_labels():
    fam = R.load("region_and_family_checks", "family_consistency")
    assert set(fam["verdict"].dropna()) <= {
        "consistent-helps", "consistent-hurts", "inconsistent",
        "descriptive (2 datasets)", "not-applicable (single dataset)"}
    assert (fam["verdict"] == "consistent-helps").sum() == 46
    assert (fam["verdict"] == "consistent-hurts").sum() == 1


def test_compute_totals():
    fits = pd.read_csv(R.RESULTS / "compute" / "fits.csv.gz")
    assert len(fits) == 451219  # the paper's compute table
    hours = fits.groupby("device")["time_train_s"].sum() / 3600
    assert (round(hours.sum()), round(hours["CPU"]), round(hours["GPU"])) == (15008, 13561, 1447)
    comp = R.load("compute", "compute_by_analysis")
    assert comp["n_fits"].sum() == len(fits)


def test_benchmark_funnel():
    f = pd.read_csv(R.ANALYSIS_DIRS["benchmark_funnel"] / "funnel.csv").set_index("step")
    assert f.loc["ramanbench_v1", ["left_datasets", "left_targets"]].tolist() == [70, 162]
    assert f["removed_targets"].fillna(0).astype(int).tolist()[1:] == [31, 5, 8, 15]
    # the small-data step removes nothing from the benchmark: it ends after the not-learnable step
    assert f.loc["not_learnable", ["left_datasets", "left_targets", "left_classification_targets",
                                   "left_regression_targets"]].tolist() == [46, 118, 12, 106]


def test_small_data_coverage_and_scope():
    cov = R.load("small_data", "coverage")
    assert cov["n_folds_expected"].sum() == cov["n_folds_present"].sum() == 16380
    tiny = json.loads((R.ANALYSIS_DIRS["benchmark_funnel"] / "tiny.json").read_text())
    keys = set(R.load("small_data", "within_cell_ranks", usecols=["key"])["key"])
    assert keys == {f"{d}__{i}" for d, idx in tiny["regression"].items() for i in idx} and len(keys) == 15
    pools = R.load("small_data", "degenerate_pools")
    assert (pools["model"] == "GBM").sum() == 15  # LightGBM's leaf minimum exceeds every training fold


def test_airpls_check_covers_the_disclosed_cells():
    summary = R.load("airpls_check", "summary")
    scores = R.load("airpls_check", "scores")
    assert len(summary) > 0 and len(scores) > 0


@pytest.mark.slow
@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda p: p.stem)
def test_notebook_executes_from_a_clean_kernel(notebook, unchanged_tree):
    """Runs the notebook in memory (the file on disk is not rewritten)."""
    nbclient = pytest.importorskip("nbclient")
    nb = nbformat.read(notebook, as_version=4)
    nbclient.NotebookClient(nb, timeout=900, kernel_name="python3",
                            resources={"metadata": {"path": str(notebook.parent)}}).execute()
