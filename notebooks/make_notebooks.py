"""Write and execute the notebooks in this folder, one per part of the paper.

The notebooks are generated: edit their cells here, not in the .ipynb files, then run

    PYTHONPATH=src python notebooks/make_notebooks.py [notebook ...]   # default: all

(needs the notebooks and dev extras; every cell reads the published results).
"""
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

NB = Path(__file__).resolve().parent

SETUP = '''import numpy as np
import pandas as pd
from IPython.display import Image, Markdown, display

from ramanprep import results as R

pd.set_option("display.max_rows", 200)
pd.set_option("display.width", 200)
NAMES = R.model_names()


def pct(m, lo=None, hi=None, digits=1):
    """A median with its interval, as the paper prints it."""
    return R.ci(m, lo, hi, digits) if lo is not None else f"{m:.{digits}f}"


def gain_to_change(g, task):
    """Native gain (minus the log RMSE ratio; the balanced-accuracy difference) to % RMSE or pp."""
    return 100 * (np.exp(-g) - 1) if task == "regression" else 100 * g'''

M, C = "md", "code"

NOTEBOOKS = {}

NOTEBOOKS["00_overview"] = [
    (M, """# Overview: benchmark, models, recipes and compute

Code, configurations and analysis outputs of the paper
*Does machine learning on Raman spectra still need preprocessing? A benchmark from chemometrics to tabular foundation models*.
Each notebook reproduces the tables and figures of one part of the paper from the CSV files under `results/`; nothing is refitted.

| Notebook | Part of the paper |
|---|---|
| `00_overview` | Methods: benchmark, models, recipes, compute |
| `01_main_grid` | Results: recipe effects, model against recipe choice, selection strategies, pooling |
| `02_robustness_checks` | Robustness checks: model hyperparameters, preprocessing parameters, airPLS form |
| `03_spectral_quality` | Spectral quality: quality proxy, acquisition time, averaging |
| `04_region_checks` | Spectral regions: Microgel fingerprint, Sugar range, MSC fitting region |
| `05_small_data` | Small data: the 15 targets with fewer than 50 labeled spectra |
| `06_recipe_selectors` | Recipe choice from dataset descriptors (ESI) |"""),
    (C, SETUP + "\nimport json"),
    (M, """## The benchmark

RamanBench v1's 162 targets pass four filters: provider-preprocessed spectra, trivial targets, targets no model learns, and targets with fewer than 50 labeled spectra (`scripts/build_benchmark_funnel.py`)."""),
    (C, '''funnel = pd.read_csv(R.ANALYSIS_DIRS["benchmark_funnel"] / "funnel.csv")
funnel'''),
    (C, '''cells = R.load("main_grid", "within_cell_ranks")
ds = cells.groupby(["task_type", "domain", "dataset"]).key.nunique().rename("targets").reset_index()
ds.groupby(["task_type", "domain"]).agg(datasets=("dataset", "size"), targets=("targets", "sum"))'''),
    (M, "## Models and recipes"),
    (C, '''models = cells[["model", "model_family"]].drop_duplicates().sort_values(["model_family", "model"])
models["label"] = models.model.map(NAMES)
models.reset_index(drop=True)'''),
    (C, '''names = json.loads((R.CONFIGS / "preprocessing_display_names.json").read_text())
recipes = sorted(cells.recipe.unique())
pd.DataFrame({"recipe": recipes, "steps": [names[r] for r in recipes]})'''),
    (M, """## Compute

Only fits whose results enter a reported analysis are counted, each once.
Hours are summed training times per fit, so they are lower bounds (no queueing, data loading or failed attempts).
Source: `scripts/collect_compute_used.py`, from the per-fit list `results/compute/fits.csv.gz`."""),
    (C, 'R.load("compute", "compute_by_analysis").round(1)'),
    (C, '''bym = R.load("compute", "compute_by_model")
bym["model"] = bym.model.map(NAMES).fillna(bym.model)
bym[["model", "device", "n_targets", "n_fits", "train_h"]].round(2)'''),
]

NOTEBOOKS["01_main_grid"] = [
    (M, """# Main grid

The benchmark crosses **26 preprocessing recipes** with **15 models** from five families on **104 Raman prediction targets from 39 datasets** (91 regression, 13 classification).
Every model–recipe–target configuration is scored on the first repeat of three-fold cross-validation (114,582 fits).
The measure is the change against no preprocessing (`none`) for the same model and target: % change in RMSE (regression, lower is better) and percentage points (pp) of balanced accuracy (classification, higher is better).
Summaries are medians over (model, target) pairs with 95% dataset-clustered bootstrap intervals; regression and classification are never pooled.

Sources: `scripts/analyze_prep_effects_kfold.py` (`results/main_grid/analysis/`), `scripts/analyze_study1_native_effects.py` (`results/main_grid/native_effects/`), figures by `scripts/plot_study1_native.py` and `scripts/plot_prep_effects_kfold.py`."""),
    (C, SETUP),
    (M, "## Grid and coverage"),
    (C, '''cov = R.load("main_grid", "coverage")
cells = R.load("main_grid", "within_cell_ranks")
pools = R.load("main_grid", "degenerate_pools")
print(f"folds expected {cov.n_folds_expected.sum():,}, present {cov.n_folds_present.sum():,}")
print(f"{len(pools)} (model, target) pools in which all recipes tie are left out ({', '.join(sorted(set(pools.model)))})")
cells.groupby("task_type").agg(models=("model", "nunique"), recipes=("recipe", "nunique"),
                               targets=("key", "nunique"), datasets=("dataset", "nunique"))'''),
    (M, """## Effect of each recipe relative to no preprocessing

Median change against `none` over all (model, target) pairs, the share of pairs worse than `none`, and the median training-time multiplier.
The global recipe is the one with the lowest median change per task type (`native_effects/global_recipe.csv`)."""),
    (C, '''eff = R.load("native_effects", "recipe_effects")
glob = R.load("native_effects", "global_recipe").set_index("task_type").recipe
for task, unit in [("regression", "% RMSE"), ("classification", "pp BA")]:
    t = eff[eff.task_type == task].sort_values("median_pct", ascending=task == "regression")
    out = pd.DataFrame({"recipe": t.recipe,
                        f"median change ({unit})": [pct(m, l, h) for m, l, h in zip(t.median_pct, t.median_lo_pct, t.median_hi_pct)],
                        "worse than none": t.share_worse_than_none.map("{:.0%}".format),
                        "time x": t.time_multiplier.round(1)}).reset_index(drop=True)
    out.index += 1
    display(Markdown(f"**{task}** (global recipe: `{glob[task]}`)"))
    display(out)'''),
    (C, 'display(Image(R.figure("native_effects", "effect_map")))'),
    (M, """### Rank tests

Friedman test with Nemenyi post-hoc test at the 5% level, one block per (model, target) pair.
Recipes joined by a bar in the critical-difference diagram are not separated."""),
    (C, '''cd = R.load("main_grid", "cd_friedman_nemenyi")
cd = cd[cd.blocking == "model_target"].copy()
count = lambda s: len([x for x in str(s).split(";") if x and x != "nan"])
cd["better than none"] = cd.separated_better_than_none.map(count)
cd["worse than none"] = cd.separated_worse_than_none.map(count)
cd[["task_type", "n_blocks", "k_recipes", "cd", "friedman_p", "best_recipe", "none_position",
    "better than none", "worse than none"]].round({"cd": 2})'''),
    (C, '''for task in ["regression", "classification"]:
    display(Image(R.figure("main_grid", f"cd_diagram_{task}")))'''),
    (M, """## Model choice against recipe choice

Per target, the variance of the configuration scores splits into model, recipe and model × recipe shares (medians over targets)."""),
    (C, '''v = R.load("native_effects", "variance_summary")
v[v.subset == "all"][["task_type", "n_targets", "median_share_model", "median_share_recipe",
                      "median_share_interaction", "median_share_noise"]].round(2)'''),
    (C, 'display(Image(R.figure("native_effects", "variance_shares")))'),
    (M, """## How much each model gains from preprocessing

Per model, the median change against `none` of the global recipe, the family recipe, the model's own best recipe, per-task CV (the recipe chosen inside each training fold) and the oracle (the best recipe per target, an upper bound)."""),
    (C, '''g = R.load("native_effects", "model_gains")
rules = [("global", "global"), ("family", "family"), ("fixed_best", "model's best"), ("nested", "per-task CV"), ("oracle", "oracle")]
for task in ["regression", "classification"]:
    t = g[g.task_type == task]
    out = pd.DataFrame({"model": t.model.map(NAMES), "family": t.family, "best recipe": t.fixed_best_recipe})
    for col, label in rules:
        out[label] = [pct(m, l, h) for m, l, h in zip(t[f"{col}_median_pct"], t[f"{col}_median_lo_pct"], t[f"{col}_median_hi_pct"])]
    display(Markdown(f"**{task}** ({'% RMSE' if task == 'regression' else 'pp BA'})"))
    display(out.reset_index(drop=True))'''),
    (M, """### Held-out check

The model's best recipe is chosen on a random half of the dataset families and scored on the targets of the other half (200 splits); the interval is a dataset-clustered bootstrap that reruns the splits."""),
    (C, '''hb = R.load("main_grid", "heldout_bootstrap")
hb.assign(model=hb.model.map(NAMES))[["task_type", "model", "heldout_median", "ci_lo", "ci_hi"]].round(2)'''),
    (C, '''display(Image(R.figure("native_effects", "sensitivity_vs_heldout")))
display(Image(R.figure("native_effects", "model_gap")))'''),
    (M, """## Recipe-selection strategies

Median change against `none` over all (model, target) pairs under each rule.
`family` and `transferred` (the per-model recipe) are chosen on the other datasets; `per-task CV` chooses inside each training fold; the oracle is in-sample."""),
    (C, '''sr = R.load("native_effects", "selection_rules")
keep = {"snv": "snv everywhere", "global": "global recipe", "family": "family recipe", "transferred": "per-model recipe",
        "nested": "per-task CV", "oracle": "oracle"}
sr = sr[sr.rule.isin(keep)].copy()
sr["rule"] = sr.rule.map(keep)
sr["median change"] = [pct(m, l, h) for m, l, h in zip(sr.median_pct, sr.median_lo_pct, sr.median_hi_pct)]
sr["worse than none"] = sr.share_worse_than_none.map("{:.0%}".format)
sr[["task_type", "rule", "median change", "worse than none"]].reset_index(drop=True)'''),
    (M, """### The family recipe

The regression recipe with the lowest median change over each model family's (model, target) pairs, with the number of leave-one-dataset-family-out runs that choose the same recipe."""),
    (C, '''fr = R.load("native_effects", "family_recipes_by_median")
fr[["family", "recipe", "median_pct", "worse_pct", "snv_median_pct", "held_out", "models_preferring_other"]].round(1)'''),
    (M, """## Pooling along the spectral axis

Paired contrasts per (model, target): pooling after `bc_snv` (`bc_snv_avgpool` against `bc_snv`), pooling alone (`avgpool` against `none`) and decimation against average pooling."""),
    (C, '''pool = pd.read_csv(R.ANALYSIS_DIRS["main_grid"] / "pooling" / "contrasts.csv")
pool["models"] = pool["models"].replace(R.FAMILY_NAMES)
pool["median change"] = [pct(m, l, h) for m, l, h in zip(pool.median_pct, pool.median_lo_pct, pool.median_hi_pct)]
pool[["task_type", "contrast", "models", "median change", "share_worse_than_none", "n_pairs"]].round(2)'''),
    (M, "## Speed and the distance to the best configuration"),
    (C, 'display(Image(R.figure("main_grid", "speed_vs_score")))'),
    (M, """## Sensitivity: SERS datasets

The recipe orderings with and without the eight SERS datasets."""),
    (C, 'R.load("sers_sensitivity", "sers_sensitivity_summary").round(2)'),
]

NOTEBOOKS["02_robustness_checks"] = [
    (M, """# Robustness checks

* **Model hyperparameters:** PLS, PCR and PCA-LDA choose their number of components and ridge its penalty by inner CV; the SVM is tuned by random search. The tuned fits are compared with the benchmark's default fits on all 104 targets.
* **Preprocessing parameters:** 12 parameter groups are swept around the benchmark's defaults on the 104 targets.
* **airPLS weight update:** the printed form of Zhang et al. (2010), which RamanBench implements, against the authors' reference code.

Changes are % RMSE (regression) and pp of balanced accuracy (classification), medians over (model, target) pairs with dataset-clustered 95% intervals."""),
    (C, SETUP),
    (M, "## Model hyperparameters"),
    (C, '''tc = R.load("tuned_models_comparison", "tuned_change_median")
tc["change (tuned vs default)"] = [f"{gain_to_change(m, t):.1f} ({gain_to_change(lo if t == 'classification' else hi, t):.1f} to "
                                   f"{gain_to_change(hi if t == 'classification' else lo, t):.1f})"
                                   for m, lo, hi, t in zip(tc.gain_native_median, tc.gain_native_median_ci_lo,
                                                           tc.gain_native_median_ci_hi, tc.task_type)]
tc.assign(model=tc.model.map(NAMES))[["task_type", "model", "change (tuned vs default)", "n_pairs"]]'''),
    (M, "Recipe orderings by median change against `none`, default against tuned hyperparameters, and the best recipe of each model:"),
    (C, '''no = R.load("tuned_models_comparison", "native_orderings_A")
display(no.groupby("task_type").spearman.first().round(2))
best = R.load("tuned_models_comparison", "native_best_recipes")
best[best.best != best.best_A][["task_type", "model", "best", "best_A"]].rename(columns={"best": "default", "best_A": "tuned"})'''),
    (M, "## Preprocessing parameters\n\nThe best swept value per parameter group, by the median change against the group's default; the interval re-selects the best value in every bootstrap resample."),
    (C, '''import json
b = R.load("parameter_sweep", "kfold_param_ablation_best_median")
fmt = lambda s: ", ".join(f"{k.replace('prep_', '')}={v:g}" for k, v in json.loads(s).items())
b["default"] = b.default_value.map(fmt)
b["best"] = b.best_value.map(fmt)
b["change"] = [f"{gain_to_change(m, t):.2f}" for m, t in zip(b.gain_native_median, b.task_type)]
b[["task_type", "knob_group", "default", "best", "best_is_default", "change", "selection_stability", "n_pairs"]] \\
    .sort_values(["task_type", "knob_group"]).reset_index(drop=True)'''),
    (M, "For scale: the benchmark recipes' median change against `none` on the sweep's (model, target) pairs."),
    (C, '''br = R.load("parameter_sweep", "benchmark_recipe_effects_on_sweep_pairs")
br.sort_values("change_pct_or_pp", ascending=False).groupby("task_type").head(3).round(2)'''),
    (M, "Would the best values change a model's order of the recipes? Place changes against the order with the sweep's default values:"),
    (C, '''flips = R.load("parameter_sweep", "kfold_param_ablation_study1_rank_flips")
fam = flips[flips.selection == "family"]
fam.groupby("task_type").apply(lambda g: pd.Series({
    "(group, model) cases": len(g),
    "median |place change|": g.position_change_tuned_vs_default.abs().median(),
    "best recipe changes": int(g.fixed_best_changed_by_tuning.sum()),
}))'''),
    (M, """## airPLS weight update: printed against reference form

Both forms, each followed by SNV, fitted with scikit-learn PLS, ridge and kNN on the datasets with at most 3,000 spectra (`scripts/airpls_check_summary.py`)."""),
    (C, '''s = R.load("airpls_check", "summary").iloc[0]
print(f"{s.n_configs} regression configurations on {s.n_datasets_regression} datasets")
print(f"median |RMSE change| {s.median_abs_pct:.1f}%, 90th percentile {s.p90_abs_pct:.1f}%, max {s.max_abs_pct:.0f}% ({s.max_dataset}, {s.max_model})")
print(f"reference form better in {s.share_reference_better:.0%} of configurations")'''),
    (M, "The tree ensembles refitted with the reference form under `airpls_snv` and `prep_ensemble` (`scripts/airpls_reference_trees.py`):"),
    (C, '''t = R.load("airpls_reference_trees", "summary")
t[["recipe", "n_targets", "n_pairs", "median_pct", "lo_pct", "hi_pct", "share_moved_5pct"]].round(2)'''),
]

NOTEBOOKS["03_spectral_quality"] = [
    (M, """# Spectral quality

Four checks ask whether recipe benefit tracks spectral quality: a label-free quality proxy, two acquisition times of the same mixtures, and averaging of replicate spectra and of spectra from several instruments.

Sources: `scripts/native_quality_slopes.py`, `scripts/analyze_region_checks_all_models.py`, `scripts/analyze_replicate_averaging.py`, `scripts/analyze_cross_instrument_averaging.py`; figures by `scripts/plot_quality_proxy.py` and `scripts/plot_averaging.py`."""),
    (C, SETUP),
    (M, """## Quality proxy

Per recipe and model family, the slope of the gain over `none` against the dataset's quality proxy (per 10 dB), fitted within application domains, with a dataset bootstrap interval."""),
    (C, '''q = R.load("main_grid", "spectral_quality_effects")
q = q[q.quality_beta_ci_low.notna()].copy()
q["excludes zero"] = (q.quality_beta_ci_low > 0) | (q.quality_beta_ci_high < 0)
print(f"{q['excludes zero'].sum()} of {len(q)} slopes exclude zero (about {0.05 * len(q):.0f} expected by chance)")
q[q["excludes zero"]].groupby(["task_type", "model_family"]).size().rename("slopes")'''),
    (C, 'display(Image(R.figure("spectral_quality", "quality_proxy")))'),
    (M, """## Acquisition time

The Sugar mixtures at high (5 s) and low (0.5 s) SNR, four regression targets.
Contrast: the recipe's benefit over `none` (log RMSE ratio) on the low-SNR acquisition minus that on the high-SNR one, positive when the recipe helps more on the noisier spectra."""),
    (C, '''c = R.load("region_checks_all_models", "sugar_snr_contrast")
subset = "all" if "all" in set(c.subset) else "cpu"
c[c.subset == subset][["level", "name", "median", "share_pos", "n_cells"]].round(3).reset_index(drop=True)'''),
    (M, """## Averaging spectra of one sample

Replicate spectra of one instrument (ten datasets): the change in RMSE of a model trained on group-mean spectra against the same model trained on single spectra with its predictions averaged within each group (positive: averaging the spectra is worse)."""),
    (C, '''s = R.load("replicate_averaging", "summary")
p = s[(s.run == "main") & (s.tier == "primary") & s.measure.isin(["benefit_log", "pred_averaging_gain"])].copy()
p["% RMSE"] = [R.ci(100 * (np.exp(-m) - 1), 100 * (np.exp(-h) - 1), 100 * (np.exp(-l) - 1), 1)
               for m, l, h in zip(p["median"], p.ci_lo, p.ci_hi)]
p.pivot(index="recipe", columns="measure", values="% RMSE")'''),
    (M, "Spectra of one sample from 2, 4 or 8 instruments (three targets): `dose_N` against single spectra, `spec_vs_pred_N` against averaging the predictions over the same instruments, both in % RMSE (negative: the averaged spectra are better)."),
    (C, '''c = R.load("cross_instrument_averaging", "summary")
c = c[(c.run == "main") & c.measure.str.match(r"(dose|spec_vs_pred)_\\d")]
c.assign(pct_rmse=100 * (np.exp(-c["median"]) - 1))[["measure", "median", "pct_rmse", "targets_agree_in_sign"]].round(3)'''),
    (C, 'display(Image(R.figure("spectral_quality", "averaging")))'),
]

NOTEBOOKS["04_region_checks"] = [
    (M, """# Spectral regions

Three checks ask whether a restricted spectral range does better than the full spectrum, as the model input (Microgel fingerprint region, Sugar 400–1800 cm⁻¹) or as the range on which MSC is fitted (Lange bioprocess substrates, 1500–2000 cm⁻¹).
With one dataset per check, the results are descriptive.

Sources: `scripts/analyze_microgel_fp_kfold.py`, `scripts/analyze_region_checks_all_models.py`."""),
    (C, SETUP),
    (M, """## Microgel fingerprint region

The fingerprint variant of the Microgel dataset fitted like the benchmark datasets, against the global variant's benchmark fits: change in RMSE of the fingerprint input (negative: the fingerprint input is better)."""),
    (C, '''mg = R.ANALYSIS_DIRS["microgel_region"]
display(pd.read_csv(mg / "summary.csv").round(1))
bm = pd.read_csv(mg / "by_model.csv")
bm.assign(model=bm.model.map(NAMES)).round(1)'''),
    (C, 'pd.read_csv(mg / "by_recipe.csv").round(1)'),
    (M, """## Sugar spectral range

The source pipeline's 400–1800 cm⁻¹ input against the global spectrum, on both acquisitions: median change in RMSE of the restricted input (negative: the restricted input is better).
Rows `all`: the 14 regression models (the paper's numbers); `cpu`: the eight CPU models alone. `prep_ensemble` is left out, because its blocks run without the crop."""),
    (C, '''sr = R.load("region_checks_all_models", "sugar_region")
sr[sr.level.isin(["ALL", "model"])].pivot_table(index=["subset", "level", "name"], columns="snr_arm",
                                                values="median_pct_rmse").round(1)'''),
    (M, """## MSC fitting region

MSC fitted on the 1500–2000 cm⁻¹ interval against the full spectrum (`delta_vs_full`, % RMSE in `median_pct_rmse`), with plain MSC and with baseline correction and smoothing first; `targets_pos_median`: targets on which the restricted fit is better (median over models), with a sign test over the eight targets. Subsets as above."""),
    (C, '''lm = R.load("region_checks_all_models", "lange_msc_region")
lm[["subset", "context", "contrast", "median_pct_rmse", "targets_pos_median", "n_targets", "sign_test_p_targets_median"]].round(3)'''),
]

NOTEBOOKS["05_small_data"] = [
    (M, """# Small data

The benchmark leaves out targets with fewer than 50 labeled spectra.
The small-data ablation repeats the comparison on the 15 such regression targets from 10 datasets that pass the benchmark's other filters (14–45 labeled spectra), with the 26 recipes and all models.
The two gasoline instruments record the same samples, so they form one sample series: fixed recipes are chosen on the other series and the bootstrap resamples series.

Sources: `scripts/analyze_small_n_study.py` (`results/small_data/analysis/`), the small-data rows of `scripts/analyze_study1_native_effects.py` and `scripts/tiny_mechanism_check.py`."""),
    (C, SETUP),
    (M, "## Coverage and all-tied pools"),
    (C, '''cov = R.load("small_data", "coverage")
deg = R.load("small_data", "degenerate_pools")
print(f"folds {cov.n_folds_present.sum():,} of {cov.n_folds_expected.sum():,}; {len(deg)} all-tied (model, target) pools left out")
deg.groupby("model").size().rename("pools")'''),
    (M, "## Selection rules on small data\n\nMedian change in RMSE against `none` over (model, target) pairs, small-data targets against the benchmark's targets."),
    (C, '''ts = R.load("native_effects", "tiny_selection")
ts["median change"] = [pct(m, l, h) for m, l, h in zip(ts.median_pct, ts.median_lo_pct, ts.median_hi_pct)]
ts.pivot(index="rule", columns="sample_size", values="median change")'''),
    (M, "## Recipe ordering against the benchmark"),
    (C, '''no = R.load("small_data", "native_orderings_vs_benchmark")
print(f"Spearman correlation of the orderings: {no.spearman.iloc[0]:.2f} ({no.spearman_lo.iloc[0]:.2f} to {no.spearman_hi.iloc[0]:.2f})")
no[["recipe", "rank_ref", "rank_other"]].rename(columns={"rank_ref": "benchmark", "rank_other": "small data"}).head(10)'''),
    (M, "## Per-task CV against the fixed recipes\n\nPer target, the median change over models; per-task CV against the global and the family recipe, by target size."),
    (C, '''gaps = R.load("small_data_mechanism", "paired_gaps")
gaps[["group", "ref", "n_targets", "better", "worse", "median_gap_pct", "median_lo_pct", "median_hi_pct"]].round(1)'''),
    (C, '''tfm = R.load("small_data_mechanism", "tfm_gap")
tfm.round(1)'''),
]

NOTEBOOKS["06_recipe_selectors"] = [
    (M, """# Recipe choice from dataset descriptors (ESI)

Can descriptors of a dataset choose the recipe better than a fixed recipe?
The selectors are trained on the per-fold change against `none`; label-using descriptors are computed per outer fold from its training rows.
Summaries are per task type: medians over (model, target) pairs, with family-clustered intervals, in % RMSE or pp of balanced accuracy (`*_pts` columns: gain over the reference).

Sources: `scripts/select_recipe_model_aware.py`, `scripts/model_aware_vs_family.py`, `scripts/model_aware_nested_reference.py` (`results/descriptor_selector/model_aware_bacc/`)."""),
    (C, SETUP),
    (M, "## Model-aware selectors against the family recipe"),
    (C, '''d = R.RESULTS / "descriptor_selector" / "model_aware_bacc"
s = pd.read_csv(d / "summary_vs_family_fixed_best.csv")
s[["group", "method", "features", "n_targets", "n_pairs", "median_pts", "gain_pts", "gain_lo_pts", "gain_hi_pts"]] \\
    .sort_values(["group", "gain_pts"], ascending=[True, False]).round(2).reset_index(drop=True)'''),
    (M, "## Per-task CV in the selectors' units"),
    (C, '''n = pd.read_csv(d / "nested_reference.csv")
n[["group", "method", "n_pairs", "median_pts", "vs_transferred_pts", "vs_transferred_lo_pts", "vs_transferred_hi_pts"]].round(2)'''),
]


def build(name, cells):
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_markdown_cell(s) if k == M else nbformat.v4.new_code_cell(s) for k, s in cells]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(NB)}}).execute()
    nbformat.write(nb, NB / f"{name}.ipynb")


if __name__ == "__main__":
    only = sys.argv[1:] or list(NOTEBOOKS)
    for i, name in enumerate(only, 1):
        print(f"[{i}/{len(only)}] {name}", flush=True)
        build(name, NOTEBOOKS[name])
    print(f"done: {len(only)} notebooks", flush=True)
