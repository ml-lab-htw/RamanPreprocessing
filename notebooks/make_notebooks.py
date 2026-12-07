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
Each notebook reproduces the tables and figures of one part of the paper from the CSV files under `results/`, in the paper's order; nothing is refitted.
The LaTeX tables as the paper prints them are in `results/paper_tables/`.

| Notebook | Part of the paper | Tables and figures |
|---|---|---|
| `00_overview` | Methods; ESI datasets, recipes, compute | Tables 2, 3, S1, S2, S11 |
| `01_main_grid` | Results 4.1–4.3; ESI additional results of the benchmark | Figures 1–6, Table 4; Tables S3–S7, Figures S1, S2 |
| `02_robustness_checks` | Results 4.4.1; ESI robustness checks | Tables S9, S10 |
| `03_spectral_quality` | Results 4.4.2; ESI spectral quality | Figures S3, S4 |
| `04_region_checks` | Results 4.4.2; ESI spectral regions | |
| `05_small_data` | Results 4.3; ESI small data | Table S8 |
| `06_recipe_selectors` | ESI recipe choice from dataset descriptors | |"""),
    (C, SETUP + "\nimport json"),
    (M, """## Table 2: the benchmark funnel

Three filters take RamanBench v1's 162 targets to the benchmark's 118: provider-preprocessed spectra, trivial targets and targets no model learns (`scripts/build_benchmark_funnel.py`).
The file's last step (`tiny`, fewer than 50 labeled spectra) is not applied: since the small-data merge these 15 targets are part of the benchmark."""),
    (C, '''funnel = pd.read_csv(R.ANALYSIS_DIRS["benchmark_funnel"] / "funnel.csv")
funnel = funnel[funnel.step != "tiny"]
funnel[["step", "removed_datasets", "removed_targets", "left_datasets", "left_targets",
        "left_regression_targets", "left_classification_targets"]].reset_index(drop=True)'''),
    (M, """## Table S1: datasets of the benchmark

Datasets and targets per task type and application domain (the full list with sources is `results/paper_tables/datasets.tex`)."""),
    (C, '''cells = R.load("main_grid", "within_cell_ranks")
ds = cells.groupby(["task_type", "domain", "dataset"]).key.nunique().rename("targets").reset_index()
ds.groupby(["task_type", "domain"]).agg(datasets=("dataset", "size"), targets=("targets", "sum"))'''),
    (M, "## Models\n\nThe 15 models in five families; PCA-LDA is fitted to classification targets only."),
    (C, '''models = cells[["model", "model_family"]].drop_duplicates().sort_values(["model_family", "model"])
models["label"] = models.model.map(NAMES)
models.reset_index(drop=True)'''),
    (M, "## Tables 3 and S2: the 26 recipes\n\n`none` is the reference; the step order inside a recipe is fixed (see the README)."),
    (C, '''names = json.loads((R.CONFIGS / "preprocessing_display_names.json").read_text())
recipes = sorted(cells.recipe.unique())
pd.DataFrame({"recipe": recipes, "steps": [names[r] for r in recipes]})'''),
    (M, """## Table S11: compute resources

Only fits whose results enter a reported analysis are counted, each once.
Hours are summed training times per fit, so they are lower bounds (no queueing, data loading or failed attempts).
Source: `scripts/collect_compute_used.py`, from the per-fit list `results/compute/fits.csv.gz`."""),
    (C, '''cba = R.load("compute", "compute_by_analysis")
part = cba.analysis.where(cba.analysis.isin(["Benchmark", "Parameter sweep"]), "Other checks")
t = cba.assign(part=part, cpu_h=cba.train_h.where(cba.device == "CPU", 0), gpu_h=cba.train_h.where(cba.device == "GPU", 0))
t = t.groupby("part", sort=False)[["n_fits", "cpu_h", "gpu_h"]].sum()
t.loc["Total"] = t.sum()
t.round(0).astype(int)'''),
    (M, "By analysis and device, and by model:"),
    (C, 'cba.round(1)'),
    (C, '''bym = R.load("compute", "compute_by_model")
bym["model"] = bym.model.map(NAMES).fillna(bym.model)
bym[["model", "device", "n_targets", "n_fits", "train_h"]].round(2)'''),
]

NOTEBOOKS["01_main_grid"] = [
    (M, """# Results: the benchmark

The benchmark crosses **26 preprocessing recipes** with **15 models** from five families on **118 Raman prediction targets from 46 datasets** (106 regression, 12 classification), 129,792 fits on the first repeat of three-fold cross-validation.
The measure is the change against no preprocessing (`none`) for the same model and target: % change in RMSE (regression, lower is better) and percentage points (pp) of balanced accuracy (classification, higher is better).
Summaries are medians over (model, target) pairs with 95% dataset-clustered bootstrap intervals; regression and classification are never pooled.

This notebook follows Results 4.1–4.3 of the main article and then the ESI section *Additional results of the benchmark*.
Sources: `scripts/analyze_prep_effects_kfold.py` (`results/main_grid/analysis/`), `scripts/analyze_study1_native_effects.py` (`results/main_grid/native_effects/`), figures by `scripts/plot_study1_native.py` and `scripts/plot_prep_effects_kfold.py`, tables by `scripts/write_study1_paper_tables.py` and `scripts/write_family_recipe_table.py`."""),
    (C, SETUP + '''

import sys
sys.path.insert(0, str(R.REPO_ROOT / "scripts"))
from recipe_rule import model_recipe_matrix

FAM = R.model_families()
RULES = {"global": "Global recipe", "family": "Family recipe", "nested": "Per-task CV", "oracle": "Oracle"}


def to_pct(log_ratio):
    """Median log RMSE ratio of a set of (model, target) pairs as % change in RMSE."""
    return 100 * (np.exp(np.nanmedian(log_ratio)) - 1)'''),
    (M, "## Grid and coverage"),
    (C, '''cov = R.load("main_grid", "coverage")
pools = R.load("main_grid", "degenerate_pools")
print(f"folds expected {cov.n_folds_expected.sum():,}, present {cov.n_folds_present.sum():,}")
print(f"{len(pools)} (model, target) pools in which all recipes tie are left out ({', '.join(sorted(set(pools.model)))})")
cells = R.load("main_grid", "within_cell_ranks")
cells.groupby("task_type").agg(models=("model", "nunique"), recipes=("recipe", "nunique"),
                               targets=("key", "nunique"), datasets=("dataset", "nunique"))'''),
    (M, """## 4.1 The model matters more than the recipe

### Figure 2: absolute performance without preprocessing

Per dataset, the median over its targets of the best model's cross-validated $Q^2$ (regression) or balanced accuracy (classification) without preprocessing, and the same for a typical model (the median over all models)."""),
    (C, 'display(Image(R.figure("native_effects", "absolute_performance")))'),
    (C, '''a = R.load("native_effects", "absolute_performance")
reg = a[a.task_type == "regression"].groupby("dataset")[["r2_none", "r2_median_none"]].median()
cls = a[a.task_type == "classification"].groupby("dataset")[["ba_none", "ba_median_none"]].median()
print(f"best model: Q2 >= 0.90 on {(reg.r2_none >= 0.90).sum()} of {len(reg)} regression datasets, "
      f"BA >= 0.80 on {(cls.ba_none >= 0.80).sum()} of {len(cls)} classification datasets")
print(f"typical model: {(reg.r2_median_none >= 0.90).sum()} regression and {(cls.ba_median_none >= 0.80).sum()} classification datasets")'''),
    (M, """### Figure 3: variance shares

Per target, the variance of the configuration scores splits into model, recipe and model × recipe shares (two-way ANOVA), with the part of the interaction that fold-to-fold noise alone would produce; medians over targets."""),
    (C, 'display(Image(R.figure("native_effects", "variance_shares")))'),
    (C, '''v = R.load("native_effects", "variance_summary")
v = v[v.subset == "all"].set_index("task_type")
display(v[["n_targets", "median_share_model", "median_share_recipe", "median_share_interaction", "median_noise_share_interaction"]].round(2))
for task in ["regression", "classification"]:
    r = v.loc[task]
    print(f"{task}: interaction exceeds the fold-to-fold noise (p < 0.05) on {round(r.share_targets_interaction_p05 * r.n_targets)} of {r.n_targets} targets")'''),
    (M, "### The other models against the TFMs\n\nThe best of the other models of a target, each with its recipe chosen per task (`nested`) or in hindsight (`oracle`), against the best TFM without preprocessing; `other_wins`: targets on which the other model is better."),
    (C, '''raw = R.load("native_effects", "raw_tfm_vs_rest")
raw[(raw.foundation == "best") & raw.other_rule.isin(["nested", "oracle"])][["task_type", "other_rule", "other_wins", "n_targets"]]'''),
    (M, """## 4.2 Which recipes help which model family

### Figure 1: distance to the best configuration against the gain

The gain under per-task CV rises with a model's distance to the best configuration without preprocessing; Spearman correlation over the models:"""),
    (C, '''display(Image(R.figure("native_effects", "model_gap")))
R.load("native_effects", "gap_vs_gain").round(2)'''),
    (M, """### Table 4: recipe selection per model family

Median change in RMSE against `none` over each family's (model, target) pairs and the share of pairs worse than `none` (%), under the global recipe, the family recipe, per-task CV and the oracle (the 95% intervals are in `results/paper_tables/family_recipes.tex`).
The rows for all models, in both task types, are the selection rules of 4.3."""),
    (C, '''P = R.load("native_effects", "selection_pairs_regression")
P["model_family"] = P.model.map(FAM)  # the column "family" is the family-recipe rule
fr = R.load("native_effects", "family_recipes_by_median").set_index("family")
glob = R.load("native_effects", "global_recipe").set_index("task_type").recipe
rows = []
for fam, g in P.groupby("model_family", sort=False):
    row = {"family": fam, "models": g.model.nunique(), "family recipe": fr.loc[fam, "recipe"]}
    for r, label in RULES.items():
        row[label] = round(to_pct(g[r]), 1)
        if r != "oracle":
            row[f"{label} worse (%)"] = round(100 * (g[r] > 1e-12).mean())
    rows.append(row)
print(f"global recipe: {glob['regression']}")
pd.DataFrame(rows).set_index("family").loc[list(R.FAMILY_NAMES.values())]'''),
    (C, '''gap = R.load("native_effects", "model_gap").set_index(["task_type", "model"])
print(f"PLS with the oracle stays {gap.loc[('regression', 'PLS'), 'gap_oracle_median_pct']:.1f}% above the best configuration")
print("models whose own best recipe differs from the family recipe:")
fr[["recipe", "models_preferring_other"]]'''),
    (M, """### Figure 4: effect map

Median change against `none` per model family and recipe; the whiskers on the right are the medians over all models with their intervals, listed below."""),
    (C, 'display(Image(R.figure("native_effects", "effect_map")))'),
    (C, '''eff = R.load("native_effects", "recipe_effects")
for task, unit in [("regression", "% RMSE"), ("classification", "pp BA")]:
    t = eff[eff.task_type == task].sort_values("median_pct", ascending=task == "regression")
    out = pd.DataFrame({"recipe": t.recipe,
                        f"median change ({unit})": [pct(m, l, h) for m, l, h in zip(t.median_pct, t.median_lo_pct, t.median_hi_pct)],
                        "worse than none": t.share_worse_than_none.map("{:.0%}".format),
                        "time x": t.time_multiplier.round(1)}).reset_index(drop=True)
    out.index += 1
    sig = t[(t.median_hi_pct < 0) if task == "regression" else (t.median_lo_pct > 0)].recipe.tolist()
    display(Markdown(f"**{task}**: {len(sig)} recipes change the error significantly in the better direction"))
    display(out)'''),
    (M, """### Figure 5: critical-difference diagrams

Friedman test with Nemenyi post-hoc test at the 5% level over (model, dataset family) blocks: a model's ranks on the targets of one family are averaged first.
Recipes joined by a bar are not significantly different."""),
    (C, '''cd = R.load("main_grid", "cd_friedman_nemenyi")
cd = cd[cd.blocking == "model_family"].copy()
split = lambda s: [x for x in str(s).split(";") if x and x != "nan"]
cd["better than none"] = cd.separated_better_than_none.map(split)
cd["worse than none"] = cd.separated_worse_than_none.map(split)
display(cd[["task_type", "n_blocks", "k_recipes", "cd", "friedman_p", "better than none", "worse than none"]].round({"cd": 2}))
for task in ["regression", "classification"]:
    display(Image(R.figure("main_grid", f"cd_diagram_{task}")))'''),
    (M, """## 4.3 Choosing a recipe for a new dataset

### Table 4, rows for all models: the selection rules

Median change against `none` over all (model, target) pairs with its interval, and the share of pairs worse than `none`."""),
    (C, '''sr = R.load("native_effects", "selection_rules")
sr = sr[sr.rule.isin(RULES)].copy()
sr["rule"] = pd.Categorical(sr.rule.map(RULES), list(RULES.values()))
sr["median change"] = [pct(m, l, h) for m, l, h in zip(sr.median_pct, sr.median_lo_pct, sr.median_hi_pct)]
sr["worse than none"] = sr.share_worse_than_none.map("{:.0%}".format)
display(sr.sort_values(["task_type", "rule"], ascending=[False, True])[["task_type", "rule", "median change", "worse than none", "n_pairs"]].reset_index(drop=True))
vf = R.load("native_effects", "rules_vs_family").set_index(["task_type", "rule"])
for task in ["regression", "classification"]:
    print(f"{task}: per-task CV beats the family recipe on {vf.loc[(task, 'nested'), 'share_better_than_family']:.0%} of the pairs")'''),
    (M, """### Figure 6: selection by dataset size

Per target, the median change in RMSE over the models; per size group, the median over its targets."""),
    (C, '''display(Image(R.figure("native_effects", "selection_by_size")))
ts = R.load("native_effects", "selection_by_target_size")
ts = ts[(ts.task_type == "regression") & (ts.models == "all") & ts.rule.isin(["global", "family", "nested"])]
ts["spectra"] = [f"{lo:.0f}-{hi:.0f}" if hi == hi and np.isfinite(hi) else f">={lo:.0f}" for lo, hi in zip(ts.n_lo, ts.n_hi)]
out = ts.pivot(index="rule", columns="spectra", values="target_median_pct")[ts.spectra.unique()].round(1)
out.loc["targets"] = ts.groupby("spectra", sort=False).n_targets.first()
out'''),
    (M, """## ESI: additional results of the benchmark

### Table S3: absolute performance

Regression per dataset: the median $Q^2$ of the best model without preprocessing and the median change in RMSE from that model to the oracle; classification per target: chance level and balanced accuracy."""),
    (C, '''P_cls = R.load("native_effects", "selection_pairs_classification")  # stored: minus the change in BA
r_all = a[a.task_type == "regression"]
reg_t = r_all.groupby("dataset").agg(targets=("key", "size"), q2_none=("r2_none", "median"))
reg_t["oracle (% RMSE)"] = P[P.key.isin(r_all.key)].groupby("dataset").oracle.agg(to_pct)
reg_t = reg_t.sort_values("q2_none", ascending=False).round(2)
print("Q2 below 0.5:", ", ".join(reg_t.index[reg_t.q2_none < 0.5]))
top = reg_t[reg_t.q2_none >= 0.99]
print(f"{len(top)} datasets at Q2 >= 0.99 (as printed); oracle gain there {-top['oracle (% RMSE)'].max():.0f} to {-top['oracle (% RMSE)'].min():.0f}%")
display(reg_t)
c = a[a.task_type == "classification"].copy()
c["oracle (pp BA)"] = c.key.map(-100 * P_cls.groupby("key").oracle.median())
c.sort_values("ba_none", ascending=False)[["dataset", "chance_ba", "ba_none", "oracle (pp BA)"]].round(2).reset_index(drop=True)'''),
    (M, "### Table S4: dataset families as the unit\n\nThe selection rules with every dataset family weighted equally (bootstrap over 14 regression and 11 classification families), beside the dataset-clustered medians of Table 4."),
    (C, '''fw = R.load("native_effects", "family_weighted")
fw = fw[(fw.kind == "rule") & fw.name.isin(RULES)].copy()
fw["rule"] = pd.Categorical(fw.name.map(RULES), list(RULES.values()))
fw["families"] = [pct(m, l, h) for m, l, h in zip(fw.family_weighted_median_pct, fw.lo_pct, fw.hi_pct)]
fw = fw.merge(sr[["task_type", "rule", "median change"]].rename(columns={"median change": "datasets"}), on=["task_type", "rule"])
fw.sort_values(["task_type", "rule"], ascending=[False, True])[["task_type", "rule", "datasets", "families", "n_families"]].reset_index(drop=True)'''),
    (M, "### Table S5: gains of each model\n\nPer model, the median change against `none` under the global and family recipes, per-task CV and the oracle."),
    (C, '''g = R.load("native_effects", "model_gains")
for task in ["regression", "classification"]:
    t = g[(g.task_type == task) & ~g.model.str.startswith("[")]
    out = pd.DataFrame({"model": t.model.map(NAMES), "family": t.family})
    for r, label in RULES.items():
        out[label] = [pct(m, l, h) for m, l, h in zip(t[f"{r}_median_pct"], t[f"{r}_median_lo_pct"], t[f"{r}_median_hi_pct"])]
    display(Markdown(f"**{task}** ({'% RMSE' if task == 'regression' else 'pp BA'})"))
    display(out.reset_index(drop=True))'''),
    (M, "### Figure S1: change of every recipe for every model"),
    (C, '''for task in ["regression", "classification"]:
    display(Image(R.figure("native_effects", f"model_recipe_change_{task}")))'''),
    (M, """### Table S6: each model's recipes

Typical: median of the model's 25 recipe effects; better: recipes better than `none`; the model's best recipe and its change; distance to each target's best configuration (% RMSE above, pp BA below) without preprocessing, with the model's best recipe, under per-task CV and the oracle; held-out: the change when the recipe is chosen on half of the dataset families and scored on the other half (median over 200 splits, dataset-clustered interval); wins: targets on which the model has the best configuration."""),
    (C, '''hb = R.load("main_grid", "heldout_bootstrap").set_index(["task_type", "model"])
for task in ["regression", "classification"]:
    M_ = model_recipe_matrix(R.ANALYSIS_DIRS["main_grid"], task).drop(columns="none")
    t = g[(g.task_type == task) & ~g.model.str.startswith("[")].set_index("model")  # "[family]" rows: family summaries
    models = t.index
    conv = (lambda x: 100 * (np.exp(x) - 1)) if task == "regression" else (lambda x: -100 * x)
    h = hb.loc[task].loc[models]
    lo, hi = np.minimum(conv(h.ci_lo), conv(h.ci_hi)), np.maximum(conv(h.ci_lo), conv(h.ci_hi))  # BA: conv flips the order
    d = gap.loc[task].loc[models]
    out = pd.DataFrame({
        "typical": M_.median(axis=1).loc[models].round(1),
        "better": ((M_ < 0) if task == "regression" else (M_ > 0)).sum(axis=1).loc[models],
        "best recipe": t.fixed_best_recipe,
        "change": [pct(m, l, u) for m, l, u in zip(t.fixed_best_median_pct, t.fixed_best_median_lo_pct, t.fixed_best_median_hi_pct)],
        "dist. none": d.gap_none_median_pct.round(1),
        "dist. best": d.gap_fixed_best_median_pct.round(1),
        "dist. per-task CV": d.gap_nested_median_pct.round(1),
        "dist. oracle": d.gap_oracle_median_pct.round(1),
        "held-out": [pct(m, a_, b_) for m, a_, b_ in zip(conv(h.heldout_median), lo, hi)],
        "wins": d.n_targets_best_config}, index=models)
    better = (hi < 0) if task == "regression" else (lo > 0)
    display(Markdown(f"**{task}**: the held-out recipe beats `none` in the median for {(h.heldout_median < 0).sum()} of {len(h)} models, "
                     f"significantly for {better.sum()} ({', '.join(NAMES[m] for m in h.index[better])})"))
    display(out.rename(index=NAMES))'''),
    (M, """### Table S7: the chemometric models against the TFMs

Per rule, the best other model of each target against the best TFM without preprocessing (`raw_tfm_vs_rest`), and each family's wins and median distance to the target's best model family (`family_wins`)."""),
    (C, '''display(raw[raw.foundation == "best"][["task_type", "other_rule", "median", "median_lo", "median_hi", "other_wins", "n_targets"]].round(3))
fwins = R.load("native_effects", "family_wins")
fwins.pivot_table(index=["task_type", "rule"], columns="family", values=["wins", "median_gap"]).round(1)'''),
    (M, "Tuned models (with their recipe chosen in hindsight) against the best TFM on raw spectra (ratio of RMSE, regression; difference in pp of BA, classification):"),
    (C, '''tv = R.load("native_effects", "tuned_vs_tfm")
tv[tv.foundation == "best"].round(3)'''),
    (M, "### Figure S2: speed against the distance to the best configuration"),
    (C, 'display(Image(R.figure("main_grid", "speed_vs_score")))'),
    (M, "The recipe choice from dataset descriptors, the last part of this ESI section, is in `06_recipe_selectors`."),
]

NOTEBOOKS["02_robustness_checks"] = [
    (M, """# Robustness checks: model and preprocessing parameters

Results 4.4.1 of the main article and the ESI section *Robustness checks*.

* **Model hyperparameters (Table S9):** PLS, PCR, PCA-LDA, ridge and the SVM refitted on all 26 recipes and the 118 benchmark targets, with their hyperparameters chosen on each training fold.
* **Preprocessing parameters (Table S10):** 12 parameter groups swept around the benchmark's defaults on the 118 targets, nine CPU models.

Changes are % RMSE (regression) and pp of balanced accuracy (classification), medians over (model, target) pairs with dataset-clustered 95% intervals.
Sources: `scripts/compare_design_arms.py` (`results/design_checks/tuned_models/`), `scripts/analyze_kfold_param_ablation.py` and `scripts/sweep_best_median.py` (`results/parameter_sweep/`)."""),
    (C, SETUP),
    (M, "## Table S9: tuned model hyperparameters\n\nChange of each tuned model against the same model with its default hyperparameters, over all recipes and targets."),
    (C, '''tc = R.load("tuned_models_comparison", "tuned_change_median")
tc["change (tuned vs default)"] = [f"{gain_to_change(m, t):.1f} ({gain_to_change(lo if t == 'classification' else hi, t):.1f} to "
                                   f"{gain_to_change(hi if t == 'classification' else lo, t):.1f})"
                                   for m, lo, hi, t in zip(tc.gain_native_median, tc.gain_native_median_ci_lo,
                                                           tc.gain_native_median_ci_hi, tc.task_type)]
tc.assign(model=tc.model.map(NAMES))[["task_type", "model", "change (tuned vs default)", "n_pairs"]]'''),
    (M, "Last row of Table S9: the best tuned model of each target, with its recipe chosen in hindsight, against the best TFM on the raw spectra (ratio of RMSE in regression, difference in pp of balanced accuracy in classification)."),
    (C, '''tv = R.load("native_effects", "tuned_vs_tfm")
tv[(tv.foundation == "best") & (tv.tuned_rule == "oracle")][["task_type", "median", "median_lo", "median_hi", "other_wins", "n_targets"]].round(3)'''),
    (M, "Recipe orderings by median change against `none`, default against tuned hyperparameters (Spearman correlation):"),
    (C, '''no = R.load("tuned_models_comparison", "native_orderings_A")
no.groupby("task_type").spearman.first().round(2)'''),
    (M, "Rank tests with the tuned fits in place, (model, dataset family) blocks as in Figure 5: recipes significantly better or worse than `none`."),
    (C, '''split = lambda s: [x for x in str(s).split(";") if x and x != "nan"]
rows = []
for arm, part in [("default", "tuned_models_main_grid"), ("tuned", "tuned_models")]:
    cd = R.load(part, "cd_friedman_nemenyi")
    for _, r in cd[cd.blocking == "model_family"].iterrows():
        rows.append({"task_type": r.task_type, "hyperparameters": arm, "better than none": len(split(r.separated_better_than_none)),
                     "worse than none": ", ".join(split(r.separated_worse_than_none)) or "-"})
pd.DataFrame(rows).sort_values(["task_type", "hyperparameters"]).reset_index(drop=True)'''),
    (M, "The SVM's three best recipes, default against tuned (median change against `none`):"),
    (C, '''s = R.load("tuned_models_comparison", "svm_recipe_change")
s.sort_values("median_change", ascending=True).groupby(["task_type", "hyperparameters"]).apply(
    lambda g: g.sort_values("median_change", ascending=g.name[0] == "regression").head(3), include_groups=False).round(1)'''),
    (M, "## Table S10: preprocessing parameters\n\nThe best swept value per parameter group, by the median change against the group's default; the interval re-selects the best value in every bootstrap resample."),
    (C, '''import json
b = R.load("parameter_sweep", "kfold_param_ablation_best_median")
fmt = lambda s: ", ".join(f"{k.replace('prep_', '')}={v:g}" for k, v in json.loads(s).items())
b["default"] = b.default_value.map(fmt)
b["best"] = b.best_value.map(fmt)
b["change"] = [f"{gain_to_change(m, t):.2f}" for m, t in zip(b.gain_native_median, b.task_type)]
b[["task_type", "knob_group", "default", "best", "best_is_default", "change", "selection_stability", "n_pairs"]] \\
    .sort_values(["task_type", "knob_group"]).reset_index(drop=True)'''),
    (M, "For scale: the benchmark recipes with the largest median gain over `none` on the sweep's (model, target) pairs."),
    (C, '''br = R.load("parameter_sweep", "benchmark_recipe_effects_on_sweep_pairs")
br.sort_values("gain_native_median", ascending=False).groupby("task_type").head(3).round(2)'''),
    (M, "Would the best values change a model's order of the recipes? Place changes against the order with the sweep's default values:"),
    (C, '''flips = R.load("parameter_sweep", "kfold_param_ablation_study1_rank_flips")
fam = flips[flips.selection == "family"]
fam.groupby("task_type").apply(lambda g: pd.Series({
    "(group, model) cases": len(g),
    "median |place change|": g.position_change_tuned_vs_default.abs().median(),
    "best recipe changes": int(g.fixed_best_changed_by_tuning.sum()),
}), include_groups=False)'''),
]

NOTEBOOKS["03_spectral_quality"] = [
    (M, """# Spectral quality

Results 4.4.2 of the main article and the ESI section *Spectral quality*: four checks ask whether recipe benefit tracks spectral quality, a label-free quality proxy, two acquisition times of the same mixtures, and averaging of replicate spectra and of spectra from several instruments.

Sources: `scripts/native_quality_slopes.py`, `scripts/analyze_region_checks_all_models.py`, `scripts/analyze_replicate_averaging.py`, `scripts/analyze_cross_instrument_averaging.py`; figures by `scripts/plot_quality_proxy.py` and `scripts/plot_averaging.py`."""),
    (C, SETUP),
    (M, """## Quality proxy (Figure S3)

Per recipe and model family, the slope of the gain over `none` against the dataset's quality proxy (per 10 dB), fitted within application domains, with a dataset bootstrap interval: 25 recipes, five families and two task types give 250 slopes.
A positive slope means the recipe helps more on cleaner spectra."""),
    (C, '''q = R.load("main_grid", "spectral_quality_effects")
q = q[q.quality_beta_ci_low.notna()].copy()
q["excludes zero"] = (q.quality_beta_ci_low > 0) | (q.quality_beta_ci_high < 0)
sig = q[q["excludes zero"]]
print(f"{len(sig)} of {len(q)} slopes exclude zero (about {0.05 * len(q):.0f} expected by chance): "
      f"{(sig.quality_beta_per_10db > 0).sum()} with larger gains on cleaner spectra, {(sig.quality_beta_per_10db < 0).sum()} on noisier ones")
sig.groupby(["task_type", "model_family"]).quality_beta_per_10db.agg(cleaner=lambda s: (s > 0).sum(), noisier=lambda s: (s < 0).sum())'''),
    (C, 'display(Image(R.figure("spectral_quality", "quality_proxy")))'),
    (M, """## Acquisition time

The Sugar mixtures at high (5 s) and low (0.5 s) SNR, four regression targets.
Contrast: the recipe's change in RMSE against `none` on the low-SNR acquisition relative to that on the high-SNR one (%), negative when the recipe helps more on the noisier spectra; `share negative`: share of the model–recipe–target configurations with a negative contrast."""),
    (C, '''c = R.load("region_checks_all_models", "sugar_snr_contrast")
subset = "all" if "all" in set(c.subset) else "cpu"
c = c[c.subset == subset].copy()
c = c.rename(columns={"median_pct_rmse": "contrast (%)", "share_pos": "share negative"})
c[["level", "name", "contrast (%)", "share negative", "n_cells"]].round(2).reset_index(drop=True)'''),
    (M, """## Averaging spectra of one sample (Figure S4)

Replicate spectra of one instrument (ten datasets): the change in RMSE of a model trained on group-mean spectra against the same model trained on single spectra with its predictions averaged within each group (`benefit_log`, positive: averaging the spectra is worse), and the gain of averaging the predictions over single predictions (`pred_averaging_gain`)."""),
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

Results 4.4.2 of the main article and the ESI section *Spectral regions*: three checks ask whether a restricted spectral range does better than the full spectrum, as the model input (Microgel fingerprint region, Sugar 400–1800 cm⁻¹) or as the range on which MSC is fitted (bioprocess substrate mixtures, 1500–2000 cm⁻¹).
With one dataset per check, the results are descriptive.

Sources: `scripts/analyze_microgel_fp_kfold.py`, `scripts/analyze_region_checks_all_models.py`."""),
    (C, SETUP),
    (M, """## Microgel fingerprint region

The fingerprint variant of the Microgel dataset fitted like the benchmark datasets, against the global variant's benchmark fits: change in RMSE of the fingerprint input (negative: the fingerprint input is better) over the 364 recipe–model configurations, per model and per recipe."""),
    (C, '''mg = R.ANALYSIS_DIRS["microgel_region"]
display(pd.read_csv(mg / "summary.csv").round(1))
bm = pd.read_csv(mg / "by_model.csv")
bm.assign(model=bm.model.map(NAMES)).round(1)'''),
    (C, 'pd.read_csv(mg / "by_recipe.csv").round(1)'),
    (M, """## Sugar spectral range

The source pipeline's 400–1800 cm⁻¹ input against the global spectrum, on both acquisitions, the 14 regression models: median change in RMSE of the restricted input (negative: the restricted input is better). `prep_ensemble` is left out, because its blocks run without the crop."""),
    (C, '''sr = R.load("region_checks_all_models", "sugar_region")
sr = sr[(sr.subset == "all") & sr.level.isin(["ALL", "model"])]
sr.pivot_table(index=["level", "name"], columns="snr_arm", values="median_pct_rmse").round(1)'''),
    (M, """## MSC fitting region

MSC fitted on the 1500–2000 cm⁻¹ interval against the full spectrum (`delta_vs_full`, % RMSE in `median_pct_rmse`), with plain MSC and with baseline correction and smoothing first, the 14 regression models; `targets_pos_median`: targets on which the restricted fit is better (median over models), with a sign test over the eight targets."""),
    (C, '''lm = R.load("region_checks_all_models", "lange_msc_region")
lm[lm.subset == "all"][["context", "contrast", "median_pct_rmse", "targets_pos_median", "n_targets", "sign_test_p_targets_median"]].round(3).reset_index(drop=True)'''),
]

NOTEBOOKS["05_small_data"] = [
    (M, """# Small data

The benchmark's 15 regression targets from 10 datasets with fewer than 50 labeled spectra (14–45), as a group: Results 4.3 of the main article and the ESI section *Small data*.
The global and family recipes are those of the benchmark; `fuel_benchtop` and `fuel_handheld` record the same gasoline samples, so the rank tests count them as one dataset.
GBM predicts a constant on every fold of these targets, so its all-tied pools are dropped and 13 models remain.

Sources: the small-data rows of `scripts/analyze_study1_native_effects.py`, `scripts/tiny_mechanism_check.py` (`results/small_data/mechanism_check/`), `scripts/analyze_small_n_study.py` (`results/small_data/analysis/`)."""),
    (C, SETUP),
    (M, "## Coverage and all-tied pools"),
    (C, '''cov = R.load("small_data", "coverage")
deg = R.load("small_data", "degenerate_pools")
print(f"folds {cov.n_folds_present.sum():,} of {cov.n_folds_expected.sum():,}; {len(deg)} all-tied (model, target) pools left out")
deg.groupby("model").size().rename("pools")'''),
    (M, """## Table S8: the selection rules on small data

Median: change in RMSE against `none` (%), median over the models, then over the targets; titrations, other: median over the (model, target) pairs of the ten acid titrations and of the other five targets; CV better: targets on which per-task CV beats the rule; >50% worse: share of (model, target) pairs whose RMSE the rule raises by more than 50%."""),
    (C, '''ts = R.load("native_effects", "selection_by_target_size")
ts = ts[(ts.task_type == "regression") & (ts.models == "all") & (ts.n_hi == 50)].set_index("rule")
comp = R.load("small_data_mechanism", "composition")
comp = comp[comp.kind == "rule"].pivot(index="name", columns="part", values="median_pct")
gaps = R.load("small_data_mechanism", "paired_gaps")
gaps = gaps[gaps.group == "<50"].set_index("ref")
tail = R.load("small_data_mechanism", "tail_shares")
tail = tail[(tail.suite == "small data") & (tail.threshold_pct == 50)].set_index("rule")
rules = {"global": "Global", "family": "Family", "nested": "Per-task CV"}
pd.DataFrame({"median": ts.loc[list(rules), "target_median_pct"].values,
              "titrations": comp.loc[list(rules), "acid titrations"].values,
              "other": comp.loc[list(rules), "other"].values,
              "CV better": [f"{int(gaps.loc[r, 'better'])}/{int(gaps.loc[r, 'n_targets'])}" if r in gaps.index else "-" for r in rules],
              ">50% worse": tail.loc[list(rules), "share_pct"].values}, index=list(rules.values())).round(1)'''),
    (M, "Model against recipe: variance shares across a small-data target's configurations (medians over targets)."),
    (C, '''vs = R.load("small_data_mechanism", "variance_shares")
vs[(vs.subset == "all") & (vs.scope == "tiny")][["scope", "n_targets", "share_model", "share_recipe", "share_interaction"]].round(2)'''),
    (M, "Without preprocessing, the TFMs against PLS with its per-task CV recipe: `pls_better` counts the targets on which PLS wins."),
    (C, '''tfm = R.load("small_data_mechanism", "tfm_gap")
tfm[tfm.part == "all"].round(1)'''),
    (M, "## Per-task CV against the global and family recipes by target size\n\nPer target, the median change over models; the size groups of Figure 6."),
    (C, '''gaps = R.load("small_data_mechanism", "paired_gaps")
gaps = gaps[gaps.group != "main grid"]
gaps[["group", "ref", "n_targets", "better", "worse", "median_gap_pct", "median_lo_pct", "median_hi_pct"]].round(1).reset_index(drop=True)'''),
    (M, "## Selection rules by dataset size\n\nThe size groups of Figure 6 with every rule: median change in RMSE against `none` per target (median over the models), then over the targets of each size group."),
    (C, '''ts = R.load("native_effects", "selection_by_target_size")
ts = ts[(ts.task_type == "regression") & (ts.models == "all")]
ts["spectra"] = [f"{lo:.0f}-{hi:.0f}" if np.isfinite(hi) else f">={lo:.0f}" for lo, hi in zip(ts.n_lo, ts.n_hi)]
ts.pivot(index="rule", columns="spectra", values="target_median_pct")[ts.spectra.unique()].round(1)'''),
]

NOTEBOOKS["06_recipe_selectors"] = [
    (M, """# Recipe choice from dataset descriptors (ESI)

The last part of the ESI section *Additional results of the benchmark*: can descriptors of a dataset choose the recipe better than the family recipe?
The selectors receive the model as well as the descriptors and predict every recipe's change against `none`; label-using descriptors are computed per outer fold from its training rows.
They are trained on all dataset families but one and choose the recipes for the family left out; which selector to use is chosen the same way within the training families (`auto_model_aware`).
Summaries are per task type: medians over (model, target) pairs, in % RMSE or pp of balanced accuracy (`*_pts` columns), with family-clustered intervals of the difference to the family recipe.

Sources: `scripts/select_recipe_model_aware.py`, `scripts/model_aware_vs_family.py`, `scripts/model_aware_nested_reference.py` (`results/descriptor_selector/model_aware_bacc/`)."""),
    (C, SETUP),
    (M, "## The selectors against the family recipe"),
    (C, '''d = R.RESULTS / "descriptor_selector" / "model_aware_bacc"
s = pd.read_csv(d / "summary_vs_family_fixed_best.csv")
main = s[s.method.isin(["auto_model_aware", "family_fixed_best"])]
main[["group", "method", "n_targets", "n_pairs", "median_pts", "gain_pts", "gain_lo_pts", "gain_hi_pts"]].round(2).reset_index(drop=True)'''),
    (M, "Per-task CV on the same pairs, the upper reference:"),
    (C, '''n = pd.read_csv(d / "nested_reference.csv")
n[n.method == "nested"][["group", "n_pairs", "median_pts"]].round(2).reset_index(drop=True)'''),
    (M, "## Every selector and feature set\n\nThe single selectors that `auto_model_aware` chooses from, against the family recipe."),
    (C, '''s[["group", "method", "features", "n_pairs", "median_pts", "gain_pts", "gain_lo_pts", "gain_hi_pts"]] \\
    .sort_values(["group", "gain_pts"], ascending=[True, False]).round(2).reset_index(drop=True)'''),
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
