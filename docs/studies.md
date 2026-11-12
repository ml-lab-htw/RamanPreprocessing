# Designs of the main grid and the robustness checks

This document summarises the design of every part of the paper and the conventions shared by all analyses.
The paper's experimental-setup section is the authoritative description; this file maps it onto the code, configurations and outputs in this repository.

## Analysis conventions

* **Task strata are never pooled.** Regression (RMSE, lower is better) and classification (balanced accuracy, higher is better; binary and multiclass targets together) are analysed separately; the one exception is the descriptor selector's headline, a gain in within-model normalised score pooled over both task types (see below). The fits store ROC AUC (binary) or log loss (multiclass), which RamanBench uses while fitting; balanced accuracy is recomputed from the stored predictions (`scripts/extract_kfold_fold_scores.py --prediction-metrics --classification-only`) and swapped into the score files by `scripts/swap_classification_metric.py`, which keeps the fit's own score as `native_score`. The classification subtype comes from `configs/dataset_metadata.json::n_classes`.
* **Normalised score.** Per target and pool of configurations, a configuration's metric (oriented so that higher is better) is mapped to `(M - median) / (best - median)`, clipped to [0, 1]: the best configuration scores 1, everything at or below the median 0. A degenerate pool (best = median) scores 0 throughout. Scores agreeing to within a relative tolerance of 1e-6 are treated as ties.
  * *Within-model* pool: the 23 recipes of one model on one target.
  * *Global* pool: every model-recipe configuration on the target.
  * Pooling normalised scores instead of raw metric differences keeps targets with large metric scales (for example RMSE in the thousands) from dominating any average.
* **One repeat of three folds.** Every part is analysed on repeat 0 of three-fold cross-validation (`--repeats 0`, the default of every analysis script). Where more repeats were fitted (the first seven parameter-sweep groups, most fits of the small-data ablation), the extra repeats are not used. Repeat-0 folds are identical for any number of fitted repeats.
* **Intervals** are 95% percentile intervals from a dataset-clustered bootstrap with 1000 resamples (all models, recipes and targets of a dataset resampled together).
* **Rank tests.** Friedman test with Nemenyi post-hoc at the 5% level on ranks of the native metric, with one block per (model, target), per (model, dataset), per dataset and per dataset family. Bradley–Terry ratings on the Elo scale (`none` = 1000) as a second summary.
* **Per-task selection.** The nested rule picks, per model, target and outer fold, the recipe with the best bagged validation score inside the training fold. An exact tie goes to `none` if it is tied, otherwise to the alphabetically first recipe (`recipe_rule.nested_pick`).
* **Recipe-selection tiers.** *Used* = `none`; *fixed-best* = the recipe chosen by the median rule (`scripts/recipe_rule.py`) over a model's targets in a stratum; *oracle* = the best recipe per target. Fixed-best and oracle are in-sample. The held-out check selects the fixed-best recipe on a random half of the dataset families (12 in regression, 13 in classification; related datasets such as the instruments, substrates or variants of one sample set form one family) and scores it on the other half (200 splits), so a recipe is never chosen on a relative of a scored dataset (`heldout_fixed_best_family.csv`; the split by single datasets stays in `heldout_fixed_best.csv`); a held-out gain is *split-stable* when it is positive in at least 97.5% of splits.
* **Constant predictions.** Every model-recipe-target cell is checked for a fold with constant test predictions (one predicted class, or zero spread in regression). Flagged cells stay in all aggregates; each study reports a sensitivity analysis without them.
* **All-tied pools.** A (model, target) pool in which all 23 recipes score the same (GBM on 12 and the SVM on two regression targets of the main grid; GBM on all 15 and the SVM on eight targets of the small-data ablation) carries no information on recipes and is left out of every analysis (`degenerate_pools.csv` in each analysis folder; `--keep-degenerate-pools` keeps them).

## Models

The main grid runs 15 models (`configs/models/study1_active.json`):

| Family | Models |
|---|---|
| Chemometric | PLS (10 components, internal autoscaling), PCR (20 components), ridge (α = 1), kNN (5 neighbours), PCA-LDA (30 components, classification only) |
| Kernel | RBF SVM / SVR at fixed settings (`C=1`, `gamma="scale"`, `epsilon=0.1`) |
| Tree ensembles | random forest, LightGBM (GBM), XGBoost |
| Deep learning | DeepCNN, ReZeroNet |
| Tabular foundation models | TabPFN-3.5, TabICLv2, Kumo-Tabular, RamanPFN (our reproduction) |

All robustness checks use the nine CPU models (`configs/models/cpu_only.json`), with PCA-LDA on classification targets only.
Model hyperparameters are fixed; nothing is tuned per dataset.
Within each training fold every model except kNN is bagged over three internal folds (AutoGluon `num_bag_folds=3`); kNN uses leave-one-out predictions instead.
PLS, PCR and ridge obtain multiclass probabilities through a softmax over regressed one-hot indicators, and the SVM through a softmax over its decision function; these probabilities are not calibrated. Balanced accuracy uses only the predicted class, so it is unaffected; log loss is reported only as a check (`results/main_grid/native_effects/calibration_check.csv`).

RamanTransformer is excluded after a verified systematic collapse to constant predictions; SANet and TabFM are not in the main-grid roster.

## Preprocessing recipes

The 23 primary recipes are defined in `scripts/generate_prep_configs.py::RECIPES` (one JSON per recipe in `configs/preprocessing_ablation_dl/`, display names in `configs/preprocessing_display_names.json`).
A 24th recipe, `crop_fp_sg_bc_vecnorm`, is generated but excluded from every analysis (`PRIMARY_ANALYSIS_EXCLUSIONS`), because it crops by column index rather than by a physical Raman-shift interval.
All parameters are fixed at the defaults listed in the paper's appendix; fitted quantities (for example the MSC reference) are estimated on the training fold and reused on the test fold.

## Benchmark

* **Funnel:** `scripts/build_benchmark_funnel.py` (`configs/datasets/benchmark_funnel.json`) takes RamanBench v1's 162 targets on 70 datasets (`configs/datasets/ramanbench_v1/`) through four steps, each applied to what the previous ones left: datasets whose spectra the provider had already preprocessed (31 targets on 19 datasets; steps and sources in the config), RamanBench's trivial (5) and not-learnable (7, the elapsed-time targets among them) targets, and targets with fewer than 50 labelled spectra (15, the small-data ablation). What is left is the benchmark: 104 targets on 39 datasets, 91 regression and 13 classification. Outputs in `results/benchmark_funnel/` (`funnel.csv`, `targets.csv`, `benchmark.json`, `tiny.json`); counting labelled spectra loads the datasets whose loader reports missing labels, so the script needs `raman-data`.
* **New datasets:** `scripts/add_dataset_metadata.py` adds `configs/dataset_metadata.json` entries for benchmark datasets that the metadata did not hold, with the same fields and spectral-quality proxy.

## Main grid

* **Scope:** the 104 benchmark targets (`configs/datasets/{classification,regression}_bench_v1.json`; `regression_bench_v1.targets.json` drops the octane number of the two gasoline datasets). Most cells were fitted for an earlier, larger target list (`*_study1_100target.json`); the targets new to the benchmark (`configs/datasets/bench_v1_new_targets.json`) were fitted with the same protocol.
* **Fixed recipes:** every fixed recipe (global, family, per-model, in-sample best, the baselines of the descriptor selector) is chosen by the median rule of `scripts/recipe_rule.py`: the lowest median change against `none`, recipes within one point tie, `snv` wins a tie it is part of, otherwise the cheapest. The global recipe is in `results/main_grid/native_effects/global_recipe.csv`.
* **Grid:** 15 models × 23 recipes × 104 targets × 3 folds = 101,361 fits (PCA-LDA on classification only).
* **Folds:** outer folds are grouped by subject on the six subject-structured classification datasets (`alzheimer`, `comfile_stroke`, `parkinson`, `covid19_salvia`, `serum_alzheimer_disease`, `serum_prostate_cancer`), loaded from their original sources; the bagged folds inside each training fold are drawn per spectrum.
* **Subsampling:** `mlrod`, `wheat_lines` and `bacteria_identification` are reduced to 30,000 spectra (fixed seed) before the folds are drawn, for every model.
* **Jobs:** `scripts/build_kfold_jobspecs_study1.py` → `cluster/run_kfold_experiment_batched.sbatch` (CPU) and `cluster/run_kfold_experiment_gpu.sbatch` (GPU).
* **Analysis:** `scripts/analyze_prep_effects_kfold.py --extra-cell-scores results/main_grid/fold_scores.csv.gz` → `results/main_grid/analysis/` (normalised scores, rank tests, tiers, held-out check, spectral-quality proxy); `--exclude-collapsed` → `analysis_exclude_collapsed/`; `scripts/analyze_study1_native_effects.py` → `results/main_grid/native_effects/` (effects in % RMSE and percentage points of balanced accuracy, selection rules including the nested rule, variance decomposition with the share fold noise alone would produce, many-to-one tests, fold noise, calibration check, subject split); `scripts/family_recipes_by_median.py` and `scripts/chemometric_vs_foundation.py` add the family recipes and the comparison of chemometric with foundation models to `native_effects/`; `scripts/sers_sensitivity_study1.py` → `sers_sensitivity/`.
* **Figures:** `scripts/plot_prep_effects_kfold.py` and `scripts/plot_study1_native.py`.
* **Notebook:** `notebooks/01_main_grid.ipynb`.

## Design checks of the main grid

Three refits of parts of the main grid test choices it fixes (ESI). Each ships the refitted fits and the analysis of the grid with them swapped in by `scripts/build_revision_cell_scores.py`.

* **Per-spectrum folds** (`results/design_checks/per_spectrum_split/`): the main grid with per-spectrum outer folds on the six subject-structured datasets.
* **Tuned models** (`results/design_checks/tuned_models/`, `--arm A`): PLS, PCR, PCA-LDA and ridge with components or penalty chosen by inner cross-validation, and the SVM as the best of ten random configurations by bagged validation score.
* **Physical units** (`results/design_checks/physical_units/`, `--arm B`): the 14 recipes with window or penalty parameters refitted with each parameter rescaled to the width it has at 1 cm⁻¹ channel spacing, on the 21 datasets of the shared targets whose spacing differs from 1 cm⁻¹.

Tuned models and physical units were fitted with per-spectrum folds on the subject-structured datasets and are compared with the per-spectrum grid.
The three checks have no fits for the 19 targets fitted after them and run on the 85 targets they share with the main grid (`--allow-incomplete`).

**airPLS form, tree ensembles** (`results/design_checks/airpls_reference_trees/`): RF, XGB and GBM refitted under `airpls_snv` and `prep_ensemble` with the reference-code airPLS weight update instead of Eq. 9 as printed, on 75 of the 91 regression targets and the main grid's folds; `scripts/airpls_reference_trees.py` compares them with the main grid's fits (same folds asserted, all-tied pools dropped; 213 model–target pairs). `prep_ensemble` changes by 0.1% on average over targets (−0.2 to 0.3%), stays the best regression recipe of GBM and XGB and falls to second for RF; `airpls_snv` changes by +2.3% (−0.4 to 6.6%).

## Parameter sweep

* **Scope:** 16 datasets / 31 targets (`configs/param_ablation/manifest.json`, generated by `scripts/generate_param_ablation_configs.py`), 9 CPU models. 20 targets are shared with the benchmark (5 classification targets from 5 datasets, 15 regression targets from 3 datasets); of the other 11, nine come from provider-preprocessed spectra, one is trivial and one has fewer than 50 labelled spectra. `synthetic_organic_pigments_raw` is excluded by default from the analysis (`--exclude-datasets`), as a precaution against pooling its large metric scale. `serum_alzheimer_disease`, the only subject-structured dataset, was refitted with subject-grouped folds.
* **Groups:** SG smoothing (window, order), first SG derivative (window, order), AsLS (λ, p), airPLS (λ), arPLS (λ), EMSC (polynomial order), wavelet level, cosmic-ray removal (threshold, half-width), GCU (rank), LVSE (regions, rank per region); plus four method-alone groups (`*_isolated`) that fit airPLS, arPLS, the first derivative and wavelet denoising without the steps that follow them in the main-grid recipes.
* **Protocol:** the first seven groups were fitted mostly with eight bag folds and 1–5 h per fit; `crr`, `gcu`, `lvse` and the method-alone groups with three bag folds. Gains are always computed within the sweep against its own default on identical folds, and placements among the main grid's recipes use a default-swap control. `split_matched/` repeats the analysis on cells whose training folds match the main grid's.
* **Jobs:** `scripts/build_kfold_jobspecs_param_ablation.py`, `cluster/submit_kfold_param_ablation.sh`.
* **Analysis:** `scripts/analyze_kfold_param_ablation.py` (defaults: both fold-score files and both training-size files in `results/parameter_sweep/`) → `results/parameter_sweep/analysis/`; `--split-matched-only` → `split_matched/`; `scripts/study2_isolated_vs_snv.py` → `analysis/isolated_vs_snv.csv`. The audit-only outputs of the older within-knob framing (`aggregates`, `verdict`, `rank_flips`, `method_vs_none`) are not part of the published run (`--skip-audit`).
* **airPLS check:** `scripts/airpls_correction_check.py` compares RamanBench's airPLS (Eq. 9 of Zhang et al. 2010 as printed) with the authors' reference weight update → `results/parameter_sweep/airpls_check/`; datasets added later are in `airpls_check/swapped_targets/` and `airpls_check/benchmark_targets/`, and `scripts/airpls_check_summary.py` combines the three runs, a dataset taken from the first run that scored it, restricted to the benchmark (`benchmark_targets/summary.csv`).
* **Notebook:** `notebooks/02_parameter_sweep_and_selection.ipynb`.

## Parameter-selection check

Analysis-only reuse of the sweep's folds: for each parameter group, model and target, each fold is held out in turn, the best swept value is chosen on the other two folds and compared with the default on the held-out fold.
`scripts/analyze_param_hpo_generalization.py` → `results/parameter_selection/analysis/`.

## Small-data ablation

* **Scope:** the 15 regression targets on 10 datasets with fewer than 50 labelled spectra that pass the benchmark's other filters (the `tiny` step of the funnel; `configs/small_n_study/manifest_bench_v1.json`, whose `targets` lists restrict a dataset's targets): five acid titrations, a fermentation-monitoring dataset, a Microgel synthesis, a blood-glucose SERS dataset and the octane number of the two gasoline datasets. No classification target passes the filters. All 15 models.
* **Fits:** twelve targets come from a fit in which the CPU models ran ten repeats of three folds and the deep and foundation models one (`results/small_data/fold_scores.csv.gz`, which holds repeat 0 of every target of that fit; the manifest selects the twelve), the blood-glucose target was fitted on its own (`fold_scores_added_target.csv.gz`), and the two octane-number targets with the other targets of the gasoline datasets (`fold_scores_octane_number.csv.gz`). Repeat 0 is analysed. Fits that failed twice are filled with the same model's `none` fit (11 of 14,490 rows, flagged `imputed`).
* **Analysis:** `scripts/analyze_small_n_study.py` (defaults: the manifest, the three fold-score files, `validation_scores.csv.gz` and the main grid's prediction metrics) → `results/small_data/analysis/`; pools in which all 23 recipes tie are dropped (23 pools: GBM on every target, the SVM on eight).
* **Selection:** per target, the recipe is picked by per-task CV, the bagged validation score inside each training fold as on the main grid (`per_dataset_selection_nested*.csv`, with the main-grid reference from `--study1-val`), and, as a second view, on two folds and scored on the third (`per_dataset_selection*.csv`); both are compared with `none` and with the model's main-grid fixed-best recipe.
* **Mechanism check:** `scripts/tiny_mechanism_check.py` → `results/small_data/mechanism_check/` compares the selection rules, the variance shares and each model's response below 50 spectra with the main grid, by labelled spectra per target.
* **Notebook:** `notebooks/06_small_data.ipynb`.

## Spectral-quality checks

* **Label-free proxy** (corpus-wide, observational): within-domain slope of each recipe's benefit over `none` against the quality proxy of `scripts/compute_spectral_quality.py` (stored per dataset in `configs/dataset_metadata.json`). Computed by `scripts/analyze_prep_effects_kfold.py` (`results/main_grid/analysis/spectral_quality_*.csv`). Intervals are withheld when fewer than ten datasets support a slope.
* **Sugar acquisition time:** high-SNR (5 s) vs. low-SNR (0.5 s) acquisitions of the same mixtures; fitted with the region and family checks and analysed by `scripts/analyze_study5_kfold.py` (`results/region_and_family_checks/analysis/sugar_snr_contrast.csv`). The low-SNR acquisition has four times as many spectra, which the design cannot separate from noise.
* **Replicate averaging:** replicate groups inferred from identical target vectors (`scripts/audit_dataset_grouping.py`); the eight CPU regression models on raw spectra and on group means under `none`, `emsc` and `prep_ensemble`. Runner `scripts/run_replicate_averaged.py`, scores `scripts/extract_replicate_averaging_scores.py`, analysis `scripts/analyze_replicate_averaging.py` → `results/spectral_quality/replicate_averaging/analysis/`.
* **Cross-instrument averaging:** the mixtures of Lange et al. (2025) measured on eight spectrometers, interpolated to 304–1940 cm⁻¹ at 2 cm⁻¹ and gain-normalised per instrument; arms with N = 1, 2, 4, 8 instruments per row. Runner `scripts/run_cross_instrument_averaged.py`, scores `scripts/extract_cross_instrument_scores.py`, analysis `scripts/analyze_cross_instrument_averaging.py` → `results/spectral_quality/cross_instrument_averaging/analysis/`.
* **Notebook:** `notebooks/03_spectral_quality.ipynb`.

## Region checks

* **Microgel region:** two provider-supplied variants of the Microgel size data, 20 recipes, eight CPU regression models, five seeds of an 80–20 holdout split without bagging. Configs `scripts/generate_microgel_fingerprint_study_configs.py` → `configs/microgel_fp_study/`; submission `cluster/submit_microgel_study.sh` → `cluster/run_prep_effects.sbatch` → `scripts/run_benchmark.py`; analysis `scripts/analyze_microgel_fingerprint_study.py --results-root results/region_and_family_checks/microgel_region/fits` → `results/region_and_family_checks/microgel_region/analysis/`. The per-seed metrics are in `fits/microgel_fp_<recipe>/metrics/`.
* **Sugar region** (400–1800 cm⁻¹) and **MSC fitting region** (Lange bioprocess data, 1500–2000 cm⁻¹): fitted with the dataset-family study and analysed by `scripts/analyze_study5_kfold.py` (`sugar_region_*.csv`, `lange_msc_*.csv` in `results/region_and_family_checks/analysis/`).
* **Notebook:** `notebooks/04_region_checks.ipynb`.

## Dataset-family study

* **Scope:** 27 datasets, 67 targets, eight families (`configs/dataset_specific_ablation/manifest.json`, generated by `scripts/generate_dataset_specific_ablation_configs.py`), 23 recipes, 9 CPU models, three bag folds, repeat 0 of three folds.
* **Jobs:** `scripts/build_kfold_jobspecs.py` → `cluster/run_kfold_experiment_batched.sbatch`.
* **Analysis:** `scripts/analyze_study5_kfold.py --refit-fold-scores results/region_and_family_checks/refit_bag3_fold_scores.csv.gz results/region_and_family_checks/refit_subject_grouped_fold_scores.csv.gz results/region_and_family_checks/refit_subsample_fold_scores.csv.gz` → `results/region_and_family_checks/analysis/` (also the Sugar SNR, Sugar region and MSC fitting-region checks); figures `scripts/plot_study5.py`. The refits are the cells first fitted with eight bag folds, refitted with three, the two subject-structured serum datasets, whose cells are the main grid's subject-grouped fits, and kNN on `mlrod`, whose cells are the main grid's fits on the 30,000-spectrum subsample.
* **Excluded families:** the three families whose datasets were published only as provider-preprocessed spectra (Kaiser/time-gated *E. coli* matrix, cancer-cell SERS, head-and-neck), which the benchmark excludes, are listed under `excluded_families` in the manifest; `analyze_study5_kfold.py` drops their folds, and their fits are not counted in `results/compute/`. The fold-score files still hold them.
* **Verdicts:** a recipe is consistently helpful or harmful in a family when its dataset-clustered interval excludes zero; verdicts only for families with at least three datasets. Ranking agreement by Kendall's W with a permutation p against random sets of datasets of the same stratum and size.
* **Notebook:** `notebooks/05_dataset_families.ipynb`.

## Descriptor selector (exploratory)

* **Question:** can a recipe be chosen for a new dataset from properties of the dataset, without fitting the grid on it? Reported in the ESI as "Choosing a recipe from dataset descriptors".
* **Descriptors:** `scripts/compute_meta_features.py` (v3 set, 141 features) and `scripts/compute_meta_features_v4.py` (spectral axis and data state, spectroscopy descriptors, catch22, pymfe groups on a PCA-20 representation, probe-model scores under eight transforms; 386 features in all) → `results/descriptor_selector/meta_features_{v3,v4}_benchmark.csv` for the benchmark targets (`meta_features_{v3,v4}.csv` belong to the earlier runs). The 228 label-using descriptors (probe scores and pymfe's label-dependent groups) are recomputed for every outer fold from that fold's training rows, with the probes' inner folds grouped like the benchmark's, by `scripts/compute_fold_descriptors.py` → `fold_descriptors.csv`, so no selector sees the labels of the fold its recipe is scored on; the selectors read them with `--fold-descriptors` (the default). Computing them needs RamanBench (the `experiments` extra) and the `selector` extra.
* **Selectors:** `scripts/select_recipe_from_descriptors.py --cell-scores results/main_grid/fold_scores.csv.gz` → `results/descriptor_selector/v4_bacc/` (scikit-learn and LightGBM, classification in balanced accuracy; the run the ESI reports). `scripts/select_recipe_model_aware.py` → `model_aware_bacc/` (with `--sparse` → `model_aware_sparse_bacc/`) scores a recipe per (target, model) pair by that model's own within-model score; `scripts/model_aware_vs_family.py`, `scripts/model_aware_subset.py` and `scripts/model_aware_nested_reference.py` add the comparisons with the family recipe (`--pool` summarises both task types together, targets weighted equally and each task type's families as separate bootstrap clusters), without the probe-like models and with per-task CV. The earlier runs on the main grid before the subsample refit, with ROC AUC and log loss, are kept: `v4/`; `--preset fm` (needs a CUDA GPU) → `v4_fm/`; `--raw-only` drops the twelve targets whose provider had already preprocessed the spectra → `v4_raw/`, `v4fm_raw/`. Leave-one-family-out within each task group; the selector variant is chosen by an inner leave-one-family-out (`auto_*` rows); a chosen recipe is scored on the within-model normalised score of the twelve models other than ridge, PLS and kNN, on an outer fold the selector did not use; family-clustered bootstrap intervals.
* **Input:** `results/main_grid/fold_scores.csv.gz` without the all-tied pools for `v4_bacc/` and `model_aware_*/`; the earlier runs used `results/descriptor_selector/main_grid_cell_scores_before_refit.csv.gz`, the main grid's per-fold scores on an earlier target list before the subsample refit of `mlrod`, `wheat_lines` and `bacteria_identification`.
* **Result:** in regression the nested a-priori selector (`v4_bacc/`, `auto_apriori`) scores 0.28 against 0.24 for the fixed recipe of the training families, a gain of 0.04 (−0.01 to 0.11); in classification it scores 0.26, as the fixed recipe does. Over both task types, selectors that know the model improve on the family recipe by 0.02 (−0.03 to 0.11) (`model_aware_bacc/summary_vs_family_fixed_best_pooled.csv`); per task type by 0.01 (−0.04 to 0.11) in regression and 0.07 (0.01 to 0.13) in classification, where the family recipe is weaker than the per-model recipe and the gain rests on 6 of 13 targets. Per-task CV gains 0.24 (regression) and 0.22 (classification) over the per-model recipe (`nested_reference.csv`). The fixed recipe follows the median rule while the selectors are trained and scored on the mean within-model score, so this baseline is weaker than the best mean recipe. The landmark rows (`lm_*`, `auto_landmark`) are in the outputs but not discussed in the paper.

## Compute

`results/compute/fits.csv.gz` lists every fit that enters an analysis, with its analysis, device, model, target and training time; each fit is counted once, under the first analysis that uses it, and refits replace the fits they superseded. `scripts/collect_compute_used.py` turns the list into `compute_by_analysis.csv`, `compute_by_model.csv` and the paper's table (`compute_resources.tex`). `scripts/extract_fit_times.py` collected the per-fit times on the cluster.

## Paper tables

`scripts/write_study1_paper_tables.py`, `write_family_recipe_table.py`, `write_param_sweep_table.py` and `write_dataset_overview_table.py` write the paper's LaTeX tables from the published outputs into `results/paper_tables/`.

## Script names

Several scripts and configs keep the working names used while the experiments ran (`study1` = main grid, `study2`/`param_ablation` = parameter sweep, `param_hpo_generalization` = parameter-selection check, `study5`/`dataset_specific_ablation` = region and family checks, `study9`/`small_n_study`/`tiny` = small-data ablation, `microgel_fp` = Microgel region check, `meta_features`/`recipe_selector`/`model_aware` = descriptor selector); the results folders and notebooks use the paper's names.
