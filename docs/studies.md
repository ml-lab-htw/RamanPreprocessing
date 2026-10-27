# Study designs

This document summarises the design of every study in the paper and the conventions shared by all analyses.
The paper's experimental-setup section is the authoritative description; this file maps it onto the code, configurations and outputs in this repository.

## Analysis conventions

* **Task strata are never pooled.** Regression (RMSE, lower is better), multiclass classification (log loss, lower is better) and binary classification (ROC AUC, higher is better) are analysed separately. The classification subtype comes from `configs/dataset_metadata.json::n_classes`.
* **Normalised score.** Per target and pool of configurations, a configuration's metric (oriented so that higher is better) is mapped to `(M - median) / (best - median)`, clipped to [0, 1]: the best configuration scores 1, everything at or below the median 0. A degenerate pool (best = median) scores 0 throughout. Scores agreeing to within a relative tolerance of 1e-6 are treated as ties.
  * *Within-model* pool: the 23 recipes of one model on one target.
  * *Global* pool: every model-recipe configuration on the target.
  * Pooling normalised scores instead of raw metric differences keeps targets with large metric scales (for example RMSE in the thousands) from dominating any average.
* **One repeat of three folds.** Every study is analysed on repeat 0 of three-fold cross-validation (`--repeats 0`, the default of every analysis script). Where more repeats were fitted (the first seven Study 2 groups, Study 9's ten repeats), the extra repeats are not used. Repeat-0 folds are identical for any number of fitted repeats.
* **Intervals** are 95% percentile intervals from a dataset-clustered bootstrap with 1000 resamples (all models, recipes and targets of a dataset resampled together).
* **Rank tests.** Friedman test with Nemenyi post-hoc at the 5% level on ranks of the native metric, with one block per (model, target), per (model, dataset) and per dataset. Bradley–Terry ratings on the Elo scale (`none` = 1000) as a second summary.
* **Recipe-selection tiers.** *Used* = `none`; *fixed-best* = the recipe with the highest mean within-model score over all targets of a stratum; *oracle* = the best recipe per target. Fixed-best and oracle are in-sample. The held-out check selects the fixed-best recipe on a random half of the datasets and scores it on the other half (200 splits); a held-out gain is *split-stable* when it is positive in at least 97.5% of splits.
* **Constant predictions.** Every model-recipe-target cell is checked for a fold with constant test predictions (one predicted class, or zero spread in regression). Flagged cells stay in all aggregates; each study reports a sensitivity analysis without them.

## Models

Study 1 runs 15 models (`configs/models/study1_active.json`):

| Family | Models |
|---|---|
| Chemometric | PLS (10 components, internal autoscaling), PCR (20 components), ridge (α = 1), kNN (5 neighbours), PCA-LDA (30 components, classification only) |
| Kernel | RBF SVM / SVR at fixed settings (`C=1`, `gamma="scale"`, `epsilon=0.1`) |
| Tree ensembles | random forest, LightGBM (GBM), XGBoost |
| Deep learning | DeepCNN, ReZeroNet |
| Tabular foundation models | TabPFN-3.5, TabICLv2, Kumo-Tabular, RamanPFN (our reproduction) |

All other studies use the nine CPU models (`configs/models/cpu_only.json`), with PCA-LDA on classification targets only.
Model hyperparameters are fixed; nothing is tuned per dataset.
Within each training fold every model except kNN is bagged over three internal folds (AutoGluon `num_bag_folds=3`); kNN uses leave-one-out predictions instead.
PLS, PCR and ridge obtain multiclass probabilities through a softmax over regressed one-hot indicators, and the SVM through a softmax over its decision function; these probabilities are not calibrated.

RamanTransformer is excluded after a verified systematic collapse to constant predictions; SANet and TabFM are not in the Study 1 roster.

## Preprocessing recipes

The 23 primary recipes are defined in `scripts/generate_prep_configs.py::RECIPES` (one JSON per recipe in `configs/preprocessing_ablation_dl/`, display names in `configs/preprocessing_display_names.json`).
A 24th recipe, `crop_fp_sg_bc_vecnorm`, is generated but excluded from every analysis (`PRIMARY_ANALYSIS_EXCLUSIONS`), because it crops by column index rather than by a physical Raman-shift interval.
All parameters are fixed at the defaults listed in the paper's appendix; fitted quantities (for example the MSC reference) are estimated on the training fold and reused on the test fold.

## Study 1: main benchmark

* **Scope:** 100 targets from 42 datasets (`configs/datasets/{classification,regression}_study1_100target.json`; selection procedure and rationale in `configs/datasets/study1_100target_manifest.json`). Selection started from every dataset with at least 50 spectra, removed 25 (dataset, target) pairs flagged trivial or unlearnable by RamanBench's curation policy, and stratified the rest by domain and task type within the available GPU budget.
* **Grid:** 15 models × 23 recipes × 100 targets × 3 folds = 97,566 fits (PCA-LDA on classification only).
* **Subsampling:** `mlrod`, `wheat_lines` and `bacteria_identification` are reduced to 30,000 spectra before the folds are drawn (not applied uniformly to every model; see the paper).
* **Jobs:** `scripts/build_kfold_jobspecs_study1.py` → `cluster/run_kfold_experiment_batched.sbatch` (CPU) and `cluster/run_kfold_experiment_gpu.sbatch` (GPU).
* **Analysis:** `scripts/analyze_prep_effects_kfold.py` → `results/kfold/v1/analysis/study1/`; `--exclude-collapsed` → `study1_exclude_collapsed/`; `scripts/sers_sensitivity_study1.py` → `study1_sers_sensitivity/`.
* **Figures:** `scripts/plot_prep_effects_kfold.py`.
* **Notebook:** `notebooks/01_study1_main_benchmark.ipynb`.

## Study 2: parameter sensitivity

* **Scope:** 16 datasets / 31 targets (`configs/param_ablation/manifest.json`, generated by `scripts/generate_param_ablation_configs.py`), 9 CPU models. 24 targets (8 multiclass, 16 regression) are shared with Study 1. `synthetic_organic_pigments_raw` is excluded by default from the analysis (`--exclude-datasets`), as a precaution against pooling its large metric scale.
* **Groups:** SG smoothing (window, order), first SG derivative (window, order), AsLS (λ, p), airPLS (λ), arPLS (λ), EMSC (polynomial order), wavelet level, cosmic-ray removal (threshold, half-width), GCU (rank), LVSE (regions, rank per region); plus four method-alone groups (`*_isolated`) that fit airPLS, arPLS, the first derivative and wavelet denoising without the steps that follow them in the Study 1 recipes.
* **Protocol:** the first seven groups were fitted mostly with eight bag folds and 1–5 h per fit; `crr`, `gcu`, `lvse` and the method-alone groups with three bag folds. Gains are always computed within Study 2 against its own default on identical folds, and placements among Study 1's recipes use a default-swap control. `kfold_param_ablation_split_matched/` repeats the analysis on cells whose training folds match Study 1's.
* **Jobs:** `scripts/build_kfold_jobspecs_param_ablation.py`, `cluster/submit_kfold_param_ablation.sh`.
* **Analysis:** `scripts/analyze_kfold_param_ablation.py` → `results/analysis/kfold_param_ablation*/`; `scripts/study2_isolated_vs_snv.py` → `kfold_param_ablation_isolated31/isolated_vs_snv.csv`.
* **airPLS check:** `scripts/airpls_correction_check.py` compares RamanBench's airPLS (Eq. 9 of Zhang et al. 2010 as printed) with the authors' reference weight update → `results/analysis/airpls_correction_check/`.
* **Notebook:** `notebooks/02_study2_8_parameter_sensitivity.ipynb`.

## Study 8: per-dataset parameter selection

Analysis-only reuse of Study 2's folds: for each parameter group, model and target, each fold is held out in turn, the best swept value is chosen on the other two folds and compared with the default on the held-out fold.
`scripts/analyze_param_hpo_generalization.py` → `results/analysis/param_hpo_generalization/`.

## Study 3: spectral quality

* **3a** (corpus-wide, observational): within-domain slope of each recipe's benefit over `none` against the label-free quality proxy of `scripts/compute_spectral_quality.py` (stored per dataset in `configs/dataset_metadata.json`). Computed by `scripts/analyze_prep_effects_kfold.py` (`spectral_quality_*.csv`). Intervals are withheld when fewer than ten datasets support a slope.
* **3b** (Sugar acquisition time): high-SNR (5 s) vs. low-SNR (0.5 s) acquisitions of the same mixtures; fitted on the Study 5 grid and analysed by `scripts/analyze_study5_kfold.py` (`sugar_snr_contrast.csv`). The low-SNR acquisition has four times as many spectra, which the design cannot separate from noise.
* **3c-i** (replicate averaging): replicate groups inferred from identical target vectors (`scripts/audit_dataset_grouping.py`); the eight CPU regression models on raw spectra and on group means under `none`, `emsc` and `prep_ensemble`. Runner `scripts/run_replicate_averaged.py`, scores `scripts/extract_replicate_averaging_scores.py`, analysis `scripts/analyze_replicate_averaging.py` → `results/replicate_averaging/analysis_fullmatrix/`.
* **3c-ii** (cross-instrument averaging): the mixtures of Lange et al. (2025) measured on eight spectrometers, interpolated to 304–1940 cm⁻¹ at 2 cm⁻¹ and gain-normalised per instrument; arms with N = 1, 2, 4, 8 instruments per row. Runner `scripts/run_cross_instrument_averaged.py`, scores `scripts/extract_cross_instrument_scores.py`, analysis `scripts/analyze_cross_instrument_averaging.py` → `results/cross_instrument_averaging/analysis/`.
* **Notebook:** `notebooks/03_study3_spectral_quality.ipynb`.

## Study 4: source-defined spectral regions

* **4a** (Microgel fingerprint vs. global): two provider-supplied variants of the Microgel size data, 20 recipes, eight CPU regression models, five seeds of an 80–20 holdout split without bagging. Configs `scripts/generate_microgel_fingerprint_study_configs.py` → `configs/microgel_fp_study/`; submission `cluster/submit_microgel_study.sh` → `cluster/run_prep_effects.sbatch` → `scripts/run_benchmark.py`; analysis `scripts/analyze_microgel_fingerprint_study.py` → `results/analysis/microgel_fp/`. The raw per-seed metrics are in `results/microgel_fp_<recipe>/metrics/`.
* **4b** (Sugar input region, 400–1800 cm⁻¹) and **4c** (Lange MSC fitting region, 1500–2000 cm⁻¹): fitted on the Study 5 grid and analysed by `scripts/analyze_study5_kfold.py` (`sugar_region_*.csv`, `lange_msc_*.csv`).
* **Notebook:** `notebooks/04_study4_spectral_regions.ipynb`.

## Study 5: dataset families

* **Scope:** 35 datasets, 87 targets, eleven families (`configs/dataset_specific_ablation/manifest.json`, generated by `scripts/generate_dataset_specific_ablation_configs.py`), 23 recipes, 9 CPU models, three bag folds, repeat 0 of three folds.
* **Jobs:** `scripts/build_kfold_jobspecs.py` → `cluster/run_kfold_experiment_batched.sbatch`.
* **Analysis:** `scripts/analyze_study5_kfold.py` → `results/kfold/study5/analysis/main/` (also Studies 3b, 4b and 4c); figures `scripts/plot_study5.py`.
* **Verdicts:** a recipe is consistently helpful or harmful in a family when its dataset-clustered interval excludes zero; verdicts only for families with at least three datasets. Ranking agreement by Kendall's W with a permutation p against random sets of datasets of the same stratum and size.
* **Notebook:** `notebooks/05_study5_dataset_families.ipynb`.

## Study 9: tiny datasets

* **Scope:** the 16 datasets with fewer than 50 spectra (`configs/small_n_study/manifest.json`, generated by `scripts/generate_small_n_study_configs.py`): 12 regression datasets (38 targets) and four binary datasets, 9 CPU models, ten repeats of three folds fitted, repeat 0 analysed.
* **Analysis:** `scripts/analyze_small_n_study.py` → `results/kfold/study9/analysis/`; pools in which all 23 recipes tie are dropped (51 pools: GBM everywhere, SVM on ten acid-titration targets). `scripts/study9_repeat_variance.py` → `results/kfold/study9/analysis_repeat_variance/` uses all ten repeats to show the split-to-split variance of a single-repeat analysis.
* **Selection:** per target, the recipe is picked on two folds and scored on the third, compared with `none` and with the model's Study 1 fixed-best recipe; the same procedure on Study 1's folds is the reference.
* **Notebook:** `notebooks/09_study9_tiny_datasets.ipynb`.

## Compute

`scripts/extract_fit_times.py` collects per-fit training and inference times on the cluster, and `scripts/collect_compute_resources.py` aggregates them into `results/analysis/compute_resources*.csv` and the paper's compute table.
