# Results

Every folder corresponds to a part of the paper. Each holds the scores of every fit behind that part (`fold_scores.csv.gz`, one row per outer test fold) and the analysis outputs computed from them.
The raw fit outputs (one `results.pkl` per fit, about 55 GB) are not published: the scores are enough to rerun every analysis, table and figure (see [`docs/reproduction.md`](../docs/reproduction.md)).
Every analysis uses the first repeat of three-fold cross-validation.
Classification is scored by balanced accuracy for every target, binary and multiclass alike, and regression by RMSE; the two are never pooled.
The fits themselves store ROC AUC (binary) or log loss (multiclass), the metrics RamanBench uses while fitting (for example for early stopping), so balanced accuracy was recomputed from each fit's stored predictions (`scripts/extract_kfold_fold_scores.py --prediction-metrics --classification-only`) and swapped into the score files (`scripts/swap_classification_metric.py`).

| Folder | Paper | Contents |
|---|---|---|
| `benchmark_funnel/` | Datasets | RamanBench v1's 162 targets through the inclusion funnel (`funnel.csv`, per-target `targets.csv`), the benchmark's targets (`benchmark.json`), the small-data targets (`tiny.json`) and the channel spacing of every dataset (`axis_spacing.csv`) |
| `main_grid/` | Results | 15 models x 26 recipes x 118 targets, outer folds grouped by subject on the five subject-structured datasets; the test-target spread (`target_spread.csv`) and replicate groups (`target_groups.csv`) per target |
| `main_grid/analysis/` | | coverage, ranks, rank tests, held-out splits and their bootstrap, spectral-quality slopes, the pooling contrasts (`pooling/`) |
| `main_grid/native_effects/` | | changes in % RMSE and percentage points of balanced accuracy: recipe effects, selection rules, per-model gains, distance to the best configuration, variance decomposition, family recipes, selection by dataset size, absolute performance, per-fit times (`fit_times.csv.gz`); the figures of this analysis, the paper's among them, in `figures/` |
| `design_checks/tuned_models/` | Robustness checks, model hyperparameters | every model's cells with the tuned fits in place (`fold_scores.csv.gz`) and the benchmark's cells on the same targets, both analyses and their comparison (`comparison/`) |
| `design_checks/airpls_reference_trees/` | Theory appendix, airPLS form | RF, XGB and GBM refitted with the reference airPLS weight update, and the comparison |
| `parameter_sweep/` | Robustness checks, preprocessing parameters | swept variants on the 118 targets (`fold_scores*.csv.gz`), training-set sizes, `analysis/` (best value per group in `kfold_param_ablation_best_median.csv`), `split_matched/`, `airpls_check/` |
| `small_data/` | Small data; ESI, small data | the fold-score files of the 15 targets (repeat 0, all models; merged into `main_grid/`), validation scores of per-task CV, the earlier separate analysis `analysis/`, and `mechanism_check/` (the targets as part of the benchmark) |
| `spectral_quality/` | Spectral quality | `replicate_averaging/`, `cross_instrument_averaging/` (scores and analysis), the example spectra and the ESI figures; the quality-proxy slopes are in `main_grid/analysis/spectral_quality_*.csv`, the acquisition-time contrast in `region_and_family_checks/all_models/` |
| `region_and_family_checks/` | Spectral regions | `all_models/` (Sugar acquisition time and range, MSC fitting region, all regression models; the GPU models' restricted arms in `fold_scores_gpu_regions.csv.gz`), `microgel_region/` (fingerprint fits and analysis), and the dataset-family fits and analysis (`fold_scores*.csv.gz`, refits, `analysis/`; not reported in the paper) that supply the restricted arms of the region checks |
| `descriptor_selector/` | ESI, recipe choice from dataset descriptors | dataset descriptors (`meta_features_*`, per-fold `fold_descriptors.csv`) and the selector results: `model_aware_bacc/` and `model_aware_sparse_bacc/` (one recipe per target and model; against the family recipe in `summary_vs_family_fixed_best.csv`), `v4_bacc/` (one recipe per target) |
| `compute/` | ESI, compute resources | the fits the analyses read (`fits.csv.gz`), fits and training hours per analysis and model, the paper's tables |
| `paper_tables/` | Tables of the paper and the ESI | the LaTeX tables as the paper uses them, written from the outputs above |

## Fold-score files

`fold_scores.csv.gz` in `main_grid/` and the two cell files of `design_checks/tuned_models/` are in the cell format that `scripts/analyze_prep_effects_kfold.py --extra-cell-scores` reads: `model`, `recipe`, `dataset`, `target_idx`, `key` (`<dataset>__<target>`), `repeat`, `fold`, `task_type`, `metric`, `score` (RMSE or balanced accuracy on the test fold), `native_metric` and `native_score` (the fit's own metric and score: RMSE, ROC AUC or log loss), `n_bag_folds`, `time_train_s`, `constant_prediction` and `rel_path` (the fit's path in the original result tree).
The other fold-score files are the raw extractions of `scripts/extract_kfold_fold_scores.py`, with `framework` (model class), `recipe`, `key`, `repeat`, `fold`, `problem_type`, `metric`, `score`, `val_score` (bagged out-of-fold score on the training fold; for classification both are balanced accuracy, with `native_metric`/`native_score` as above), `num_samples` and timing columns.
`main_grid/prediction_metrics.csv.gz` adds, per main-grid fit, the test and validation set sizes, the validation score, balanced accuracy on the test and validation folds, Brier score, expected calibration error, and raw and temperature-scaled log loss.
