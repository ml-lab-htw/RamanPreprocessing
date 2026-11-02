# Results

Every folder corresponds to a part of the paper. Each holds the scores of every fit behind that part (`fold_scores.csv.gz`, one row per outer test fold) and the analysis outputs computed from them.
The raw fit outputs (one `results.pkl` per fit, about 55 GB) are not published: the scores are enough to rerun every analysis, table and figure (see [`docs/reproduction.md`](../docs/reproduction.md)).
Every analysis uses the first repeat of three-fold cross-validation.

| Folder | Paper | Contents |
|---|---|---|
| `main_grid/` | Results, main grid | 15 models x 23 recipes x 100 targets, outer folds grouped by subject on the six subject-structured datasets |
| `main_grid/analysis/` | | normalised scores, ranks, rank tests, oracle-vs-used tiers, held-out check, spectral-quality proxy |
| `main_grid/analysis_exclude_collapsed/` | | the same without configurations that predict a constant |
| `main_grid/native_effects/` | | effects in RMSE and log loss, selection rules, variance decomposition, many-to-one tests, fold noise, calibration check, subject split |
| `main_grid/sers_sensitivity/` | | recipe ordering without the SERS datasets |
| `design_checks/per_spectrum_split/` | ESI, subject-grouped versus per-spectrum folds | the main grid with per-spectrum folds on the six subject-structured datasets |
| `design_checks/tuned_models/` | ESI, tuned linear models and SVM | the refitted fits (`arm_fold_scores.csv.gz`) and the analysis of the grid with them swapped in |
| `design_checks/physical_units/` | ESI, preprocessing parameters in physical units | as above |
| `parameter_sweep/` | Robustness to preprocessing parameters; ESI, parameter sweep | swept variants (`fold_scores.csv.gz`), method-alone groups, training-set sizes, `analysis/`, `split_matched/`, `airpls_check/` |
| `parameter_selection/` | ESI, parameter-selection check | per-dataset parameter selection scored on held-out folds |
| `tiny_datasets/` | Recipe selection on tiny datasets; ESI, tiny-dataset study | repeat 0 (`fold_scores.csv.gz`) and repeats 1–9, `analysis/`, `repeat_variance/` |
| `spectral_quality/` | Preprocessing benefit and spectral quality; ESI, spectral-quality checks | `replicate_averaging/`, `cross_instrument_averaging/` (scores and analysis); the label-free proxy is in `main_grid/analysis/spectral_quality_*.csv`, the Sugar SNR contrast in `region_and_family_checks/analysis/sugar_snr_contrast.csv` |
| `region_and_family_checks/` | Spectral regions and related datasets; ESI, region checks and dataset-family study | Sugar region, MSC fitting region and dataset families (`fold_scores.csv.gz` plus the three refits the analysis swaps in), `microgel_region/` |
| `descriptor_selector/` | ESI, choosing a recipe from dataset descriptors (exploratory) | dataset descriptors, the main-grid scores the selectors were run on, and the selector results (`v4/`, `v4_fm/`, `v4_raw/`, `v4fm_raw/`) |
| `compute/` | ESI, compute resources | fits and training hours per part and model |

## Fold-score files

`fold_scores.csv.gz` in `main_grid/` and `design_checks/per_spectrum_split/` is in the cell format that `scripts/analyze_prep_effects_kfold.py --extra-cell-scores` reads: `model`, `recipe`, `dataset`, `target_idx`, `key` (`<dataset>__<target>`), `repeat`, `fold`, `task_type`, `metric`, `score` (RMSE, log loss or ROC AUC on the test fold), `n_bag_folds`, `time_train_s`, `constant_prediction` and `rel_path` (the fit's path in the original result tree).
The other fold-score files are the raw extractions of `scripts/extract_kfold_fold_scores.py`, with `framework` (model class), `recipe`, `key`, `repeat`, `fold`, `problem_type`, `metric`, `score`, `val_score` (bagged out-of-fold score on the training fold), `num_samples` and timing columns.
`main_grid/prediction_metrics.csv.gz` adds, per main-grid fit, the test and validation set sizes, the validation score, balanced accuracy, Brier score, expected calibration error and the temperature-scaled log loss.
