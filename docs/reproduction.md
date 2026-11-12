# Reproduction

There are three levels of reproduction, from cheapest to most expensive.

## 1. Tables and figures from the published outputs (minutes, laptop)

Every table and figure of the paper can be regenerated from the CSVs under `results/`:

```bash
pip install -e ".[notebooks]"
jupyter lab notebooks/                     # one notebook per part of the paper
python -c "from raman_preprocessing_paper.plotting import PlotPipeline; PlotPipeline().run_all()"
```

`PlotPipeline().run_all()` redraws all figures into the `figures/` folder of each analysis directory.
The illustration of the two normalised scores uses synthetic values and is drawn on its own: `python scripts/plot_normalised_scores.py --out figures/normalised_scores.pdf`.

## 2. Re-running the analyses from the per-fold scores (hours, workstation)

The per-fold scores of every fit are included, so each analysis script can be re-run without refitting.
Every default input points to the published files, so a bare run reproduces the published outputs; pass `--out-dir <new dir>` to keep them for comparison.

| Part of the paper | Per-fold input | Analysis command |
|---|---|---|
| Main grid (normalised scores, rank tests, tiers, spectral-quality proxy) | `results/main_grid/fold_scores.csv.gz` | `python scripts/analyze_prep_effects_kfold.py --results-root <empty dir> --extra-cell-scores results/main_grid/fold_scores.csv.gz --out-dir <new dir>` |
| Benchmark funnel | `configs/datasets/benchmark_funnel.json`, `configs/datasets/ramanbench_v1/` | `python scripts/build_benchmark_funnel.py --out-dir <new dir>` (needs `raman-data`; it loads the datasets whose labels are incomplete to count labelled spectra) |
| Main grid in native units | the above, `prediction_metrics.csv.gz`, `subject_grouped_fold_scores.csv.gz`, the per-spectrum and small-data scores | `python scripts/analyze_study1_native_effects.py --out-dir <new dir>` |
| Family recipes, chemometric versus foundation models | the above | `python scripts/family_recipes_by_median.py --out <new CSV>`, `python scripts/chemometric_vs_foundation.py --native-dir <copy of native_effects/>` |
| Per-spectrum folds | `results/design_checks/per_spectrum_split/fold_scores.csv.gz` | as for the main grid |
| Tuned models, physical units | `results/design_checks/{tuned_models,physical_units}/arm_fold_scores.csv.gz` | `python scripts/build_revision_cell_scores.py --arm A` (or `B`) `--fold-scores <arm CSV> --out <grid CSV>`, then as for the main grid with `--extra-cell-scores <grid CSV>` |
| Parameter sweep | `results/parameter_sweep/fold_scores.csv.gz`, `method_alone_fold_scores.csv.gz` | `python scripts/analyze_kfold_param_ablation.py --skip-audit --out-dir <new dir>` (`--split-matched-only` for `split_matched/`) |
| Parameter selection | `results/parameter_sweep/fold_scores.csv.gz` | `python scripts/analyze_param_hpo_generalization.py --out-dir <new dir>` |
| Small-data ablation | the three `fold_scores*.csv.gz` files and `validation_scores.csv.gz` in `results/small_data/`, `configs/small_n_study/manifest_bench_v1.json` | `python scripts/analyze_small_n_study.py --out-dir <new dir>` |
| Small data, mechanism check | `results/main_grid/native_effects/`, the main grid's and the small-data analysis and collapse flags | `python scripts/tiny_mechanism_check.py --out-dir <new dir>` |
| Region and family checks (Sugar SNR and region, MSC fitting region, families) | `results/region_and_family_checks/fold_scores.csv.gz` and the three `refit_*` files | `python scripts/analyze_study5_kfold.py --refit-fold-scores <the three refit files> --out-dir <new dir>` |
| Microgel region | `results/region_and_family_checks/microgel_region/fits/` | `python scripts/analyze_microgel_fingerprint_study.py --results-root results/region_and_family_checks/microgel_region/fits --out-dir <new dir>` |
| Descriptor selector | `results/main_grid/fold_scores.csv.gz` and `analysis/degenerate_pools.csv`, `results/descriptor_selector/meta_features_{v3,v4}_benchmark.csv` and `fold_descriptors.csv` | `python scripts/select_recipe_from_descriptors.py --out-dir <new dir>` (needs the `selector` extra) |
| Model-aware selector | the above | `python scripts/select_recipe_model_aware.py --out-dir <new dir>`, then `model_aware_vs_family.py --per-pair <new dir>/per_pair.csv` (with `--pool` for the summary over both task types), `model_aware_subset.py --per-pair <new dir>/per_pair.csv` and `model_aware_nested_reference.py --model-aware-dir <new dir>` |
| airPLS printed versus reference form | `results/parameter_sweep/airpls_check/{,swapped_targets/,benchmark_targets/}scores.csv` | `python scripts/airpls_check_summary.py --old <first> --new <second> <third> --out <new CSV>` |
| airPLS form, tree ensembles | `results/design_checks/airpls_reference_trees/fold_scores.csv.gz`, `results/main_grid/prediction_metrics.csv.gz` | `python scripts/airpls_reference_trees.py --out-dir <new dir>` |
| Compute | `results/compute/fits.csv.gz` | `python scripts/collect_compute_used.py --out-dir <new dir>` |
| Paper tables | the published analysis outputs | `python scripts/write_study1_paper_tables.py --out-dir <new dir>`; `write_family_recipe_table.py`, `write_param_sweep_table.py` and `write_dataset_overview_table.py` with `--out <new file>` |
| Replicate averaging | `results/spectral_quality/replicate_averaging/scores.csv.gz` | `python scripts/analyze_replicate_averaging.py --scores <file> --out-dir <new dir>` |
| Cross-instrument averaging | `results/spectral_quality/cross_instrument_averaging/scores.csv.gz` | `python scripts/analyze_cross_instrument_averaging.py --scores <file> --out-dir <new dir>` |

Run each script with `--help` for all options; the bootstrap resamples use fixed seeds.
The descriptor-selector outputs (`results/descriptor_selector/`) were computed on Linux (x86-64, scikit-learn 1.7.2, LightGBM 4.6.0). On macOS (arm64) the same code and inputs give the same results for most selectors, but the random-forest, kNN and LightGBM selectors can pick a different recipe where candidates nearly tie, which moves their mean scores by up to about 0.015 (the model-aware selectors by up to 0.003); the conclusions do not change.
`tests/test_reproduction.py` reruns several of these analyses and compares every CSV with the published one.

## 3. Refitting (cluster)

The fits ran on a SLURM cluster with 64-core AMD EPYC nodes and NVIDIA A100 GPUs; the fits that enter the analyses took about 17,700 training hours (16,300 for the CPU models, 1,400 for the GPU models), of which the benchmark took about 1,200 and 1,100 (see `notebooks/00_overview.ipynb`).

### Environment

```bash
git clone https://github.com/ml-lab-htw/RamanBench.git
cd RamanBench && git checkout v1.4.1     # first release with the kNN fix (PR #152) the k-fold fits used
cd .. && git clone https://github.com/ml-lab-htw/RamanPreprocessing.git

conda create -n prep_effects python=3.11 && conda activate prep_effects
pip install -e "./RamanBench[full]"
pip install -e "./RamanPreprocessing[experiments,dev]"
```

The sbatch workers expect the two checkouts side by side (`RamanPreprocessing/../RamanBench`) and a conda env named `prep_effects`; they run `RamanBench/scripts/run_experiment.py` for every jobspec line.
Datasets are downloaded by `raman-data` on first use; set `RAMAN_BENCH_CACHE` to a shared directory (default `~/.cache/raman_bench`) so that concurrent jobs reuse one cache.
Model tokens (for example `TABPFN_TOKEN`) can be placed in a `.env` file at the repository root, which the workers source; never commit it.

At the end of the campaign the environment had AutoGluon 1.6.3b20260917, TabArena 0.1.0, TabPFN 9.1.0, TabICL 2.1.1, scikit-learn 1.7.2, LightGBM 4.6.0, XGBoost 3.1.3, PyTorch 2.9.1 and raman-data 1.6.2.

On GPU nodes without a system C toolchain, Kumo-Tabular's Triton kernels need a compiler inside the env (`conda install -c conda-forge gcc_linux-64 gxx_linux-64 sysroot_linux-64=2.17`); `cluster/run_kfold_experiment_gpu.sbatch` exports `CC` accordingly.

### Jobspecs and submission

A jobspec is a text file with one fit per line: `<recipe_config> <dataset> <target_idx> <model> <repeat> <fold>`.
The builders regenerate the jobspecs of each part:

```bash
python scripts/build_kfold_jobspecs_study1.py --out-cpu jobspecs/main_grid_cpu.txt --out-gpu jobspecs/main_grid_gpu.txt
python scripts/build_kfold_jobspecs_param_ablation.py --n-repeats 1 --n-splits 3 --out jobspecs/parameter_sweep.txt
python scripts/build_kfold_jobspecs.py --n-repeats 1 --n-splits 3 --out jobspecs/region_and_family_checks.txt
python scripts/build_kfold_jobspecs_param_ablation.py --manifest configs/small_n_study/manifest_bench_v1.json \
    --recipe-dir configs/preprocessing_ablation_dl --models configs/models/study1_active.json \
    --n-repeats 1 --n-splits 3 --out jobspecs/small_data.txt
```

The main-grid builder reads `configs/datasets/{classification,regression}_bench_v1.json` and the target restriction in `regression_bench_v1.targets.json`.
The small-data jobspec lists every target of the ten datasets; keep the lines of the targets in the manifest's `targets` lists (on the two gasoline datasets only target 1, the octane number).

The jobspec of the region and family checks that was actually fitted is included as `cluster/jobspecs/study5_v2/study5_v2_rep0_full_scope.txt`, because `scripts/analyze_study5_kfold.py` reads it to define the expected cells.
The config generators (`scripts/generate_*_configs.py`) rewrite the files under `configs/` when run; the committed configs are their exact output.

Submit a jobspec as an array job; each CPU task runs `BATCH_SIZE` consecutive lines:

```bash
N=$(wc -l < jobspecs/main_grid_cpu.txt); B=50
sbatch --array=0-$(( (N + B - 1) / B - 1 )) \
       --export=ALL,JOBSPEC=jobspecs/main_grid_cpu.txt,N_REPEATS=1,N_SPLITS=3,BATCH_SIZE=$B,NUM_BAG_FOLDS=3,TIME_LIMIT=18000 \
       cluster/run_kfold_experiment_batched.sbatch

sbatch --array=0-$(( $(wc -l < jobspecs/main_grid_gpu.txt) - 1 )) --mem=64G \
       --export=ALL,JOBSPEC=jobspecs/main_grid_gpu.txt,N_REPEATS=1,N_SPLITS=3,NUM_BAG_FOLDS=3,TIME_LIMIT=18000 \
       cluster/run_kfold_experiment_gpu.sbatch
```

`cluster/submit_kfold_param_ablation.sh` wraps the same pattern for the parameter sweep (chunking, `--dry-run`).
Every fit writes a `results.pkl` under `results/kfold/v1/data/<model>__recipe_<recipe>/<dataset>__<target>/<repeat>_<fold>/`; fits are cached, so an interrupted array can simply be resubmitted.
`scripts/extract_kfold_fold_scores.py` turns a result tree into the per-fold score CSVs used above.

Replicate and cross-instrument averaging use their own runners (`scripts/run_replicate_averaged.py`, `scripts/run_cross_instrument_averaged.py`) on the same worker, selected through the worker's `RUNNER` variable.

### Microgel region check (holdout runner)

The Microgel region check was fitted earlier with RamanBench's holdout pipeline (`raman_bench.predictions`), which RamanBench removed after release 1.1.1.
Re-running it needs `raman-bench==1.1.1`:

```bash
python scripts/generate_microgel_fingerprint_study_configs.py
bash cluster/submit_microgel_study.sh --jobspec-name microgel_fp --dry-run
```
