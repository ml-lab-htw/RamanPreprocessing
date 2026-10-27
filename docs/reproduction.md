# Reproduction

There are three levels of reproduction, from cheapest to most expensive.

## 1. Tables and figures from the published outputs (minutes, laptop)

Every table and figure of the paper can be regenerated from the CSVs under `results/`:

```bash
pip install -e ".[notebooks]"
jupyter lab notebooks/                     # one notebook per study
python -c "from raman_preprocessing_paper.plotting import PlotPipeline; PlotPipeline().run_all()"
```

`PlotPipeline().run_all()` redraws all figures into the `figures/` folder of each analysis directory.

## 2. Re-running the analyses from the per-fold scores (hours, workstation)

The per-fold scores of every fit are included, so each analysis script can be re-run without refitting:

| Study | Per-fold input | Analysis command |
|---|---|---|
| 1, 3a | `results/kfold/v1/analysis/study1/cell_scores.csv` | `python scripts/analyze_prep_effects_kfold.py --extra-cell-scores results/kfold/v1/analysis/study1/cell_scores.csv --out-dir <new dir>` |
| 2 | `results/kfold/v1/analysis/study2/study2_fold_scores_htw_20261021.csv`, `results/kfold/study2_isolated/analysis/study2_isolated_fold_scores_htw_20261026.csv` | `python scripts/analyze_kfold_param_ablation.py --fold-scores <both CSVs> --out-dir results/analysis/kfold_param_ablation` |
| 8 | the Study 2 fold scores | `python scripts/analyze_param_hpo_generalization.py --fold-scores <Study 2 CSV>` |
| 3b, 4b, 4c, 5 | `results/kfold/study5/analysis/study5_fold_scores_htw_20261024.csv`, `study5_bag3_fold_scores_20261025.csv` | `python scripts/analyze_study5_kfold.py --refit-fold-scores results/kfold/study5/analysis/study5_bag3_fold_scores_20261025.csv --out-dir <new dir>` |
| 3c-i | `results/replicate_averaging/study3c_i_scores_fullmatrix_20261025.csv` | `python scripts/analyze_replicate_averaging.py --scores <CSV>` |
| 3c-ii | `results/cross_instrument_averaging/study3c_ii_scores_htw_20261025.csv` | `python scripts/analyze_cross_instrument_averaging.py --scores <CSV>` |
| 4a | `results/microgel_fp_<recipe>/metrics/` | `python scripts/analyze_microgel_fingerprint_study.py` |
| 9 | `results/kfold/study9/analysis/study9_fold_scores_htw_20261021.csv` | `python scripts/analyze_small_n_study.py --fold-scores <CSV>` |

Run each script with `--help` for all options. Writing into a new `--out-dir` keeps the published outputs untouched for comparison; the bootstrap resamples use fixed seeds.

The repeat-variance analysis of Study 9 (`scripts/study9_repeat_variance.py`) needs the per-fold scores of repeats 1–9 (50 MB), which are not included; its outputs are in `results/kfold/study9/analysis_repeat_variance/`.

## 3. Refitting (cluster)

The fits ran on a SLURM cluster with 64-core AMD EPYC nodes and NVIDIA A100 GPUs; Study 1 alone took about 2,800 CPU hours and 1,500 GPU hours, and all studies together about 30,500 hours (see `notebooks/00_overview.ipynb`).

### Environment

```bash
git clone https://github.com/ml-lab-htw/RamanBench.git
cd RamanBench && git checkout v1.3.0     # the k-fold studies also had the kNN fix of RamanBench PR #152 applied
cd .. && git clone https://github.com/ml-lab-htw/RamanPreprocessing.git

conda create -n prep_effects python=3.11 && conda activate prep_effects
pip install -e "./RamanBench[full]"
pip install -e "./RamanPreprocessing[experiments,dev]"
```

The sbatch workers expect the two checkouts side by side (`RamanPreprocessing/../RamanBench`) and a conda env named `prep_effects`; they run RamanBench's `scripts/run_experiment.py` for every jobspec line.
Datasets are downloaded by `raman-data` on first use; set `RAMAN_BENCH_CACHE` to a shared directory (default `~/.cache/raman_bench`) so that concurrent jobs reuse one cache.
Model tokens (for example `TABPFN_TOKEN`) can be placed in a `.env` file at the repository root, which the workers source; never commit it.

At the end of the campaign the environment had AutoGluon 1.6.3b20260917, TabArena 0.1.0, TabPFN 9.1.0, TabICL 2.1.1, scikit-learn 1.7.2, LightGBM 4.6.0, XGBoost 3.1.3, PyTorch 2.9.1 and raman-data 1.6.2.

On GPU nodes without a system C toolchain, Kumo-Tabular's Triton kernels need a compiler inside the env (`conda install -c conda-forge gcc_linux-64 gxx_linux-64 sysroot_linux-64=2.17`); `cluster/run_kfold_experiment_gpu.sbatch` exports `CC` accordingly.

### Jobspecs and submission

A jobspec is a text file with one fit per line: `<recipe_config> <dataset> <target_idx> <model> <repeat> <fold>`.
The builders regenerate the jobspecs of each study:

```bash
python scripts/build_kfold_jobspecs_study1.py --out-cpu jobspecs/study1_cpu.txt --out-gpu jobspecs/study1_gpu.txt
python scripts/build_kfold_jobspecs_param_ablation.py --n-repeats 1 --n-splits 3 --out jobspecs/study2.txt
python scripts/build_kfold_jobspecs.py --n-repeats 1 --n-splits 3 --out jobspecs/study5.txt   # Study 5 grid (also 3b, 4b, 4c)
python scripts/build_kfold_jobspecs_param_ablation.py --manifest configs/small_n_study/manifest.json \
    --recipe-dir configs/preprocessing_ablation_dl --models configs/models/cpu_only.json \
    --n-repeats 10 --n-splits 3 --out jobspecs/study9.txt
```

The Study 5 jobspec that was actually fitted is included as `cluster/jobspecs/study5_v2/study5_v2_rep0_full_scope.txt`, because `scripts/analyze_study5_kfold.py` reads it to define the expected cells.
The config generators (`scripts/generate_*_configs.py`) rewrite the files under `configs/` when run; the committed configs are their exact output.

Submit a jobspec as an array job; each CPU task runs `BATCH_SIZE` consecutive lines:

```bash
N=$(wc -l < jobspecs/study1_cpu.txt); B=50
sbatch --array=0-$(( (N + B - 1) / B - 1 )) \
       --export=ALL,JOBSPEC=jobspecs/study1_cpu.txt,N_REPEATS=1,N_SPLITS=3,BATCH_SIZE=$B,NUM_BAG_FOLDS=3,TIME_LIMIT=18000 \
       cluster/run_kfold_experiment_batched.sbatch

sbatch --array=0-$(( $(wc -l < jobspecs/study1_gpu.txt) - 1 )) --mem=64G \
       --export=ALL,JOBSPEC=jobspecs/study1_gpu.txt,N_REPEATS=1,N_SPLITS=3,NUM_BAG_FOLDS=3,TIME_LIMIT=18000 \
       cluster/run_kfold_experiment_gpu.sbatch
```

`cluster/submit_kfold_param_ablation.sh` wraps the same pattern for Study 2 (chunking, `--dry-run`).
Every fit writes a `results.pkl` under `results/kfold/v1/data/<model>__recipe_<recipe>/<dataset>__<target>/<repeat>_<fold>/`; fits are cached, so an interrupted array can simply be resubmitted.
`scripts/extract_kfold_fold_scores.py` turns a result tree into the per-fold score CSVs used above.

Studies 3c-i and 3c-ii use their own runners (`scripts/run_replicate_averaged.py`, `scripts/run_cross_instrument_averaged.py`) on the same worker, selected through the worker's `RUNNER` variable.

### Study 4a (holdout runner)

Study 4a was fitted earlier with RamanBench's holdout pipeline (`raman_bench.predictions`), which RamanBench removed after release 1.1.1.
Re-running it needs `raman-bench==1.1.1`:

```bash
python scripts/generate_microgel_fingerprint_study_configs.py
bash cluster/submit_microgel_study.sh --jobspec-name microgel_fp --dry-run
```
