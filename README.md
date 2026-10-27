# RamanPreprocessing

Code, configurations and analysis outputs for the paper

> **Rigorous Preprocessing Evaluation in Raman Spectroscopy: Separating Universal Rules from Data- and Model-Dependent Effects**
> Mario Koddenbrock, Christoph Lange, Mariano N. Cruz Bournazou, Peter Neubauer, Erik Rodner

The study crosses 23 preprocessing recipes with 15 models from five families (chemometric, kernel, tree ensembles, deep learning, tabular foundation models) on 100 Raman prediction targets from 42 public datasets, and checks the result with auxiliary studies on parameter tuning, spectral quality, spectral regions, related-dataset families and tiny datasets.
It is built on [RamanBench](https://github.com/ml-lab-htw/RamanBench), which provides the datasets, models, preprocessing methods and the cross-validation runner.

## Quick start

```bash
git clone https://github.com/ml-lab-htw/RamanPreprocessing.git
cd RamanPreprocessing
pip install -e ".[notebooks]"
jupyter lab notebooks/
```

The base install needs only the scientific Python stack. The notebooks read the published analysis outputs under `results/`, so no data download and no model fitting are needed to reproduce the paper's tables and figures.

## Studies and notebooks

| Notebook | Study | Question |
|---|---|---|
| [`00_overview`](notebooks/00_overview.ipynb) | – | Datasets, models, recipes and compute |
| [`01_study1_main_benchmark`](notebooks/01_study1_main_benchmark.ipynb) | 1 | Which recipe helps which model, per task type? Rank tests, recipe-selection tiers, held-out check |
| [`02_study2_8_parameter_sensitivity`](notebooks/02_study2_8_parameter_sensitivity.ipynb) | 2, 8 | Would tuning the preprocessing parameters change the conclusions? Does per-dataset selection pay off? airPLS check |
| [`03_study3_spectral_quality`](notebooks/03_study3_spectral_quality.ipynb) | 3a–3c | Does recipe benefit depend on spectral quality? Does averaging spectra help? |
| [`04_study4_spectral_regions`](notebooks/04_study4_spectral_regions.ipynb) | 4a–4c | Do source-defined spectral regions help? |
| [`05_study5_dataset_families`](notebooks/05_study5_dataset_families.ipynb) | 5 | Are recipe effects consistent across instruments and substrates? |
| [`09_study9_tiny_datasets`](notebooks/09_study9_tiny_datasets.ipynb) | 9 | Does per-target recipe selection still work below 50 spectra? |

Study numbers follow the paper; there are no Studies 6 and 7.
[`docs/studies.md`](docs/studies.md) describes each study's design and the shared analysis conventions, and lists the script and output folder behind every result.

## Repository layout

```
configs/      dataset lists, model rosters, dataset metadata and one JSON per preprocessing recipe/variant
  preprocessing_ablation_dl/   the 23 Study 1 recipes
  param_ablation/              Study 2 parameter variants and manifest
  dataset_specific_ablation/   Study 5 (and 3b, 4b, 4c) variants and manifest
  microgel_fp_study/           Study 4a recipes
  small_n_study/               Study 9 manifest
scripts/      standalone config generators, jobspec builders, runners, analyses and plots (each has --help)
cluster/      SLURM workers and submission scripts
results/      published analysis outputs (CSV) and per-fold scores of every fit
notebooks/    one notebook per study
src/raman_preprocessing_paper/   result loaders for the notebooks and the figure pipeline
tests/        unit tests for generators and analyses
docs/         study designs and reproduction guide
```

## Reproduction

* **Tables and figures:** run the notebooks, or redraw all figures with
  `python -c "from raman_preprocessing_paper.plotting import PlotPipeline; PlotPipeline().run_all()"`.
* **Analyses:** the per-fold scores of every fit are included, so each `scripts/analyze_*.py` can be re-run without refitting.
* **Fits:** install the `experiments` extra (RamanBench 1.3.0) and submit the jobspecs to a SLURM cluster.

[`docs/reproduction.md`](docs/reproduction.md) gives the commands for all three levels.

### Tests

```bash
pip install -e ".[dev]"
pytest              # about 30 s
pytest --run-slow   # also re-runs Study 9's analysis and executes every notebook (about 7 min)
```

The tests check the normalised score and rank statistics, the configs and jobspecs against the published grid, the paper's headline numbers in `results/`, that every notebook reference resolves, that every script answers `--help` without writing files, and that re-running the analyses of Studies 3c, 4a, 5 (and, with `--run-slow`, 9) on the shipped per-fold scores reproduces the published outputs.

## Data

All datasets are public and are loaded through RamanBench's dataset collection ([`raman-data`](https://github.com/ml-lab-htw/raman_data)); `configs/dataset_metadata.json` lists their task type, size, domain and spectral-quality proxy.
The raw fit outputs (one `results.pkl` per fit, about 55 GB) are not part of this repository; the per-fold scores extracted from them are.

## Citation

If you use this code or these results, please cite the paper (see [`CITATION.cff`](CITATION.cff)).

## License

MIT, see [`LICENSE`](LICENSE).
