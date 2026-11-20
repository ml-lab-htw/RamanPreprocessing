# RamanPreprocessing

Code, configurations and analysis outputs for the paper

> **Does machine learning on Raman spectra still need preprocessing? A benchmark from chemometrics to tabular foundation models**
> Mario Koddenbrock, Christoph Lange, Mariano N. Cruz Bournazou, Peter Neubauer, Erik Rodner

The study crosses 26 preprocessing recipes with 15 models from five families (chemometric, kernel, tree ensembles, deep learning, tabular foundation models) on 104 Raman prediction targets from 39 public datasets, the targets of RamanBench v1 that remain after removing provider-preprocessed, trivial and not-learnable targets and those with fewer than 50 labelled spectra. It checks the result against the design of the main grid (subject-grouped folds, tuned models, physical-unit parameters), parameter tuning, small data (the 15 targets with fewer than 50 labelled spectra), spectral quality, spectral regions and families of related datasets.
It is built on [RamanBench](https://github.com/ml-lab-htw/RamanBench), which provides the datasets, models, preprocessing methods and the cross-validation runner.

## Quick start

```bash
git clone https://github.com/ml-lab-htw/RamanPreprocessing.git
cd RamanPreprocessing
pip install -e ".[notebooks]"
jupyter lab notebooks/
```

The base install needs only the scientific Python stack. `requirements-lock.txt` pins the environment the tests and notebooks were last run with. The notebooks read the published analysis outputs under `results/`, so no data download and no model fitting are needed to reproduce the paper's tables and figures.

## Use the recipes on your own spectra and models

The package `ramanprep` gives the benchmark's 26 recipes as scikit-learn transformers, the outer folds of its 104 targets, and the score of every configuration in the paper. With these you can preprocess your own spectra the way the benchmark did, or test a new model or recipe on the paper's folds and compare it with the paper's models:

```python
import ramanprep
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import make_pipeline

model = make_pipeline(ramanprep.recipe(ramanprep.default_recipe("regression", model="PLS")),
                      PLSRegression(10, scale=False))

res = ramanprep.evaluate(PLSRegression(10, scale=False), recipes=["none", "snv", "bc_snv_avgpool"],
                         task_type="regression")
ramanprep.summarize(res)            # median change in RMSE against no preprocessing, per recipe
ramanprep.compare_with_paper(res)   # distance to each target's best configuration in the paper
```

This needs the `bench` extra (`pip install -e ".[bench]"`), which installs RamanBench's preprocessing transformers. [`docs/extending.md`](docs/extending.md) covers new recipes, the paper's default recipes, and the full RamanBench protocol.

## Notebooks

One notebook per part of the paper; folder and notebook names follow the paper's sections.

| Notebook | Part of the paper | Question |
|---|---|---|
| [`00_overview`](notebooks/00_overview.ipynb) | Methods | Datasets, models, recipes and compute |
| [`01_main_grid`](notebooks/01_main_grid.ipynb) | Results: main grid | Which recipe helps which model, per task type? Rank tests, recipe-selection tiers, held-out check |
| [`02_parameter_sweep_and_selection`](notebooks/02_parameter_sweep_and_selection.ipynb) | Robustness to preprocessing parameters | Would tuning the preprocessing parameters change the conclusions? Does per-dataset selection pay off? airPLS check |
| [`03_spectral_quality`](notebooks/03_spectral_quality.ipynb) | Preprocessing benefit and spectral quality | Does recipe benefit depend on spectral quality? Does averaging spectra help? |
| [`04_region_checks`](notebooks/04_region_checks.ipynb) | Spectral regions | Do source-defined spectral regions help? |
| [`05_dataset_families`](notebooks/05_dataset_families.ipynb) | Related datasets | Are recipe effects consistent across instruments and substrates? |
| [`06_small_data`](notebooks/06_small_data.ipynb) | Small-data ablation | Does per-target recipe selection still work below 50 labelled spectra? |

[`docs/studies.md`](docs/studies.md) describes the design of each part and the shared analysis conventions, and lists the script and output folder behind every result; [`results/README.md`](results/README.md) maps every results folder to the paper.

## Repository layout

```
configs/      dataset lists, model rosters, dataset metadata and one JSON per preprocessing recipe/variant
  preprocessing_ablation_dl/   the 26 recipes of the main grid
  param_ablation/              parameter-sweep variants and manifest
  dataset_specific_ablation/   region and family checks (Sugar SNR and region, MSC fitting region, dataset families)
  microgel_fp_study/           Microgel region check
  small_n_study/               small-data ablation
  datasets/                    benchmark scope, the RamanBench v1 target list and the funnel config
scripts/      standalone config generators, jobspec builders, runners, analyses and plots (each has --help)
cluster/      SLURM workers and submission scripts
results/      per-fold scores of every fit and the analysis outputs, one folder per part of the paper
  benchmark_funnel/  main_grid/  design_checks/  parameter_sweep/  parameter_selection/  small_data/
  spectral_quality/  region_and_family_checks/  descriptor_selector/  compute/  paper_tables/
notebooks/    one notebook per part of the paper
src/ramanprep/   recipes, folds and light evaluation (docs/extending.md); result loaders and the figure pipeline
tests/        unit tests for generators and analyses
docs/         study designs and reproduction guide
```

## Reproduction

* **Tables and figures:** run the notebooks, or redraw all figures with
  `python -c "from ramanprep.plotting import PlotPipeline; PlotPipeline().run_all()"`.
* **Analyses:** the per-fold scores of every fit are included, so each `scripts/analyze_*.py` can be re-run without refitting.
* **Fits:** install the `experiments` extra (RamanBench 1.4.1) and submit the jobspecs to a SLURM cluster.

[`docs/reproduction.md`](docs/reproduction.md) gives the commands for all three levels.

### Tests

```bash
pip install -e ".[dev]"
pytest              # about 30 s
pytest --run-slow   # also re-runs the small-data, native-effects and selector analyses and executes every notebook
```

The tests check the normalised score and rank statistics, the configs and jobspecs against the published grid, the paper's headline numbers in `results/`, that every notebook reference resolves, that every script answers `--help` without writing files, and that re-running the analyses on the shipped per-fold scores reproduces the published outputs and the paper's tables.

## Data

All datasets are public and are loaded through RamanBench's dataset collection ([`raman-data`](https://github.com/ml-lab-htw/raman_data)); `configs/dataset_metadata.json` lists their task type, size, domain and spectral-quality proxy.
[`docs/datasets.md`](docs/datasets.md) lists each dataset's licence, source and original publication, and which results folders use it.
The raw fit outputs (one `results.pkl` per fit, about 55 GB) are not part of this repository; the per-fold scores extracted from them are, and they are enough to rerun every analysis.

## Citation

If you use this code or these results, please cite the paper (see [`CITATION.cff`](CITATION.cff)).

## License

MIT, see [`LICENSE`](LICENSE).
