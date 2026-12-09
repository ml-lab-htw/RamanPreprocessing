# RamanPreprocessing

Code, configurations and analysis outputs for the paper

> **Does machine learning on Raman spectra still need preprocessing? A benchmark from chemometrics to tabular foundation models**
> Mario Koddenbrock, Christoph Lange, Erik Rodner

The study crosses 26 preprocessing recipes with 15 models from five families (chemometric models, a kernel method, tree ensembles, deep networks, tabular foundation models) on 118 Raman prediction targets from 46 public datasets, the targets of RamanBench v1 that remain after removing provider-preprocessed, trivial and not-learnable targets; 15 of them have fewer than 50 labeled spectra. It checks the result against tuned model hyperparameters, preprocessing parameters, small data (those 15 targets), spectral quality and spectral regions.
It is built on [RamanBench](https://github.com/ml-lab-htw/RamanBench), which provides the datasets, models, preprocessing methods and the cross-validation runner.

<p><a href="https://github.com/ml-lab-htw/RamanBench"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ml-lab-htw/RamanBench/main/assets/logo/logo-dark.svg"><img src="https://raw.githubusercontent.com/ml-lab-htw/RamanBench/main/assets/logo/logo.svg" alt="RamanBench" width="200"></picture></a></p>

## Use the recipes

The paper's 26 preprocessing recipes are scikit-learn transformers in [RamanBench](https://pypi.org/project/raman-bench/), so they need no code from this repository:

```bash
pip install "raman-bench>=1.6.0"
```

```python
from raman_bench.preprocessing import recipe
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import make_pipeline

model = make_pipeline(recipe("bc_snv_avgpool"), PLSRegression(10, scale=False))
model.fit(X_train, y_train)   # one spectrum per row: a DataFrame with the Raman shifts (cm-1) as columns, or an array
```

A recipe runs the code the benchmark's models ran, so its output is exactly what they received. Its steps always run in the order of the table below, whatever order the recipe's name lists them in.

### Which recipe

The paper chooses the recipe in one of two ways, without inspecting the spectra.

**Per-task CV** (best in the paper): try every recipe by cross-validation inside the training data. With `none` first and the rest sorted, an exact tie goes to `none`, then to the alphabetically first recipe, as in the paper:

```python
from raman_bench.preprocessing import recipe, recipe_names
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

names = ["none"] + [n for n in recipe_names() if n != "none"]
search = GridSearchCV(Pipeline([("prep", recipe("none")), ("model", PLSRegression(10, scale=False))]),
                      {"prep": [recipe(n) for n in names]}, cv=3, scoring="neg_root_mean_squared_error")
search.fit(X_train, y_train)
names[search.best_index_]     # the chosen recipe; search.predict(X_test) uses it
```

**Family recipe** (one fixed recipe per model family, when CV is too costly):

| Model family | Regression | Classification |
|---|---|---|
| Chemometric models (PLS, PCR, ridge, kNN, PCA-LDA) | `snv` | `sg_rubberband_snv` |
| Kernel method (SVM) | `all` | `all` |
| Tree ensembles (RF, GBM, XGBoost) | `prep_ensemble` | `bc_sg_msc` |
| Deep networks (DeepCNN, ReZeroNet) | `bc_snv_avgpool` | `avgpool` |
| Tabular foundation models (TabPFN-3.5, TabICLv2, Kumo-Tabular, RamanPFN) | `msc` | `sg_d1_snv` |
| Global recipe (one recipe for all models) | `bc_snv_avgpool` | `sg_rubberband_snv` |

With this repository installed (`pip install "ramanprep[bench] @ git+https://github.com/ml-lab-htw/RamanPreprocessing.git"`), `ramanprep.default_recipe("regression", model="PLS")` or `ramanprep.default_recipe("classification", family="Deep networks")` returns the same choices.

### The 26 recipes

| Group | Recipe | Steps, in the order they run |
|---|---|---|
| Reference | `none` | the spectrum as supplied |
| Single steps | `sg`, `bc`, `snv`, `msc`, `emsc`, `stdscale` | Savitzky-Golay smoothing; AsLS baseline; SNV; MSC; EMSC; standard scaling of each channel |
| Baseline correction with other steps | `bc_sg` | Savitzky-Golay smoothing, AsLS baseline |
| | `bc_snv` | AsLS baseline, SNV |
| | `bc_sg_snv` | Savitzky-Golay smoothing, AsLS baseline, SNV |
| | `bc_sg_msc` | Savitzky-Golay smoothing, AsLS baseline, MSC |
| | `airpls_snv`, `arpls_snv` | airPLS or arPLS baseline, SNV |
| | `sg_rubberband_snv` | Savitzky-Golay smoothing, rubberband baseline, SNV |
| | `wavelet_bc_snv` | wavelet denoising, AsLS baseline, SNV |
| Other steps followed by SNV | `crr_snv` | cosmic-ray removal, SNV |
| | `sg_d1_snv`, `sg_d2_snv` | Savitzky-Golay first or second derivative, SNV |
| Pooling | `avgpool` | mean of each run of five channels |
| | `bc_snv_avgpool` | AsLS baseline, SNV, mean of five channels |
| | `decimate` | every fifth channel |
| Full pipeline | `all` | cosmic-ray removal, Savitzky-Golay smoothing, AsLS baseline, MSC, SNV, standard scaling |
| Learned representations | `gcu`, `lvse` | GCU or LVSE features |
| Concatenated recipes | `gcu_lvse` | GCU and LVSE features |
| | `prep_ensemble` | outputs of `snv`, `emsc`, `airpls_snv` and `none` |

`recipe_description(name)` prints the steps, `recipe_definition(name)` the parameters. Each step is also its own transformer (`raman_bench.preprocessing.SNV`, `AsLSBaseline`, `SavitzkyGolaySmoothing`, `AveragePooling`, ...) to chain in any order or tune with `GridSearchCV`.

`ramanprep` also scores a new model or recipe on the paper's 118 targets and folds and compares it with the paper's 15 models; see [below](#score-a-model-or-recipe-on-the-papers-targets).

## Reproduce the paper's tables and figures

```bash
git clone https://github.com/ml-lab-htw/RamanPreprocessing.git
cd RamanPreprocessing
pip install -e ".[notebooks]"
jupyter lab notebooks/
```

The base install needs only the scientific Python stack. `requirements-lock.txt` pins the environment the tests and notebooks were last run with. The notebooks read the published analysis outputs under `results/`, so no data download and no model fitting are needed to reproduce the paper's tables and figures.

## Score a model or recipe on the paper's targets

The package `ramanprep` gives the benchmark's 26 recipes as scikit-learn transformers, the outer folds of its 118 targets, and the score of every configuration in the paper. With these you can preprocess your own spectra the way the benchmark did, or test a new model or recipe on the paper's folds and compare it with the paper's models:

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

One notebook per part of the paper, in the paper's order; each prints the numbers the text quotes beside the table or figure they come from.

| Notebook | Part of the paper | Tables and figures |
|---|---|---|
| [`00_overview`](notebooks/00_overview.ipynb) | Methods; ESI datasets, recipes and compute | Tables 2, 3, S1, S2, S11 |
| [`01_main_grid`](notebooks/01_main_grid.ipynb) | Results 4.1–4.3; ESI additional results of the benchmark | Figures 1–6, Table 4; Tables S3–S7, Figures S1, S2 |
| [`02_robustness_checks`](notebooks/02_robustness_checks.ipynb) | Results 4.4.1; ESI robustness checks | Tables S9, S10 |
| [`03_spectral_quality`](notebooks/03_spectral_quality.ipynb) | Results 4.4.2; ESI spectral quality | Figures S3, S4 |
| [`04_region_checks`](notebooks/04_region_checks.ipynb) | Results 4.4.2; ESI spectral regions | |
| [`05_small_data`](notebooks/05_small_data.ipynb) | Results 4.3; ESI small data | Table S8 |
| [`06_recipe_selectors`](notebooks/06_recipe_selectors.ipynb) | ESI, recipe choice from dataset descriptors | |

[`docs/studies.md`](docs/studies.md) describes the design of each part and the shared analysis conventions, and lists the script and output folder behind every result; [`results/README.md`](results/README.md) maps every results folder to the paper.

## Repository layout

```
configs/      dataset lists, model rosters, dataset metadata and one JSON per preprocessing recipe/variant
  preprocessing_ablation_dl/   the 26 recipes of the main grid
  param_ablation/              parameter-sweep variants and manifest
  dataset_specific_ablation/   region checks (Sugar acquisition time and range, MSC fitting region) and dataset families
  revision/                    tuned-model check
  small_n_study/               small-data targets (their own fits)
  datasets/                    benchmark scope, the RamanBench v1 target list and the funnel config
scripts/      standalone config generators, jobspec builders, runners, analyses and plots (each has --help)
cluster/      SLURM workers and submission scripts
results/      per-fold scores of every fit and the analysis outputs, one folder per part of the paper
  benchmark_funnel/  main_grid/  design_checks/  parameter_sweep/  small_data/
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

The tests check the change against no preprocessing and the rank statistics, the configs and jobspecs against the published grid, the paper's headline numbers in `results/`, that every notebook reference resolves, that every script answers `--help` without writing files, and that re-running the analyses on the shipped per-fold scores reproduces the published outputs and the paper's tables.

## Data

All datasets are public and are loaded through RamanBench's dataset collection ([`raman-data`](https://github.com/ml-lab-htw/raman_data)); `configs/dataset_metadata.json` lists their task type, size, domain and spectral-quality proxy.
[`docs/datasets.md`](docs/datasets.md) lists each dataset's licence, source and original publication, and which results folders use it.
The raw fit outputs (one `results.pkl` per fit, about 55 GB) are not part of this repository; the per-fold scores extracted from them are, and they are enough to rerun every analysis.

## Citation

If you use this code or these results, please cite the paper (see [`CITATION.cff`](CITATION.cff)).

## License

MIT, see [`LICENSE`](LICENSE).
