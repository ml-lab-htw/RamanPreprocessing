# Using the recipes, and testing a new model or recipe

`ramanprep` ships the benchmark's 26 preprocessing recipes as scikit-learn transformers. It also ships the outer folds of the paper's 104 targets and the score of every configuration in the paper (15 models × 26 recipes).
Install it with RamanBench's preprocessing transformers:

```bash
pip install -e ".[bench]"
```

## Preprocess spectra with a recipe

```python
import ramanprep
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import make_pipeline

ramanprep.recipe_names()                      # the 26 recipes, "none" included
ramanprep.recipe_definition("bc_snv_avgpool") # its steps and parameters
model = make_pipeline(ramanprep.recipe("bc_snv_avgpool"), PLSRegression(10, scale=False))
model.fit(X_train, y_train)                   # X: spectra as rows, Raman shifts as columns
```

`ramanprep.recipe(name)` returns RamanBench's `RamanPreprocessor`, the code the benchmark's models ran. The output is therefore exactly what those models received.
The steps are also available one by one (`raman_bench.preprocessing.SNV`, `AsLSBaseline`, `SavitzkyGolaySmoothing`, `AveragePooling`, ...), to chain in any order in a `Pipeline` or to tune with `GridSearchCV`.

Which recipe to start with:

```python
ramanprep.default_recipe("regression", model="PLS")              # the family's recipe: snv
ramanprep.default_recipe("classification", family="Tree ensembles")
ramanprep.default_recipe("regression", rule="global")            # one recipe for all models
ramanprep.default_recipe("regression", rule="model", model="XGB") # the model's own best recipe
```

The family recipe is the paper's recommended default. For each task type it is the recipe with the lowest median change in RMSE, or the highest median gain in balanced accuracy, over the family's models and targets.

## Load a target with the paper's folds

```python
ramanprep.targets("regression")          # 91 regression and 13 classification targets
t = ramanprep.load_target("sugar_mixtures_low_snr__0")
X_train, X_test, y_train, y_test = t.split(fold=0)
```

The spectra are downloaded once from the Hugging Face mirror of the RamanBench datasets and cached in `cache_dir` (default `.cache_v1`).
`ramanprep.paper_folds()` lists every spectrum the paper used (`spectrum_id`, its row in `raman_data`) with its outer test fold. For `mlrod` and `wheat_lines` this is a sample of 30,000 spectra.

## Test a new model

Any scikit-learn estimator works. `evaluate` fits it after each recipe on the three outer folds of each target and scores it with RMSE or balanced accuracy:

```python
from sklearn.svm import SVR

res = ramanprep.evaluate(SVR(C=10), recipes=["none", "snv", "bc_snv_avgpool"], task_type="regression")
ramanprep.summarize(res)          # per recipe: median % change in RMSE against "none", share of targets worse
ramanprep.compare_with_paper(res) # median distance to each target's best configuration, next to the paper's models
```

`compare_with_paper` measures every configuration against the best configuration of its target in the paper: % RMSE above it, or percentage points of balanced accuracy below it. A median distance of 0 matches the paper's best, and a negative one beats it.
Pass `tasks=[...]` for a quick first look on a few targets.

## Test a new recipe

A recipe is any scikit-learn transformer. Pass the recipes as a dict, with `none` as the reference:

```python
from sklearn.pipeline import make_pipeline
from raman_bench.preprocessing import ArPLSBaseline, SNV, RamanPreprocessor

recipes = {
    "none": ramanprep.recipe("none"),
    "snv": ramanprep.recipe("snv"),
    "arpls_snv_strong": make_pipeline(ArPLSBaseline(lam=1e6), SNV()),
    "from_config": RamanPreprocessor({"arpls": True, "snv": True}, {"prep_arpls_lam": 1e6}),
}
res = ramanprep.evaluate(PLSRegression(10, scale=False), recipes, task_type="regression")
ramanprep.summarize(res)
```

The recipe-config form (`RamanPreprocessor(preprocessing, preprocessing_params)`) is the schema of the benchmark's own recipes (`configs/preprocessing_ablation_dl/*.json`).

## Light and full evaluation

`evaluate` is the light route. It fits the pipeline once per fold with the estimator's own settings, so a target takes seconds to minutes on a laptop.
The paper's models ran under RamanBench's protocol instead: AutoGluon/TabArena wrappers, three bagging folds inside each training fold, a time limit, and per-model defaults.
Light scores are comparable with each other, but not one to one with the paper's, which also reflect these settings.

For the full protocol, run the same pipeline through RamanBench:

```python
from raman_bench.evaluate import evaluate_estimator

evaluate_estimator("MY_SVR_SNV", regressor=make_pipeline(ramanprep.recipe("snv"), SVR(C=10)))
```

This runs RamanBench v1's protocol. Its folds equal the paper's on 98 of the 104 targets. The exceptions are the six subject-grouped datasets, whose grouped split RamanBench changed after the paper's fits.
`docs/reproduction.md` describes how to rerun the paper's own fits with the settings they used.
