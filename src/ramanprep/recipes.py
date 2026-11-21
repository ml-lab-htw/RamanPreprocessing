"""The 26 preprocessing recipes of the benchmark and the paper's fixed recipes.

The recipes are RamanBench's named recipes (``raman_bench.preprocessing.recipes``). :func:`recipe` returns
one as a scikit-learn transformer (:class:`raman_bench.preprocessing.RamanPreprocessor`), which applies
exactly what the benchmark's models applied::

    from sklearn.cross_decomposition import PLSRegression
    from sklearn.pipeline import make_pipeline
    import ramanprep

    model = make_pipeline(ramanprep.recipe("bc_snv_avgpool"), PLSRegression(n_components=10))

:func:`default_recipe` gives the recipe the paper recommends for a model: its family's recipe (the
default of the paper), the model's own best recipe in the benchmark, or one recipe for all models.
"""

from __future__ import annotations

import json
from functools import cache
from importlib import resources

# The model families as the paper names them; the keys are the names in the result files and configs.
FAMILY_NAMES = {"Chemometric": "Chemometric", "Kernel methods": "Kernel method", "Tree ensembles": "Tree ensembles",
                "Deep learning": "Deep networks", "Tabular foundation": "Tabular foundation models"}
FAMILIES = tuple(FAMILY_NAMES.values())


@cache
def _data(name: str) -> dict:
    return json.loads(resources.files("ramanprep").joinpath("data", name).read_text())


def recipe_names() -> list[str]:
    """The 26 recipe names of the benchmark (``none`` included), sorted."""
    from raman_bench.preprocessing import recipe_names as names

    return names()


def recipe_definition(name: str) -> dict:
    """``{"preprocessing": {step: True, ...}, "preprocessing_params": {...}}`` of a benchmark recipe."""
    from raman_bench.preprocessing import recipe_definition as definition

    return definition(name)


def recipe_description(name: str) -> str:
    """The recipe's steps in the order they run, e.g. ``"AsLS baseline -> SNV -> average pooling"``."""
    from raman_bench.preprocessing import recipe_description as description

    return description(name)


def recipe(name: str, wavenumbers=None):
    """A benchmark recipe as a fresh scikit-learn transformer (RamanBench's ``recipe``)."""
    from raman_bench.preprocessing import recipe as named

    return named(name, wavenumbers=wavenumbers)


def default_recipe(task_type: str, *, family: str | None = None, model: str | None = None,
                   rule: str = "family") -> str:
    """The paper's fixed recipe for a task type (``"regression"`` or ``"classification"``).

    ``rule``:

    - ``"family"`` (the paper's default): the recipe with the lowest median change in RMSE (highest
      median gain in balanced accuracy) over the family's models and targets; give ``family`` (one of
      :data:`FAMILIES`) or a benchmark ``model`` key;
    - ``"model"``: the benchmark model's own best recipe (``model`` required);
    - ``"global"``: one recipe for all models.
    """
    d = _data("defaults.json")
    if task_type not in d["global"]:
        raise ValueError(f"task_type must be one of {sorted(d['global'])}, got {task_type!r}")
    if rule == "global":
        return d["global"][task_type]
    if rule == "model":
        if model not in d["model"][task_type]:
            raise ValueError(f"model must be one of {sorted(d['model'][task_type])} for {task_type}, got {model!r}")
        return d["model"][task_type][model]
    if rule == "family":
        if family is None and model is not None:
            family = d["model_family"][model]
        if family not in d["family"][task_type]:
            raise ValueError(f"family must be one of {sorted(d['family'][task_type])}, got {family!r}")
        return d["family"][task_type][family]
    raise ValueError(f"rule must be 'family', 'model' or 'global', got {rule!r}")


def model_family(model: str) -> str:
    """The family of a benchmark model key, as the paper names it (e.g. ``"TABICLV2"`` ->
    ``"Tabular foundation models"``)."""
    return _data("defaults.json")["model_family"][model]
