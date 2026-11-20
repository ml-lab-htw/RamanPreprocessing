"""ramanprep: the preprocessing recipes, folds and results of the Raman preprocessing benchmark.

- :func:`recipe`: a benchmark recipe as a scikit-learn transformer; :func:`default_recipe` the
  paper's recommended recipe for a model family or model.
- :func:`targets`, :func:`load_target`, :func:`paper_folds`: the 104 targets and their outer folds.
- :func:`evaluate`, :func:`summarize`, :func:`compare_with_paper`: score a model or a recipe on the
  paper's folds and compare it with the paper's 15 models.

The analyses of the paper itself (``ramanprep.results``, ``ramanprep.plotting``) read the published
outputs under ``results/`` of a repository checkout.
"""

from .benchmark import Target, load_target, paper_folds, paper_scores, targets
from .evaluation import change_vs_none, compare_with_paper, config_scores, evaluate, summarize
from .recipes import FAMILIES, default_recipe, model_family, recipe, recipe_definition, recipe_description, recipe_names

__all__ = [
    "FAMILIES", "Target", "change_vs_none", "compare_with_paper", "config_scores", "default_recipe", "evaluate",
    "load_target", "model_family", "paper_folds", "paper_scores", "recipe", "recipe_definition", "recipe_description",
    "recipe_names",
    "summarize", "targets",
]
