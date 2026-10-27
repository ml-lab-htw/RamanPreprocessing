"""Figure pipeline for the RamanPreprocessing paper.

``PlotPipeline`` runs the standalone figure scripts in ``scripts/`` on the analysis outputs
under ``results/``. Each step runs its script as a subprocess, so matplotlib/seaborn state
cannot leak between steps and every script stays usable on its own
(``python scripts/<name>.py --help``).

Usage
-----
    from raman_preprocessing_paper.plotting import PlotPipeline

    PlotPipeline().run_all()
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = REPO_ROOT / "scripts"


class PlotPipeline:
    """Renders the figures of every study from the CSVs under ``results/``.

    The numeric analyses (``scripts/analyze_*.py``) are separate steps; this class only draws.
    """

    def _run(self, script_name: str, *args: str) -> None:
        script = SCRIPTS_DIR / script_name
        if not script.exists():
            raise FileNotFoundError(f"scripts/{script_name} not found")
        subprocess.run([sys.executable, str(script), *args], check=True)

    @staticmethod
    def _dir_arg(flag: str, path: str | Path | None) -> list[str]:
        return [] if path is None else [flag, str(Path(path).resolve())]

    def study1_figures(self, analysis_dir: str | Path | None = None) -> None:
        """Study 1: critical-difference diagrams, Bradley--Terry ratings, win rates,
        aggregation robustness, model-by-recipe heatmaps, oracle-vs-used tiers and speed vs
        score (default input ``results/kfold/v1/analysis/study1``)."""
        self._run("plot_prep_effects_kfold.py", *self._dir_arg("--analysis-dir", analysis_dir))

    def study2_figures(self) -> None:
        """Study 2: parameter-sweep effects (default input ``results/analysis/kfold_param_ablation``)."""
        self._run("plot_kfold_param_ablation.py", "--no-preliminary-mark")

    def study4a_figures(self, results_dir: str | Path | None = None) -> None:
        """Study 4a: Microgel fingerprint vs. global input (default input ``results/analysis/microgel_fp``)."""
        self._run("plot_microgel_fingerprint_study.py", *self._dir_arg("--results-dir", results_dir))

    def study5_figures(self, analysis_dir: str | Path | None = None) -> None:
        """Studies 3b, 4b, 4c and 5: family heatmaps, Sugar SNR contrast, Sugar input region and
        Lange MSC fitting region (default input ``results/kfold/study5/analysis/main``)."""
        self._run("plot_study5.py", *self._dir_arg("--analysis-dir", analysis_dir))

    def study9_figures(self, analysis_dir: str | Path | None = None) -> None:
        """Study 9: the Study 1 figures on the tiny datasets plus held-out fixed-best and
        per-target selection (default input ``results/kfold/study9/analysis``)."""
        self._run("plot_small_n_study.py", *self._dir_arg("--analysis-dir", analysis_dir))

    def run_all(self) -> None:
        """Render every study's figures from the default analysis directories."""
        self.study1_figures()
        self.study2_figures()
        self.study4a_figures()
        self.study5_figures()
        self.study9_figures()
