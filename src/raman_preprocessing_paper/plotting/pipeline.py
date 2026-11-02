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
    """Renders the figures of every part of the paper from the CSVs under ``results/``.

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

    def main_grid_figures(self, analysis_dir: str | Path | None = None) -> None:
        """Main grid: critical-difference diagrams, Bradley--Terry ratings, win rates,
        aggregation robustness, model-by-recipe heatmaps, oracle-vs-used tiers and speed vs
        score (default input ``results/main_grid/analysis``)."""
        self._run("plot_prep_effects_kfold.py", *self._dir_arg("--analysis-dir", analysis_dir))

    def native_effects_figures(self, out_dir: str | Path | None = None) -> None:
        """Main grid in native units: effect map, model vs recipe, evidence ladder, in-sample vs
        held-out gain, selection by dataset size and subject-grouped folds (default input
        ``results/main_grid/native_effects``, default output ``results/main_grid/native_effects/figures``)."""
        out = Path(out_dir) if out_dir is not None else REPO_ROOT / "results" / "main_grid" / "native_effects" / "figures"
        self._run("plot_study1_native.py", "--out-dir", str(out.resolve()), "--png")

    def microgel_region_figures(self, results_dir: str | Path | None = None) -> None:
        """Microgel region check: fingerprint vs. global input (default input
        ``results/region_and_family_checks/microgel_region/analysis``)."""
        self._run("plot_microgel_fingerprint_study.py", *self._dir_arg("--results-dir", results_dir))

    def region_and_family_figures(self, analysis_dir: str | Path | None = None) -> None:
        """Sugar SNR contrast, Sugar region check, MSC fitting-region check and dataset-family
        heatmaps (default input ``results/region_and_family_checks/analysis``)."""
        self._run("plot_study5.py", *self._dir_arg("--analysis-dir", analysis_dir))

    def tiny_dataset_figures(self, analysis_dir: str | Path | None = None) -> None:
        """Tiny-dataset study: the main-grid figures on the tiny datasets plus held-out
        fixed-best and per-target selection (default input ``results/tiny_datasets/analysis``)."""
        self._run("plot_small_n_study.py", *self._dir_arg("--analysis-dir", analysis_dir))

    def run_all(self) -> None:
        """Render the figures of every part of the paper from the default analysis directories."""
        self.main_grid_figures()
        self.native_effects_figures()
        self.microgel_region_figures()
        self.region_and_family_figures()
        self.tiny_dataset_figures()
