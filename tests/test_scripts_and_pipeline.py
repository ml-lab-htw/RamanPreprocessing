"""Every script is a standalone CLI, and the figure pipeline is wired to existing scripts."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from ramanprep.plotting import PlotPipeline
from ramanprep.plotting import pipeline as pipeline_module

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = sorted(p for p in (ROOT / "scripts").glob("*.py"))
# Library modules, not CLIs.
NOT_CLI = {"plot_style.py", "recipe_rule.py", "leave_one_family_out.py", "sample_series.py", "table_align.py"}
# Runners that import RamanBench at module level (the `experiments` extra).
NEEDS_RAMAN_BENCH = {"run_cross_instrument_averaged.py", "run_replicate_averaged.py"}
HAS_RAMAN_BENCH = importlib.util.find_spec("raman_bench") is not None


def _help(script: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(script), "--help"], cwd=ROOT, capture_output=True,
                          text=True, timeout=300, env={"MPLBACKEND": "Agg", **__import__("os").environ})


def test_every_script_answers_help_without_side_effects(unchanged_tree):
    """`--help` must print usage and exit 0 -- and must not generate configs or results."""
    scripts = [s for s in SCRIPTS if s.name not in NOT_CLI
               and (HAS_RAMAN_BENCH or s.name not in NEEDS_RAMAN_BENCH)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = dict(zip(scripts, pool.map(_help, scripts)))
    failures = {s.name: (r.stderr or r.stdout).strip().splitlines()[-1:]
                for s, r in results.items() if r.returncode != 0 or "usage:" not in r.stdout}
    assert not failures, failures


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_every_script_has_a_module_docstring(script):
    import ast
    assert ast.get_docstring(ast.parse(script.read_text())), f"{script.name} has no module docstring"


def test_pipeline_steps_point_to_existing_scripts(monkeypatch):
    calls = []
    monkeypatch.setattr(PlotPipeline, "_run", lambda self, name, *args: calls.append((name, args)))
    PlotPipeline().run_all()
    assert calls, "run_all ran no step"
    names = [name for name, _ in calls]
    assert len(names) == len(set(names))
    for name in names:
        assert (pipeline_module.SCRIPTS_DIR / name).exists(), name
    study_methods = {m for m in dir(PlotPipeline) if m.endswith("_figures")}
    assert len(calls) == len(study_methods)


def test_pipeline_passes_resolved_directories(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(PlotPipeline, "_run", lambda self, name, *args: calls.append(args))
    PlotPipeline().main_grid_figures(tmp_path)
    assert calls == [("--analysis-dir", str(tmp_path.resolve()))]
    calls.clear()
    PlotPipeline().main_grid_figures()
    assert calls == [()]


def test_pipeline_reports_a_missing_script():
    with pytest.raises(FileNotFoundError):
        PlotPipeline()._run("does_not_exist.py")
