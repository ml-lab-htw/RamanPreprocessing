"""Packaging, documentation and hygiene checks for the public repository."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib  # type: ignore[no-redef]

ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {".py", ".md", ".json", ".toml", ".cff", ".sh", ".sbatch", ".txt", ".ipynb", ".cfg", ".yml", ".yaml"}


def _tracked_text_files() -> list[Path]:
    try:
        out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        files = [ROOT / f for f in out.splitlines()]
    except (OSError, subprocess.CalledProcessError):
        files = [p for p in ROOT.rglob("*") if ".git" not in p.parts]
    return [p for p in files if p.is_file() and p.suffix in TEXT_SUFFIXES and "results" not in p.parts]


TEXT_FILES = _tracked_text_files()


def test_license_is_mit():
    text = (ROOT / "LICENSE").read_text()
    assert text.startswith("MIT License")
    assert tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["license"] in ("MIT", {"text": "MIT"})


def test_version_and_urls_agree_between_pyproject_and_citation():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    cff = (ROOT / "CITATION.cff").read_text()
    assert re.search(rf"^version:\s*['\"]?{re.escape(project['version'])}['\"]?\s*$", cff, re.M)
    repo = project["urls"]["Repository"]
    assert repo in cff and repo in (ROOT / "README.md").read_text()


def test_raman_bench_pin_matches_the_documented_release():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    pins = [d for d in project["optional-dependencies"]["experiments"] if d.startswith("raman-bench")]
    assert pins == ["raman-bench[full]==1.3.0"]
    assert "1.3.0" in (ROOT / "docs" / "reproduction.md").read_text()


def test_package_imports_without_the_experiment_stack():
    code = ("import sys, raman_preprocessing_paper, raman_preprocessing_paper.results, "
            "raman_preprocessing_paper.plotting; "
            "assert 'raman_bench' not in sys.modules and 'autogluon' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)


@pytest.mark.parametrize("pattern,label", [
    (r"/Users/\w+", "a local macOS path"),
    (r"/home/\w+/", "a local Linux home path"),
    (r"[\w.+-]+@(?:gmail|htw-berlin|bht-berlin)\.\w+", "an e-mail address"),
    (r"(?i)(?:api[_-]?key|token|password|secret)\s*[=:]\s*['\"][A-Za-z0-9_\-]{16,}['\"]", "a credential"),
    (r"--mail-user", "a SLURM mail address"),
])
def test_no_private_information_in_tracked_files(pattern, label):
    rx = re.compile(pattern)
    # This file holds the patterns themselves, so it is skipped.
    hits = [str(p.relative_to(ROOT)) for p in TEXT_FILES
            if p.name != Path(__file__).name and rx.search(p.read_text(errors="ignore"))]
    assert not hits, f"{label} in {hits[:5]}"


def test_study10_is_not_part_of_the_public_repository():
    assert not list(ROOT.rglob("*study10*"))
    hits = [str(p.relative_to(ROOT)) for p in TEXT_FILES
            if p.name != Path(__file__).name and re.search(r"(?i)study[ _]?10\b", p.read_text(errors="ignore"))
            and "not part of the paper" not in p.read_text(errors="ignore")]
    assert not hits, hits


_DOC_PATH = re.compile(r"`((?:scripts|configs|cluster|results|notebooks|docs|src)/[\w./\-]+?)`")


@pytest.mark.parametrize("doc", ["README.md", "docs/studies.md", "docs/reproduction.md"])
def test_paths_named_in_the_docs_exist(doc):
    """Literal repository paths in backticks must exist (placeholders like `<dir>` are skipped)."""
    missing = []
    for rel in _DOC_PATH.findall((ROOT / doc).read_text()):
        if any(ch in rel for ch in "<>*{}") or rel.endswith("/"):
            continue
        if not (ROOT / rel).exists():
            missing.append(rel)
    assert not missing, f"{doc}: {missing}"


def test_notebook_outputs_carry_no_local_paths():
    for nb in (ROOT / "notebooks").glob("*.ipynb"):
        assert "/Users/" not in nb.read_text(), nb.name
