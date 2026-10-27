"""Shared fixtures and the opt-in ``slow`` tier.

The default run (``pytest``) takes about a minute. ``pytest --run-slow`` adds the tests that
re-run Study 9's analysis (about 6 minutes) and execute every notebook.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
# Directories a script must never write to when it is only asked for --help or run by a test.
GUARDED_DIRS = ("configs", "results", "cluster", "notebooks", "docs", "src")


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--run-slow", action="store_true", default=False,
                     help="also run the slow tests (Study 9 re-analysis, notebook execution)")


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "slow: takes minutes; runs only with --run-slow")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--run-slow"):
        return
    skip = pytest.mark.skip(reason="slow; run with --run-slow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


def snapshot_tree(root: Path = REPO_ROOT) -> dict[str, int]:
    """Relative path -> mtime (ns) of every file under the guarded directories."""
    snap = {}
    for name in GUARDED_DIRS:
        for dirpath, dirnames, filenames in os.walk(root / name):
            dirnames[:] = [d for d in dirnames if d not in ("__pycache__", ".ipynb_checkpoints")]
            for f in filenames:
                p = Path(dirpath) / f
                snap[str(p.relative_to(root))] = p.stat().st_mtime_ns
    return snap


@pytest.fixture
def unchanged_tree():
    """Fails the test if it created, removed or modified any file in the guarded directories."""
    before = snapshot_tree()
    yield
    after = snapshot_tree()
    created = sorted(set(after) - set(before))
    removed = sorted(set(before) - set(after))
    modified = sorted(p for p in set(before) & set(after) if before[p] != after[p])
    assert not (created or removed or modified), (
        f"repository files changed: created={created[:5]} removed={removed[:5]} modified={modified[:5]}")
