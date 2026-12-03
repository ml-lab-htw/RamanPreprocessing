"""Every plot script stays on the Okabe-Ito palette: no other data colours, no stock colour maps."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import plot_style  # noqa: E402

# Ink for text and reference lines, pale grid lines and fills behind data; none of these mark data.
INK_AND_BACKGROUND = {"#111111", "#1A1A1A", "#222222", "#333333", "#444444", "#555555",
                      "#E6E6E6", "#ECECEC", "#F2F2F2", "#F7F7F7", "#FFFFFF"}
ALLOWED = {c.upper() for c in plot_style.OKABE_ITO} | {plot_style.NEUTRAL.upper()} | INK_AND_BACKGROUND
STOCK_MAPS = re.compile(r'cmap\s*=\s*"(?!None)[^"]+"')


@pytest.mark.parametrize("path", sorted(SCRIPTS.glob("plot_*.py")), ids=lambda p: p.name)
def test_script_uses_only_the_palette(path: Path) -> None:
    text = path.read_text()
    hexes = {h.upper() for h in re.findall(r"#[0-9A-Fa-f]{6}\b", text)}
    assert hexes <= ALLOWED, sorted(hexes - ALLOWED)
    assert not STOCK_MAPS.search(text)


def test_roles_are_palette_colours() -> None:
    palette = set(plot_style.OKABE_ITO) | {plot_style.NEUTRAL}
    for mapping in (plot_style.RULE_COLORS, plot_style.LEVEL_COLORS, plot_style.FAMILY_COLORS, plot_style.DOMAIN_COLORS):
        assert set(mapping.values()) <= palette
