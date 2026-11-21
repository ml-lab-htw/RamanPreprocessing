"""draw_cd_diagram with ``width``: the saved diagram, recipe labels included, fits one column of the
main article."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import plot_prep_effects as ppe  # noqa: E402
import plot_style  # noqa: E402

PAD_IN = 0.1  # matplotlib's default pad_inches around a tight bounding box, per side


def _pdf_width_in(path: Path) -> float:
    box = re.search(rb"/MediaBox \[ *0 0 ([\d.]+) ([\d.]+) *\]", path.read_bytes())  # matplotlib writes it uncompressed
    return float(box.group(1)) / 72.0


def _ranks() -> pd.Series:
    names = ["bc_snv_avgpool", "sg_rubberband_snv", "wavelet_bc_snv", "prep_ensemble", "none"] + [f"r{i:02d}" for i in range(21)]
    return pd.Series(np.linspace(9.7, 17.7, len(names)), index=names)


def test_width_fits_column(tmp_path):
    plot_style.apply()
    out = tmp_path / "cd.pdf"
    ppe.draw_cd_diagram(_ranks(), 1.12, None, out, n_blocks=1260, width=plot_style.COLUMN_WIDTH, rank_values=False)
    assert _pdf_width_in(out) <= plot_style.COLUMN_WIDTH + 2 * PAD_IN + 0.01


def test_default_is_wider_than_column(tmp_path):
    plot_style.apply()
    out = tmp_path / "cd.pdf"
    ppe.draw_cd_diagram(_ranks(), 1.12, None, out, n_blocks=1260)
    assert _pdf_width_in(out) > plot_style.COLUMN_WIDTH + 2 * PAD_IN
