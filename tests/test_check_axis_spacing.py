"""check_axis_spacing.axis_stats: spacing and linearity of a Raman-shift axis."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_axis_spacing import axis_stats  # noqa: E402


def test_equally_spaced_axis_is_linear():
    s = axis_stats(np.linspace(400, 1800, 701))
    assert s["monotonic"] and s["spacing_cv"] < 1e-12 and s["nonlin_max_spacings"] < 1e-9
    assert abs(s["spacing_mean"] - 2.0) < 1e-12


def test_descending_axis_counts_as_monotonic():
    s = axis_stats(np.linspace(1800, 400, 701))
    assert s["monotonic"] and s["spacing_cv"] < 1e-12


def test_wavelength_grid_is_unequal_in_wavenumbers():
    # equally spaced in wavelength (nm) -> unequally spaced Raman shift
    lam = np.linspace(800, 1000, 1024)
    rs = 1e7 / 785 - 1e7 / lam
    s = axis_stats(rs)
    assert s["monotonic"] and s["spacing_cv"] > 0.05 and s["nonlin_max_spacings"] > 10


def test_mirror_axis_reads_numeric_column_names(tmp_path):
    import pandas as pd

    from check_axis_spacing import mirror_axis

    d = tmp_path / "snap" / "toy" / "data"
    d.mkdir(parents=True)
    pd.DataFrame([[1.0, 2.0, 3.0, 0.5]], columns=["400.5", "402.5", "404.5", "Glucose"]).to_parquet(d / "train.parquet")
    assert mirror_axis(tmp_path, "toy").tolist() == [400.5, 402.5, 404.5]
    assert mirror_axis(tmp_path, "absent") is None
