import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.compute_spectral_quality import spectrum_quality_db


def test_proxy_is_invariant_to_positive_affine_intensity_change() -> None:
    rng = np.random.default_rng(7)
    spectra = rng.normal(size=(8, 256)).cumsum(axis=1) + rng.normal(scale=0.2, size=(8, 256))

    original = spectrum_quality_db(spectra)
    transformed = spectrum_quality_db(3.5 * spectra + 17.0)

    np.testing.assert_allclose(original, transformed, atol=1e-10)


def test_proxy_decreases_when_high_frequency_noise_increases() -> None:
    rng = np.random.default_rng(11)
    axis = np.linspace(-1, 1, 512)
    signal = np.exp(-((axis - 0.2) / 0.08) ** 2)[None, :]
    low_noise = signal + rng.normal(scale=0.002, size=(64, len(axis)))
    high_noise = signal + rng.normal(scale=0.05, size=(64, len(axis)))

    assert np.median(spectrum_quality_db(low_noise)) > np.median(
        spectrum_quality_db(high_noise)
    )
