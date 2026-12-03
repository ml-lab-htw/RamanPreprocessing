"""Small-data independence unit: datasets sharing samples form one unit."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from sample_series import series_map, to_unit, unit_meta  # noqa: E402


def test_fuel_instruments_are_one_unit():
    u = to_unit(pd.Series(["fuel_benchtop", "fuel_handheld", "acetic_acid_species", "microgel_synthesis"]))
    assert u[0] == u[1] != "fuel_benchtop" and u[2] == "acid_titrations" and u[3] == "microgel_synthesis"


def test_small_data_has_five_units_for_ten_datasets():
    import json
    tiny = json.loads((Path(__file__).resolve().parents[1] / "results/benchmark_funnel/tiny.json").read_text())
    ds = sorted({d for t in tiny.values() for d in t})
    # fuel (two instruments), the five acid titrations, and three datasets of their own
    assert len(ds) == 10 and to_unit(pd.Series(ds)).nunique() == 5


def test_unit_meta_adds_series_row():
    m = series_map()
    name = m["fuel_benchtop"]
    meta = pd.DataFrame({"dataset": ["fuel_benchtop", "fuel_handheld", "x"], "domain": ["fuel", "fuel", "bio"],
                         "spectral_quality_proxy_db": [10.0, 20.0, 5.0]})
    out = unit_meta(meta).set_index("dataset")
    assert out.loc[name, "domain"] == "fuel" and out.loc[name, "spectral_quality_proxy_db"] == 15.0
