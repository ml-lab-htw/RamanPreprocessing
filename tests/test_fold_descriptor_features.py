"""select_recipe_from_descriptors.fold_features: label-using descriptors come from the fold file, label-free
ones stay per target, and a label-using descriptor without a fold value fails."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from select_recipe_from_descriptors import fold_features  # noqa: E402


def _write(tmp: Path, fold_cols=("attr_to_inst", "sup_pls_snv", "mfe2_x.mean")) -> tuple[Path, Path, Path]:
    keys = ["a__0", "b__0"]
    v3 = pd.DataFrame({"key": keys, "dataset_id": ["a", "b"], "target_idx": 0, "task_type": "regression",
                       "n_samples_used": 10, "n_channels_used": 5, "raman_snr": [1.0, 2.0],
                       "attr_to_inst": [9.0, 9.0]})
    v4 = pd.DataFrame({"key": keys, "dataset_id": ["a", "b"], "target_idx": 0, "task_type": "regression",
                       "sp_noise": [3.0, 4.0], "sup_pls_snv": [9.0, 9.0], "mfe2_x.mean": [9.0, 9.0]})
    fd = pd.DataFrame([{"key": k, "fold": f, **{c: 10 * f + i for c in fold_cols}}
                       for i, k in enumerate(keys) for f in range(3)])
    paths = tmp / "v3.csv", tmp / "v4.csv", tmp / "fd.csv"
    for df, p in zip((v3, v4, fd), paths):
        df.to_csv(p, index=False)
    return paths


def test_label_using_replaced_per_fold(tmp_path: Path) -> None:
    XF = fold_features(["a__0", "b__0"], *_write(tmp_path))
    assert len(XF) == 3
    for f, X in enumerate(XF):
        allf = X["all"]
        assert allf.loc["b__0", "sup_pls_snv"] == 10 * f + 1
        assert allf.loc["a__0", "attr_to_inst"] == 10 * f
        assert allf.loc["b__0", "raman_snr"] == 2.0 and allf.loc["a__0", "sp_noise"] == 3.0
        assert list(X["unsup"].columns) == ["raman_snr", "sp_noise"]


def test_missing_fold_value_fails(tmp_path: Path) -> None:
    with pytest.raises(AssertionError, match="without a fold value"):
        fold_features(["a__0", "b__0"], *_write(tmp_path, fold_cols=("attr_to_inst", "sup_pls_snv")))
