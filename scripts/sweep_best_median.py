#!/usr/bin/env python
r"""Best swept value per parameter group by the median change against the default (Table S7).

The paper's sweep table summarizes each swept value
by the median of its change against the sweep's default over the (model, target) pairs, the
benchmark's summary measure, instead of the mean over targets of ``analyze_kfold_param_ablation``.
Per parameter group and task type the best value is the one with the largest median gain; a tie
with the default goes to the default. The 95% interval comes from a dataset-clustered bootstrap
that re-selects the best value in every resample, so it cannot extend to the side of a loss.

Input: ``kfold_param_ablation_study1_scale_cells.csv`` of the sweep analysis (``gain_native`` per
variant, model and target: minus the log RMSE ratio, or the balanced-accuracy difference).

    python scripts/sweep_best_median.py --analysis-dir results/parameter_sweep/analysis

Output: ``<analysis-dir>/kfold_param_ablation_best_median.csv``, and
``benchmark_recipe_effects_on_sweep_pairs.csv``: each recipe's median change against ``none`` in the
benchmark (``--benchmark-cells``, the 26-recipe main grid; all-tied pools dropped) on the sweep's own
(model, target) pairs, which the ESI compares with the best swept values.
"""
from __future__ import annotations

import argparse
import binascii
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
GROUPS = ["sg", "derivative", "asls", "airpls", "arpls", "emsc", "wavelet", "crr", "gcu", "lvse",
          "avgpool", "decimate"]


def weighted_median(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Median of ``values`` (n,) repeated by integer ``weights`` (draws, n), per draw; equals
    ``np.median`` of the expanded sample (mean of the two middle elements for an even total)."""
    order = np.argsort(values, kind="stable")
    v, w = values[order], weights[:, order]
    cum = np.cumsum(w, axis=1)
    total = cum[:, -1]
    lo = np.argmax(cum > ((total - 1) // 2)[:, None], axis=1)
    hi = np.argmax(cum > (total // 2)[:, None], axis=1)
    return (v[lo] + v[hi]) / 2.0


def pick_best(medians: np.ndarray, variants: list[str], default: str) -> int:
    """Index of the largest median gain; the default wins a tie with it."""
    d = variants.index(default)
    j = int(np.nanargmax(medians))
    return d if medians[j] <= medians[d] + 1e-12 else j


def best_median(cells: pd.DataFrame, n_boot: int, seed_key: str) -> dict:
    """One parameter group and task type: best value by median gain and its re-selected interval."""
    default = cells.loc[cells["is_default"], "variant"].iloc[0]
    W = cells.pivot_table(index=["dataset", "model", "key"], columns="variant", values="gain_native")
    assert not W.isna().any().any(), "every swept value must cover the same (model, target) pairs"
    variants = list(W.columns)
    X = W.to_numpy()
    med = np.median(X, axis=0)
    best = pick_best(med, variants, default)
    datasets = W.index.get_level_values("dataset")
    uniq = sorted(set(datasets))
    row_ds = np.array([uniq.index(d) for d in datasets])
    rng = np.random.default_rng(binascii.crc32(seed_key.encode()))
    counts = np.stack([np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
                       for _ in range(n_boot)])
    weights = counts[:, row_ds]
    keep = weights.sum(axis=1) > 0
    weights = weights[keep]
    draws = np.stack([weighted_median(X[:, i], weights) for i in range(len(variants))], axis=1)
    picked = np.array([pick_best(r, variants, default) for r in draws])
    gain = draws[np.arange(len(draws)), picked]
    return {"default_variant": default, "best_variant": variants[best], "best_is_default": variants[best] == default,
            "gain_native_median": float(med[best]),
            "gain_native_median_ci_lo": float(np.percentile(gain, 2.5)),
            "gain_native_median_ci_hi": float(np.percentile(gain, 97.5)),
            "selection_stability": float(np.mean(picked == best)),
            "n_variants": len(variants), "n_pairs": len(W), "n_datasets": len(uniq), "n_boot": int(keep.sum())}


def benchmark_recipe_effects(cells_path: Path, degenerate: Path, pairs: pd.DataFrame, out: Path) -> None:
    """Median change of every benchmark recipe against ``none`` on the sweep's (model, target) pairs."""
    c = pd.read_csv(cells_path, low_memory=False, usecols=["model", "recipe", "key", "task_type", "repeat", "score"])
    c = c[c["repeat"] == 0].merge(pairs, on=["model", "key"])
    deg = pd.read_csv(degenerate, usecols=["model", "key"]).assign(_d=1)
    c = c.merge(deg, on=["model", "key"], how="left")
    c = c[c["_d"].isna()]
    m = c.groupby(["task_type", "model", "key", "recipe"])["score"].mean().unstack("recipe")
    rows = []
    for t, x in m.groupby(level="task_type"):
        gain = -np.log(x.div(x["none"], axis=0)) if t == "regression" else x.sub(x["none"], axis=0)
        for r, v in gain.drop(columns="none").median().items():
            pct = 100.0 * (np.exp(-v) - 1.0) if t == "regression" else 100.0 * v
            rows.append({"task_type": t, "recipe": r, "gain_native_median": v, "change_pct_or_pp": pct, "n_pairs": len(x)})
    d = pd.DataFrame(rows).sort_values(["task_type", "gain_native_median"], ascending=[True, False])
    d.to_csv(out, index=False)
    for t, g in d.groupby("task_type"):
        b = g.iloc[0]
        print(f"benchmark on the sweep pairs, {t}: largest median gain {b.recipe} {b.change_pct_or_pp:+.1f} "
              f"over {int(b.n_pairs)} pairs -> {out.name}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis-dir", type=Path, default=REPO_ROOT / "results/parameter_sweep/analysis")
    ap.add_argument("--config-dir", type=Path, default=REPO_ROOT / "configs" / "param_ablation")
    ap.add_argument("--variant-prefix", default="paramabl_")
    ap.add_argument("--n-bootstrap", type=int, default=2000)
    ap.add_argument("--benchmark-cells", type=Path,
                    default=REPO_ROOT / "results/main_grid/fold_scores.csv.gz")
    ap.add_argument("--degenerate-pools", type=Path,
                    default=REPO_ROOT / "results/main_grid/analysis/degenerate_pools.csv")
    args = ap.parse_args()

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from analyze_param_ablation import _json_params, _variants

    variants = _variants(args.config_dir, args.variant_prefix)
    pcols = [c for c in variants if c.startswith("prep_")]
    params = variants.set_index("variant")
    cells = pd.read_csv(args.analysis_dir / "kfold_param_ablation_study1_scale_cells.csv")
    benchmark_recipe_effects(args.benchmark_cells, args.degenerate_pools, cells[["model", "key"]].drop_duplicates(),
                             args.analysis_dir / "benchmark_recipe_effects_on_sweep_pairs.csv")
    todo = [(g, t) for g in GROUPS for t in ("classification", "regression")]
    rows, t0 = [], time.time()
    for i, (g, t) in enumerate(todo, 1):
        sub = cells[(cells["knob_group"] == g) & (cells["classification_subtype"] == t)]
        r = best_median(sub, args.n_bootstrap, f"{g}|{t}|median")
        r = {"knob_group": g, "task_type": t,
             "default_value": _json_params(params.loc[r["default_variant"]], pcols),
             "best_value": _json_params(params.loc[r["best_variant"]], pcols), **r}
        rows.append(r)
        print(f"[{i}/{len(todo)}] {g} {t}: best {r['best_value']} median gain {r['gain_native_median']:+.4f} "
              f"[{r['gain_native_median_ci_lo']:+.4f}, {r['gain_native_median_ci_hi']:+.4f}], "
              f"{time.time() - t0:.1f} s", flush=True)
    out = pd.DataFrame(rows)
    path = args.analysis_dir / "kfold_param_ablation_best_median.csv"
    out.to_csv(path, index=False)
    print(f"done: {len(out)} rows, {int((~out['best_is_default']).sum())} with a best value other than the default "
          f"-> {path}", flush=True)


if __name__ == "__main__":
    main()
