#!/usr/bin/env python3
"""Analyze the microgel fingerprint-region study results.

Computes RMSE deltas (fingerprint − global) across recipes and models.
Outputs: microgel_fp_effect.csv, microgel_fp_interaction.csv, microgel_fp_summary.txt.

Standalone:
    python scripts/analyze_microgel_fingerprint_study.py --results-root results --run-prefix microgel_fp_

Note: microgel is a single target (1 per dataset variant), so bootstrap is over 5 seeds only.
CIs will be tighter than on multi-target aggregates, but still meaningful.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_predictions(results_root, run_prefix, recipe, model, key, seeds):
    """Load one seed-specific RMSE value for every completed matched cell."""
    rmses = []
    for seed in seeds:
        metrics_file = results_root / f"{run_prefix}{recipe}" / "metrics" / "regression_metrics.csv"
        if not metrics_file.exists():
            return None
        try:
            df = pd.read_csv(metrics_file)
            row = df[(df["key"] == key) & (df["model"] == model) & (df["seed"] == seed)]
            if row.empty:
                return None
            rmse = row["rmse"].iloc[0]
            rmses.append(rmse)
        except Exception as e:
            print(f"ERROR reading {metrics_file}: {e}")
            return None
    return rmses if len(rmses) == len(seeds) else None


def bootstrap_ci(values, n_reps=1000, ci=0.95):
    """Percentile bootstrap CI on a list of values."""
    if len(values) < 2:
        return None, None
    values = np.array(values)
    rng = np.random.default_rng(42)
    boot_deltas = []
    for _ in range(n_reps):
        resample = rng.choice(values, size=len(values), replace=True)
        boot_deltas.append(resample.mean())
    boot_deltas = np.array(boot_deltas)
    alpha = (1 - ci) / 2
    lo = np.percentile(boot_deltas, 100 * alpha)
    hi = np.percentile(boot_deltas, 100 * (1 - alpha))
    return float(lo), float(hi)


def _norm_lower_better(values: np.ndarray) -> np.ndarray:
    """RamanBench leaderboard normalisation for an error metric: best = 1, median = 0, clipped
    to [0, 1]; a degenerate pool (best == median) scores 0 (leaderboard._per_dataset_scores)."""
    e = -values
    denom = e.max() - np.median(e)
    if denom <= 0:
        return np.zeros_like(e)
    return np.clip((e - np.median(e)) / denom, 0.0, 1.0)


def normalized_region_benefit(cells: dict, n_reps: int, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray]:
    """Normalised region benefit per (recipe, model): norm(fingerprint) - norm(global).

    Microgel is one target seen through two representations, so the normalisation pool is every
    (recipe, model, region) cell. RMSE is averaged over seeds before normalising, as RamanBench
    does; the CI resamples seeds and redoes the normalisation in every draw.

    Also returns the bootstrap draws (n_reps x cells, same cell order as the frame) so pooled
    quantities -- the overall mean benefit and the per-recipe interaction vs `none` -- get
    intervals from the SAME seed resamples (added 2026-10-21; per-cell CIs unchanged).
    """
    keys = list(cells)
    g = np.array([cells[k][0] for k in keys])  # cells x seeds
    f = np.array([cells[k][1] for k in keys])

    def benefit(seed_idx):
        gm, fm = g[:, seed_idx].mean(axis=1), f[:, seed_idx].mean(axis=1)
        norm = _norm_lower_better(np.concatenate([gm, fm]))
        return norm[: len(keys)], norm[len(keys):]

    n_seeds = g.shape[1]
    norm_g, norm_f = benefit(np.arange(n_seeds))
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_reps):
        bg, bf = benefit(rng.integers(0, n_seeds, n_seeds))
        draws.append(bf - bg)
    draws = np.array(draws)
    return pd.DataFrame({
        "recipe": [k[0] for k in keys], "model": [k[1] for k in keys],
        "norm_global": norm_g, "norm_fingerprint": norm_f, "delta_norm": norm_f - norm_g,
        "delta_norm_ci_lo": np.percentile(draws, 2.5, axis=0),
        "delta_norm_ci_hi": np.percentile(draws, 97.5, axis=0),
    }), draws


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", default=str(REPO_ROOT / "results"))
    ap.add_argument("--run-prefix", default="microgel_fp_")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    args = ap.parse_args()

    results_root = Path(args.results_root)
    out_dir = Path(args.out_dir) if args.out_dir else results_root / "analysis" / "microgel_fp"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load model metadata
    with open(REPO_ROOT / "configs" / "models" / "model_metadata.json") as f:
        model_meta = json.load(f)

    # Load dataset metadata
    with open(REPO_ROOT / "configs" / "dataset_metadata.json") as f:
        dataset_meta = json.load(f)

    # Load recipe list
    import sys
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from generate_prep_configs import PRIMARY_ANALYSIS_RECIPES
    recipes = list(PRIMARY_ANALYSIS_RECIPES)

    # Arm A: recipes on raw global + fingerprint
    raw_global = "microgel_size_raw_global_0"
    raw_fingerprint = "microgel_size_raw_fingerprint_0"

    models = ["PLS", "PCR", "RIDGE", "KNN", "SVM", "RF", "GBM", "XGB"]

    # Collect results
    rows = []
    cells = {}
    for recipe in recipes:
        for model in models:
            # Load predictions for global and fingerprint
            global_rmses = load_predictions(results_root, args.run_prefix, recipe, model,
                                            raw_global, args.seeds)
            fp_rmses = load_predictions(results_root, args.run_prefix, recipe, model,
                                        raw_fingerprint, args.seeds)
            if global_rmses is None or fp_rmses is None:
                continue

            cells[(recipe, model)] = (global_rmses, fp_rmses)
            global_mean = np.mean(global_rmses)
            fp_mean = np.mean(fp_rmses)
            delta_values = np.array(global_rmses) - np.array(fp_rmses)  # positive = FP better
            delta_mean = float(np.mean(delta_values))
            delta_lo, delta_hi = bootstrap_ci(list(delta_values), args.bootstrap)

            family = model_meta.get(model, {}).get("family", "Unknown")
            fp_better = delta_lo is not None and delta_lo > 0

            rows.append({
                "recipe": recipe,
                "model": model,
                "family": family,
                "task_type": "Regression",  # Microgel is all regression
                "rmse_global": global_mean,
                "rmse_fingerprint": fp_mean,
                "delta": delta_mean,
                "delta_ci_lo": delta_lo,
                "delta_ci_hi": delta_hi,
                "fingerprint_better": fp_better,
            })

    df = pd.DataFrame(rows)
    draws = None
    if cells:
        norm_df, draws = normalized_region_benefit(cells, args.bootstrap)
        draws = pd.DataFrame(draws, columns=pd.MultiIndex.from_frame(norm_df[["recipe", "model"]]))
        df = df.merge(norm_df, on=["recipe", "model"])
    df.to_csv(out_dir / "microgel_fp_effect.csv", index=False)
    print(f"wrote {out_dir / 'microgel_fp_effect.csv'} ({len(df)} rows)")

    # Interaction: does the fingerprint delta change with preprocessing?
    none_deltas = df[df["recipe"] == "none"][["model", "delta"]].set_index("model")["delta"]
    none_norm = df[df["recipe"] == "none"].set_index("model")["delta_norm"]
    if len(none_deltas) > 0:
        interaction_rows = []
        for recipe in recipes:
            if recipe == "none":
                continue
            recipe_df = df[df["recipe"] == recipe]
            for model in models:
                model_df = recipe_df[recipe_df["model"] == model]
                if model_df.empty:
                    continue
                delta = model_df["delta"].iloc[0]
                none_delta = none_deltas.get(model)
                if none_delta is not None:
                    interaction = delta - none_delta  # how much does this recipe change the FP benefit?
                    interaction_rows.append({
                        "recipe": recipe,
                        "model": model,
                        "family": model_meta.get(model, {}).get("family", "Unknown"),
                        "delta_none": float(none_delta),
                        "delta_recipe": float(delta),
                        "interaction": float(interaction),
                        "interaction_norm": float(model_df["delta_norm"].iloc[0] - none_norm[model]),
                    })
        if interaction_rows:
            df_interact = pd.DataFrame(interaction_rows)
            df_interact.to_csv(out_dir / "microgel_fp_interaction.csv", index=False)
            print(f"wrote {out_dir / 'microgel_fp_interaction.csv'} ({len(df_interact)} rows)")
            # Per-recipe interaction averaged over models (what microgel_fp_interaction_by_recipe.pdf
            # plots), with a seed-bootstrap interval from the same draws as the per-cell CIs: in
            # every draw, mean over models of [benefit(recipe, model) - benefit(none, model)].
            rec_rows = []
            for recipe, sub in df_interact.groupby("recipe", sort=False):
                ms = list(sub["model"])
                bd = (draws.loc[:, [(recipe, m) for m in ms]].to_numpy()
                      - draws.loc[:, [("none", m) for m in ms]].to_numpy()).mean(axis=1)
                rec_rows.append({"recipe": recipe, "n_models": len(ms),
                                 "interaction_norm": float(sub["interaction_norm"].mean()),
                                 "interaction_norm_ci_lo": float(np.percentile(bd, 2.5)),
                                 "interaction_norm_ci_hi": float(np.percentile(bd, 97.5))})
            pd.DataFrame(rec_rows).to_csv(out_dir / "microgel_fp_interaction_by_recipe.csv", index=False)
            print(f"wrote {out_dir / 'microgel_fp_interaction_by_recipe.csv'} ({len(rec_rows)} rows)")

    # Summary
    if df.empty:
        raise RuntimeError("No completed matched fingerprint/global metric pairs were found.")

    overall_mean_delta = df["delta"].mean()
    overall_norm = df["delta_norm"].mean()
    pooled_draws = draws.mean(axis=1).to_numpy()  # same cells, same seed resamples
    overall_lo, overall_hi = np.percentile(pooled_draws, [2.5, 97.5])
    n_fp = int((df["delta_norm_ci_lo"] > 0).sum())
    n_gl = int((df["delta_norm_ci_hi"] < 0).sum())
    best_recipes = df.groupby("recipe")["delta_norm"].mean().nlargest(3)
    best_models = df.groupby("model")["delta_norm"].mean().nlargest(3)

    summary = f""" Microgel fingerprint-region analysis
============================================

Overall fingerprint benefit: {overall_norm:+.4f} normalised-score units, seed-bootstrap 95% CI
  [{overall_lo:+.4f}, {overall_hi:+.4f}] (RamanBench-style,
  best = 1 / median = 0 over all recipe x model x region cells; positive = fingerprint better)
  Cells whose seed-bootstrap interval favours fingerprint / global: {n_fp} / {n_gl} of {len(df)}
  Raw RMSE benefit, for reference: {overall_mean_delta:.4f} RMSE units
  (smaller RMSE = better predictions; higher delta = fingerprint helps more)

Top recipes (by mean normalised delta across models):
{chr(10).join(f'  {recipe}: {delta:+.4f}' for recipe, delta in best_recipes.items())}

Top models (by mean normalised delta across recipes):
{chr(10).join(f'  {model}: {delta:+.4f}' for model, delta in best_models.items())}

Spread of the normalised delta across cells: std={df['delta_norm'].std():.4f}.

Data: {len(df)} completed recipe×model cells; each cell has {len(args.seeds)} matched seeds.
"""

    (out_dir / "microgel_fp_summary.txt").write_text(summary)
    print(f"wrote {out_dir / 'microgel_fp_summary.txt'}")


if __name__ == "__main__":
    main()
