#!/usr/bin/env python
r"""Does the main grid's picture hold on the tiny datasets, and do failures depend on size?

Regression, the 13 models fitted on both the main grid and the tiny datasets. Writes to --out-dir:

- ``paired_gaps.csv``: per-task CV (``nested``) against the global and family recipe per size group,
  on each target's median over models (log ratio against ``none``), same targets on both sides.
- ``size_trend.csv``: Spearman between a target's size and its share of models worse than ``none``
  and its median change, over the five groups of Figure 5 and over log n on the main grid.
- ``size_contrast.csv``: targets worse than ``none`` for the typical model (median over models)
  below and from 100 spectra on, the trend of that failure over the groups, pair shares and the
  spread of target medians per group.
- ``variance_shares.csv``: model, recipe and interaction shares of log RMSE per target (medians over targets)
  (``analyze_study1_native_effects.variance_decomposition``), with the share of the interaction that
  fold noise alone would produce.
- ``model_response.csv`` and ``carry_over.csv``: each model's response to preprocessing on both
  suites, and how far recipe orderings, model orderings and model responses carry over.
- ``tail_shares.csv``: share of (model, target) pairs whose RMSE a rule raises by more than 25% and
  50% over ``none``, on both suites, with the paired difference to per-task CV and each rule's worst
  target (median over models).
- ``composition.csv``: the small-data rules and recipes split into the acid titrations
  (``configs/dataset_specific_ablation/manifest.json`` family ``acid_titrations``) and the other
  small-data targets: median change and share of pairs worse than ``none``.
- ``tfm_gap.csv``: PLS with its per-task CV recipe against each TFM under ``none`` on the small-data
  targets (``per_dataset_selection_nested.csv`` of the small-data analysis), all and split as above.

All intervals: dataset-cluster bootstrap, 95%.
With ``--merged`` (the small-data targets are part of the benchmark, as in the paper) the small-data
targets are the main grid's group below 50 spectra, with the global and family recipes chosen on all 118
targets; "main grid" then means the targets from 50 spectra on.

    python scripts/tiny_mechanism_check.py --merged
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from analyze_prep_effects_kfold import drop_degenerate  # noqa: E402
from sample_series import series_map, to_unit  # noqa: E402
from analyze_study1_native_effects import variance_decomposition  # noqa: E402

GROUP_ORDER = {0: 0, 50: 1, 100: 2, 200: 3, 500: 4}  # n_lo of Figure 5; 0 = tiny datasets
TAIL_THRESHOLDS = (25, 50)  # % RMSE above none that counts as a large failure (the paper quotes 50)
TFMS = ("KUMO-TABULAR", "TABPFN-V3.5", "TABICLV2", "RAMANPFN")
RULES = ("global", "family", "nested")


def pct(x):
    return 100 * np.expm1(x)


def cluster_draws(values: pd.DataFrame, n_boot: int, seed: int):
    """Yield dataset-cluster resamples of ``values`` (needs a ``dataset`` column)."""
    parts = {d: g for d, g in values.groupby("dataset")}
    names = list(parts)
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        yield pd.concat([parts[d] for d in rng.choice(names, len(names))], ignore_index=True)


def paired_gap(pairs: pd.DataFrame, a: str, b: str, n_boot: int, seed: int = 0) -> dict:
    """Rule ``a`` minus rule ``b`` on target medians over models; negative favours ``a``."""
    t = pairs.groupby(["dataset", "key"])[[a, b]].median().reset_index()
    t["d"] = t[a] - t[b]
    parts = [g["d"].to_numpy() for _, g in t.groupby("dataset")]
    rng = np.random.default_rng(seed)
    med, mean = [], []
    for _ in range(n_boot):
        v = np.concatenate([parts[i] for i in rng.integers(0, len(parts), len(parts))])
        med.append(np.median(v))
        mean.append(v.mean())
    return dict(n_targets=len(t), n_datasets=len(parts), better=int((t.d < 0).sum()), worse=int((t.d > 0).sum()),
                tied=int((t.d == 0).sum()), median_gap_pct=pct(t.d.median()),
                median_lo_pct=pct(np.percentile(med, 2.5)), median_hi_pct=pct(np.percentile(med, 97.5)),
                mean_gap_pct=pct(t.d.mean()), mean_lo_pct=pct(np.percentile(mean, 2.5)),
                mean_hi_pct=pct(np.percentile(mean, 97.5)))


def tail_rows(pairs: pd.DataFrame, suite: str, rules: list[str], n_boot: int, seed: int = 0) -> list[dict]:
    """Share of (model, target) pairs a rule makes more than ``thr``% worse than none, the paired
    difference to per-task CV (``nested``) with a dataset-cluster interval, and the worst target."""
    draws = list(cluster_draws(pairs, n_boot, seed))
    rows = []
    for thr in TAIL_THRESHOLDS:
        lim = np.log1p(thr / 100)
        share = lambda d, r: 100 * (d[r] > lim).mean()  # noqa: E731
        for r in rules:
            diff = [share(b, r) - share(b, "nested") for b in draws]
            rows.append(dict(suite=suite, rule=r, threshold_pct=thr, n_pairs=len(pairs), n_targets=pairs.key.nunique(),
                             share_pct=share(pairs, r), minus_nested_pp=share(pairs, r) - share(pairs, "nested"),
                             minus_nested_lo=np.percentile(diff, 2.5), minus_nested_hi=np.percentile(diff, 97.5),
                             worst_target_pct=pct(pairs.groupby("key")[r].median().max())))
    return rows


def composition_rows(pairs: pd.DataFrame, cube: np.ndarray, cube_ds: np.ndarray, recipes: list[str],
                     acids: set[str]) -> list[dict]:
    """Small-data rules (from ``pairs``) and recipes (from the response cube) on the acid titrations
    and on the other targets: median change over (model, target) pairs and share worse than none."""
    rows = []
    for part, in_acid in (("acid titrations", True), ("other", False)):
        p = pairs[pairs.dataset.isin(acids) == in_acid]
        for r in [r for r in ("snv", "global", "family", "nested") if r in pairs]:
            rows.append(dict(part=part, kind="rule", name=r, n_targets=p.key.nunique(), n_pairs=len(p),
                             median_pct=pct(p[r].median()), share_worse_pct=100 * (p[r] > 0).mean()))
        c = cube[np.isin(cube_ds, list(acids)) == in_acid]
        for i, r in enumerate(recipes):
            v = c[:, :, i].ravel()
            v = v[~np.isnan(v)]
            rows.append(dict(part=part, kind="recipe", name=r, n_targets=len(c), n_pairs=len(v),
                             median_pct=pct(np.median(v)), share_worse_pct=100 * (v > 0).mean()))
    return rows


def tfm_gap_rows(nested: pd.DataFrame, acids: set[str], n_boot: int, seed: int = 0) -> list[dict]:
    """Per target, PLS with its per-task CV recipe against a TFM under none (log RMSE ratio; positive:
    the TFM is better), all small-data targets and split into acid titrations and the others."""
    s = nested.set_index(["key", "model"])
    rows = []
    for tfm in TFMS:
        t = pd.DataFrame({"dataset": s.xs("PLS", level="model")["dataset"],
                          "d": np.log(s.xs("PLS", level="model")["selected_score"]
                                      / s.xs(tfm, level="model")["none_score"])}).reset_index()
        for part, sub in (("all", t), ("acid titrations", t[t.dataset.isin(acids)]),
                          ("other", t[~t.dataset.isin(acids)])):
            med = [np.median(b.d) for b in cluster_draws(sub, n_boot, seed)]
            rows.append(dict(tfm=tfm, part=part, n_targets=len(sub), n_datasets=sub.dataset.nunique(),
                             pls_better=int((sub.d < 0).sum()), median_pls_over_tfm_pct=pct(np.median(sub.d)),
                             lo_pct=pct(np.percentile(med, 2.5)), hi_pct=pct(np.percentile(med, 97.5))))
    return rows


def size_trend(pairs: pd.DataFrame, rule: str, size: str, n_boot: int, seed: int = 0) -> dict:
    """Spearman of target size against the share of models worse than none and the median change."""
    t = pairs.groupby(["dataset", "key"]).agg(share=(rule, lambda v: (v > 0).mean()), median=(rule, "median"),
                                              size=(size, "first")).reset_index()
    out = dict(rule=rule, n_targets=len(t), n_datasets=t.dataset.nunique())
    draws = list(cluster_draws(t, n_boot, seed))
    for y in ("share", "median"):
        bs = [spearmanr(b["size"], b[y]).statistic for b in draws]
        out |= {f"rho_{y}": spearmanr(t["size"], t[y]).statistic, f"rho_{y}_lo": np.nanpercentile(bs, 2.5),
                f"rho_{y}_hi": np.nanpercentile(bs, 97.5)}
    return out


def size_contrast(pairs: pd.DataFrame, rule: str, cut: int, n_boot: int, seed: int = 0) -> dict:
    """Targets whose median over models is worse than none (above 0), below and from ``cut``
    spectra on, and the steady trend of that failure over the size groups. ``pairs`` has ``n_lo``
    (lower bound of the size group) and ``group`` (its order). The cut is chosen after seeing the
    figure, so the interval is optimistic."""
    t = pairs.groupby(["dataset", "key"]).agg(median=(rule, "median"), n_lo=("n_lo", "first"), group=("group", "first")).reset_index()
    t["failed"] = t["median"] > 0
    t["large"] = t.n_lo >= cut
    diff = lambda x: 100 * (x.loc[~x.large, "failed"].mean() - x.loc[x.large, "failed"].mean())  # noqa: E731
    rho = lambda x: spearmanr(x.group, x.failed.astype(float)).statistic  # noqa: E731
    draws = [b for b in cluster_draws(t, n_boot, seed) if b.large.any() and (~b.large).any()]
    d, r = [diff(b) for b in draws], [rho(b) for b in draws]
    spread = t.groupby("n_lo")["median"].apply(lambda v: pct(v).quantile(0.75) - pct(v).quantile(0.25))
    return dict(rule=rule, cut=cut, failed_small=int(t.loc[~t.large, "failed"].sum()), n_small=int((~t.large).sum()),
                datasets_small=t.loc[~t.large, "dataset"].nunique(), failed_large=int(t.loc[t.large, "failed"].sum()),
                n_large=int(t.large.sum()), datasets_large=t.loc[t.large, "dataset"].nunique(), diff_pp=diff(t),
                diff_lo=np.nanpercentile(d, 2.5), diff_hi=np.nanpercentile(d, 97.5), rho_failed=rho(t),
                rho_lo=np.nanpercentile(r, 2.5), rho_hi=np.nanpercentile(r, 97.5),
                pair_share_small=100 * (pairs.loc[pairs.n_lo < cut, rule] > 0).mean(),
                pair_share_large=100 * (pairs.loc[pairs.n_lo >= cut, rule] > 0).mean(),
                iqr_by_group=";".join(f"{v:.1f}" for v in spread))


def load_cells(path: Path, models: list[str], pools: Path) -> pd.DataFrame:
    """Regression fold rows of ``models``, without the all-tied pools listed in ``pools``."""
    c = pd.read_csv(path, low_memory=False, usecols=["model", "recipe", "dataset", "key", "repeat", "fold",
                                                     "task_type", "score"])
    c = c[(c.task_type == "regression") & (c.repeat == 0) & c.model.isin(models)]
    return drop_degenerate(c, pools)


def response_cube(cells: pd.DataFrame, models: list[str], recipes: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(target, model, recipe) log RMSE ratios against none, fold means first; and each target's dataset."""
    t = cells.groupby(["dataset", "key", "model", "recipe"])["score"].mean().reset_index()
    t["y"] = np.log(t.score)
    cube, ds = [], []
    for (d, _), g in t.groupby(["dataset", "key"]):
        a = g.pivot(index="model", columns="recipe", values="y").reindex(index=models, columns=recipes).to_numpy()
        cube.append(a - a[:, [recipes.index("none")]])
        ds.append(d)
    return np.stack(cube), np.array(ds)


def none_cube(cells: pd.DataFrame, models: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(target, model) log RMSE under none, centred per target; and each target's dataset."""
    t = cells[cells.recipe == "none"].groupby(["dataset", "key", "model"])["score"].mean().reset_index()
    t["y"] = np.log(t.score)
    p = t.pivot(index=["dataset", "key"], columns="model", values="y").reindex(columns=models)
    return p.sub(p.mean(axis=1), axis=0).to_numpy(), p.index.get_level_values("dataset").to_numpy()


def carry_stats(tiny: np.ndarray, main: np.ndarray, keep: list[int]) -> dict:
    """Agreement of two (target, model, recipe) cubes; ``keep`` indexes the recipes other than none."""
    a, b = np.nanmedian(tiny, axis=0)[:, keep], np.nanmedian(main, axis=0)[:, keep]
    per_model = [spearmanr(x, y).statistic for x, y in zip(a, b)]
    return dict(response_rho=spearmanr(a.mean(1), b.mean(1)).statistic, profile_rho=float(np.nanmedian(per_model)))


def resample(cube: np.ndarray, ds: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    names = np.unique(ds)
    return np.concatenate([cube[ds == d] for d in rng.choice(names, len(names))])


def variance_rows(cells: pd.DataFrame, flags: pd.DataFrame, scope: str, n_boot: int) -> list[dict]:
    dec = variance_decomposition(cells, flags)
    rows = []
    for sub in ("all", "without_collapsed", "all_but_svm"):
        g = dec[dec.subset == sub]
        row = dict(scope=scope, subset=sub, n_targets=len(g), n_datasets=g.dataset.nunique(),
                   noise_share_interaction=g.noise_share_interaction.median(),
                   share_targets_interaction_p05=(g.p_interaction < 0.05).mean())
        draws = list(cluster_draws(g, n_boot, 0))
        # medians over targets (the paper's summary)
        for c in ("share_model", "share_recipe", "share_interaction"):
            bs = [b[c].median() for b in draws]
            row |= {c: g[c].median(), f"{c}_lo": np.percentile(bs, 2.5), f"{c}_hi": np.percentile(bs, 97.5)}
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s1 = REPO_ROOT / "results/main_grid"
    s9 = REPO_ROOT / "results/small_data/analysis"
    ap.add_argument("--study1-dir", type=Path, default=s1)
    ap.add_argument("--study9-dir", type=Path, default=s9)
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results/small_data/mechanism_check")
    ap.add_argument("--merged", action="store_true",
                    help="--study1-dir holds the small-data targets (analyze_study1_native_effects --small-data-merged): "
                         "they are its group below 50 spectra, 'main grid' its targets from 50 on; "
                         "--study9-dir only supplies PLS's per-task CV choice for tfm_gap.csv")
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    n = args.bootstrap

    main_pairs = pd.read_csv(args.study1_dir / "native_effects/selection_by_size_pairs.csv")
    if args.merged:
        assert (main_pairs.n_lo == 0).any(), "no group below 50 spectra: not a merged analysis"
        tiny_pairs, main_pairs = main_pairs[main_pairs.n_lo == 0], main_pairs[main_pairs.n_lo > 0]
        # sample series as the small-data unit (acid titrations, fuel)
        tiny_pairs = tiny_pairs.assign(dataset=to_unit(tiny_pairs["dataset"]))
    else:
        tiny_pairs = pd.read_csv(args.study1_dir / "native_effects/tiny_selection_pairs.csv").assign(n_lo=0)
    models = sorted(main_pairs.model.unique())
    assert sorted(tiny_pairs.model.unique()) == models and "GBM" not in models, models
    print(f"{len(models)} models; {tiny_pairs.key.nunique()} tiny and {main_pairs.key.nunique()} main targets", flush=True)

    rows = []
    for label, p in [("<50", tiny_pairs), *[(f">={b}", g) for b, g in main_pairs.groupby("n_lo")], ("main grid", main_pairs)]:
        rows += [dict(group=label, ref=ref, **paired_gap(p, "nested", ref, n)) for ref in ("global", "family")]
    gaps = pd.DataFrame(rows)
    gaps.to_csv(args.out_dir / "paired_gaps.csv", index=False)
    print(gaps.round(2).to_string(index=False), flush=True)

    # Pooled over both suites, a sample series that is one unit on the small-data side (the fuel
    # instruments) is one unit on the benchmark side too, so the same samples share a cluster.
    m = series_map()
    shared = set(tiny_pairs.dataset) & set(m.values())
    main_units = main_pairs.dataset.map(lambda d: m[d] if m.get(d) in shared else d)
    both = pd.concat([tiny_pairs, main_pairs.assign(dataset=main_units)], ignore_index=True)
    both["group"] = both.n_lo.map(GROUP_ORDER)
    rows = [dict(scope="five groups", **size_trend(both, r, "group", n)) for r in RULES]
    rows += [dict(scope="main grid, log n", **size_trend(main_pairs.assign(ln=np.log(main_pairs.n_spectra)), r, "ln", n))
             for r in RULES]
    trend = pd.DataFrame(rows)
    trend.to_csv(args.out_dir / "size_trend.csv", index=False)
    print(trend.round(2).to_string(index=False), flush=True)

    contrast = pd.DataFrame([size_contrast(both, r, 100, n) for r in RULES]
                            + [dict(size_contrast(both[both.n_lo != 50], r, 100, n), rule=f"{r} without 50-100") for r in RULES])
    contrast.to_csv(args.out_dir / "size_contrast.csv", index=False)
    print(contrast.round(2).to_string(index=False), flush=True)

    small_rules = [r for r in ("snv", "global", "family", "transferred", "nested") if r in tiny_pairs]  # merged: no snv, transferred
    tails = pd.DataFrame(tail_rows(tiny_pairs, "small data", small_rules, n)
                         + tail_rows(main_pairs, "main grid", ["global", "family", "nested"], n))
    tails.to_csv(args.out_dir / "tail_shares.csv", index=False)
    print(tails.round(1).to_string(index=False), flush=True)

    grid = load_cells(args.study1_dir / "fold_scores.csv.gz", models, args.study1_dir / "analysis/degenerate_pools.csv")
    grid_flags = pd.read_csv(args.study1_dir / "analysis/collapse_flags.csv")
    if args.merged:
        small_keys = set(tiny_pairs.key)
        tiny, grid = grid[grid.key.isin(small_keys)], grid[~grid.key.isin(small_keys)]
        tiny_flags = grid_flags
    else:
        tiny = load_cells(args.study9_dir / "cell_scores.csv.gz", models, args.study9_dir / "degenerate_pools.csv")
        tiny_flags = pd.read_csv(args.study9_dir / "collapse_flags.csv")
    tiny = tiny.assign(dataset=to_unit(tiny["dataset"]))   # sample series as the unit (sample_series.py)
    print("variance shares ...", flush=True)
    var = pd.DataFrame(variance_rows(tiny, tiny_flags, "tiny", n)
                       + variance_rows(grid, grid_flags, "main grid", n))
    var.to_csv(args.out_dir / "variance_shares.csv", index=False)
    print(var.round(3).to_string(index=False), flush=True)

    recipes = sorted(set(tiny.recipe) & set(grid.recipe))
    keep = [i for i, r in enumerate(recipes) if r != "none"]
    ct, dt = response_cube(tiny, models, recipes)
    cm, dm = response_cube(grid, models, recipes)
    a, b = np.nanmedian(ct, axis=0), np.nanmedian(cm, axis=0)
    resp = pd.DataFrame({"model": models, "tiny_pct": pct(a[:, keep].mean(1)), "main_pct": pct(b[:, keep].mean(1)),
                         "tiny_best": [recipes[i] for i in a.argmin(1)], "main_best": [recipes[i] for i in b.argmin(1)],
                         "profile_rho": [spearmanr(x, y).statistic for x, y in zip(a[:, keep], b[:, keep])]})
    resp.to_csv(args.out_dir / "model_response.csv", index=False)
    print(resp.round(2).to_string(index=False), flush=True)

    nt, nd = none_cube(tiny, models)
    nm, nmd = none_cube(grid, models)
    order = lambda x, y: spearmanr(np.nanmean(x, 0), np.nanmean(y, 0)).statistic  # noqa: E731
    point = carry_stats(ct, cm, keep) | dict(model_order_rho=order(nt, nm))
    rng = np.random.default_rng(0)
    draws = []
    for i in range(n):
        draws.append(carry_stats(resample(ct, dt, rng), resample(cm, dm, rng), keep)
                     | dict(model_order_rho=order(resample(nt, nd, rng), resample(nm, nmd, rng))))
        if (i + 1) % 500 == 0:
            print(f"carry-over bootstrap {i + 1}/{n}", flush=True)
    d = pd.DataFrame(draws)
    carry = pd.DataFrame([dict(stat=k, rho=v, lo=d[k].quantile(0.025), hi=d[k].quantile(0.975)) for k, v in point.items()])
    carry.to_csv(args.out_dir / "carry_over.csv", index=False)
    print(carry.round(2).to_string(index=False))

    fams = json.loads((REPO_ROOT / "configs/dataset_specific_ablation/manifest.json").read_text())["families"]
    # every input above is labelled by sample series (to_unit), so the acid titrations are one series id
    acids = set(to_unit(pd.Series(fams["acid_titrations"]["datasets"])))
    comp = pd.DataFrame(composition_rows(tiny_pairs, ct, dt, recipes, acids))
    comp.to_csv(args.out_dir / "composition.csv", index=False)
    print(comp[comp.kind == "rule"].round(1).to_string(index=False), flush=True)
    gap = pd.DataFrame(tfm_gap_rows(pd.read_csv(args.study9_dir / "per_dataset_selection_nested.csv"), acids, n))
    gap.to_csv(args.out_dir / "tfm_gap.csv", index=False)
    print(gap.round(1).to_string(index=False), flush=True)
    print(f"-> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
