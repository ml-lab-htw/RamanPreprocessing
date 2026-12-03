#!/usr/bin/env python
"""Sugar acquisition-time contrast, Sugar spectral range and MSC fitting region with all 14 regression
models (ESI Spectral quality and Spectral regions).

The dataset-family analysis (``analyze_study5_kfold.py``) ran these three checks on the 8 CPU regression models. Here the
reference arms come from the main grid (``cells_GSB_pool``, all models, 26 recipes): both Sugar
acquisitions and the ``none``/``msc``/``bc_sg_msc`` cells of ``bioprocess_substrates``. The restricted
configs are the benchmark recipes plus the crop (Sugar, 400-1800 cm-1) or the MSC fitting range (Lange,
1500-2000 cm-1). Restricted arms: the CPU models from Study 5's ``cell_scores.csv``, the GPU models from
their own fits (``--gpu-scores``, default the published ``fold_scores_gpu_regions.csv.gz``). With ``--gpu-scores`` and no file the
region tables cover the CPU models only (the contrast always covers all models).

Measures as in Study 5, on the native scale nat = -log RMSE (cells = mean RMSE over the 3 folds):
  contrast  (benefit of the recipe over none at low SNR) - (the same at high SNR), positive = the
            recipe helps more on the noisier acquisition; summarised in log RMSE ratio as in the ESI
  region    nat(restricted) - nat(full range), positive = the restriction is better; reported as
            % change in RMSE of the restricted against the full input, 100 (exp(-x) - 1)
  Lange     the same with the restricted against the full-spectrum MSC fit (and both against none);
            per target the median over models, with a two-sided sign test over the targets
Ties: differences within a relative RMSE difference of 1e-6 count as zero, as Study 5's tie snapping.
``prep_ensemble`` is left out of the spectral-range check: RamanBench runs each ensemble block with only
its own steps enabled, so the crop is never applied and the restricted arm equals the full input (Study 5
counted these 32 cells per acquisition as ties). The Study 5 reproduction check includes it.
The CPU-only subset must reproduce the quoted Study 5 numbers (asserted, small tolerance: Study 5's own
global and full-MSC arms are separate fits of the same configs, check 4 of that analysis).

Outputs in ``--out-dir``: contrast_cells.csv, region_cells.csv, lange_cells.csv and the summaries
sugar_snr_contrast.csv, sugar_region.csv, lange_msc_region.csv (rows per subset ``cpu``/``all`` and level
``ALL``/model family/model).

    python scripts/analyze_region_checks_all_models.py \\
        --gpu-scores results/region_and_family_checks/fold_scores_gpu_regions.csv.gz \\
        --gpu-replace results/region_and_family_checks/fold_scores_gpu_pooling_refit.csv.gz
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_microgel_fp_kfold import framework_to_model  # noqa: E402

CPU = ["PLS", "PCR", "RIDGE", "KNN", "SVM", "RF", "GBM", "XGB"]
GPU = ["DEEPCNN", "REZERONET", "TABPFN-V3.5", "KUMO-TABULAR", "TABICLV2", "RAMANPFN"]
SUGAR = {"high_snr": "sugar_mixtures_high_snr", "low_snr": "sugar_mixtures_low_snr"}
LANGE = "bioprocess_substrates"
LANGE_RESTRICTED = {"lange_msc_1500_2000": "msc", "lange_bc_sg_msc_1500_2000": "bc_sg_msc"}
N_FOLDS, N_RECIPES = 3, 26
TOL_MEDIAN, TOL_SHARE = 0.005, 0.03
TIE_RTOL = 1e-6
NO_CROP = "prep_ensemble"  # ensemble blocks run without the crop (see docstring)


def study5_reference(study5_dir: Path) -> dict:
    """The dataset-family analysis's CPU-only numbers (its ALL rows) that the CPU subset here must reproduce."""
    c = pd.read_csv(study5_dir / "sugar_snr_contrast.csv").set_index("recipe").loc["ALL"]
    r = pd.read_csv(study5_dir / "sugar_region_effect.csv")
    r = r[r["level"].eq("ALL")].set_index("snr_arm")
    l = pd.read_csv(study5_dir / "lange_msc_region.csv").set_index("contrast")
    return {"contrast": (float(c.median_delta_low_minus_high), float(c.share_cells_delta_pos), int(c.n_cells)),
            "region": {arm: (float(r.loc[arm, "median_region_benefit"]), float(r.loc[arm, "share_cells_crop_better"]),
                             int(r.loc[arm, "n_cells"])) for arm in ("high_snr", "low_snr")},
            "lange": {ctx: (float(l.loc[f"{ctx}_1500_2000_vs_full", "median_delta"]),
                            int(l.loc[f"{ctx}_1500_2000_vs_full", "targets_pos_median"])) for ctx in ("msc", "bc_sg_msc")}}


def pct(x):
    """% change in RMSE from a native difference x = -log(RMSE ratio)."""
    return 100.0 * (np.exp(-np.asarray(x, dtype=float)) - 1.0)


def snap(x: pd.Series) -> pd.Series:
    """Native differences whose RMSE ratio is within TIE_RTOL of 1 are ties (0)."""
    return x.where((np.exp(-x) - 1.0).abs() > TIE_RTOL, 0.0)


def sign_p(values: pd.Series) -> float:
    nz = values[values.ne(0)]
    return float(binomtest(int((nz > 0).sum()), len(nz), 0.5).pvalue)


def mean_cells(folds: pd.DataFrame, by: list[str], what: str) -> pd.DataFrame:
    n = folds.groupby(by)["fold"].nunique()
    assert n.eq(N_FOLDS).all(), f"{what}: cells without {N_FOLDS} folds: {n[n.ne(N_FOLDS)].head()}"
    assert not folds.duplicated(by + ["fold"]).any(), f"{what}: duplicate fold rows"
    c = folds.groupby(by, as_index=False)["score"].mean()
    c["nat"] = -np.log(c["score"])
    return c


def load_main(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path, low_memory=False, usecols=["model", "recipe", "key", "repeat", "fold", "score"])
    d = d[d["repeat"].eq(0) & d["key"].str.match(rf"^({'|'.join(SUGAR.values())}|{LANGE})__")]
    c = mean_cells(d, ["model", "recipe", "key"], "main grid")
    n = c.groupby("key").agg(models=("model", "nunique"), recipes=("recipe", "nunique"))
    assert n["models"].eq(len(CPU + GPU)).all() and n["recipes"].eq(N_RECIPES).all() and len(n) == 16, n
    return c


def load_gpu(paths: list[Path], fw_map: dict[str, str], replace: list[Path]) -> pd.DataFrame:
    """``replace``: refits whose fold rows replace the same (framework, recipe, key, repeat, fold) rows of
    ``paths`` (the Sugar high-SNR pooling fits, first fitted without the pooling step and refitted with it);
    every replacement must hit an existing row."""
    d = pd.concat([pd.read_csv(p, low_memory=False) for p in paths], ignore_index=True)
    fit = ["framework", "recipe", "key", "repeat", "fold"]
    if replace:
        r = pd.concat([pd.read_csv(p, low_memory=False) for p in replace], ignore_index=True)
        hit = d.set_index(fit).index.isin(r.set_index(fit).index)
        assert hit.sum() == len(r), f"{len(r)} replacement rows, {hit.sum()} matched"
        d = pd.concat([d[~hit], r[d.columns.intersection(r.columns)]], ignore_index=True)
        print(f"GPU fits: {len(r)} rows replaced by refits", flush=True)
    assert not d.duplicated(fit).any(), "a fit appears twice in the GPU scores"
    assert d["err"].isna().all(), d.loc[d["err"].notna(), ["framework", "recipe", "key", "fold", "err"]]
    d = d[d["repeat"].eq(0)].assign(model=lambda x: x["framework"].map(fw_map)).rename(columns={"recipe": "variant"})
    assert d["model"].notna().all() and set(d["model"]) == set(GPU), set(d["model"])
    return mean_cells(d, ["model", "variant", "key"], "GPU fits")


def summarise(d: pd.DataFrame, col: str, groups: list[str]) -> pd.DataFrame:
    rows = []
    for level, by in [("ALL", None), ("model_family", "model_family"), ("model", "model")]:
        for name, sub in ([("ALL", d)] if by is None else d.groupby(by)):
            for g, s in (sub.groupby(groups) if groups else [((), sub)]):
                g = g if isinstance(g, tuple) else (g,)
                rows.append({**dict(zip(groups, g)), "level": level, "name": name,
                             "median": s[col].median(), "median_pct_rmse": float(pct(s[col].median())),
                             "share_pos": float((s[col] > 0).mean()), "n_cells": len(s)})
    return pd.DataFrame(rows)


def check(label: str, got: tuple, want: tuple) -> None:
    print(f"  {label}: CPU-only {got} vs Study 5 {want}", flush=True)
    assert abs(got[0] - want[0]) <= TOL_MEDIAN, (label, got, want)
    if len(want) == 3:
        assert abs(got[1] - want[1]) <= TOL_SHARE and got[2] == want[2], (label, got, want)
    else:
        assert got[1] == want[1], (label, got, want)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--main-cells", type=Path,
                    default=ROOT / "results/main_grid/fold_scores.csv.gz")
    ap.add_argument("--study5-cells", type=Path,
                    default=ROOT / "results/region_and_family_checks/analysis/cell_scores.csv.gz")
    ap.add_argument("--gpu-scores", type=Path, nargs="*",
                    default=[ROOT / "results/region_and_family_checks/fold_scores_gpu_regions.csv.gz"])
    ap.add_argument("--gpu-replace", type=Path, nargs="*",
                    default=[ROOT / "results/region_and_family_checks/fold_scores_gpu_pooling_refit.csv.gz"],
                    help="refit fold scores that replace the same fits in --gpu-scores")
    ap.add_argument("--model-metadata", type=Path, default=ROOT / "configs/models/model_metadata.json")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results/region_and_family_checks/all_models")
    a = ap.parse_args()
    STUDY5 = study5_reference(Path(a.study5_cells).parent)
    family = {m: v["family"] for m, v in json.loads(a.model_metadata.read_text()).items()}
    a.out_dir.mkdir(parents=True, exist_ok=True)

    main_c = load_main(a.main_cells)
    main_c["dataset"] = main_c["key"].str.split("__").str[0]
    print(f"main grid: {len(main_c)} cells on {main_c.key.nunique()} targets", flush=True)

    # 1. Sugar contrast (main grid only, all models)
    s = main_c[main_c["dataset"].isin(SUGAR.values())].copy()
    s["target_idx"] = s["key"].str.split("__").str[1]
    none = s[s.recipe.eq("none")][["model", "key", "nat"]].rename(columns={"nat": "nat_none"})
    b = s[s.recipe.ne("none")].merge(none, on=["model", "key"], validate="many_to_one")
    b["benefit"] = snap(b["nat"] - b["nat_none"])
    con = b.pivot_table(index=["model", "recipe", "target_idx"], columns="dataset", values="benefit").dropna()
    con["delta_low_minus_high"] = snap(con[SUGAR["low_snr"]] - con[SUGAR["high_snr"]])
    con = con.reset_index()
    con["model_family"] = con["model"].map(family)
    con["subset"] = np.where(con["model"].isin(CPU), "cpu", "gpu")
    con.to_csv(a.out_dir / "contrast_cells.csv", index=False)
    con_sum = pd.concat([summarise(con[con.subset.eq("cpu")], "delta_low_minus_high", []).assign(subset="cpu"),
                         summarise(con, "delta_low_minus_high", []).assign(subset="all")])
    con_sum.to_csv(a.out_dir / "sugar_snr_contrast.csv", index=False)
    print("Sugar contrast:", flush=True)
    r = con_sum[(con_sum.subset == "cpu") & (con_sum.level == "ALL")].iloc[0]
    check("contrast", (r["median"], r.share_pos, r.n_cells), STUDY5["contrast"])

    # restricted arms: CPU models from Study 5, GPU models from their own fits
    s5 = pd.read_csv(a.study5_cells, low_memory=False)
    s5 = s5[s5["model"].isin(CPU) & (s5["variant"].str.startswith("sugar_400_1800__")
                                       | s5["variant"].isin(LANGE_RESTRICTED))]
    s5 = s5[["model", "variant", "key", "raw_score"]].rename(columns={"raw_score": "score"})
    s5["nat"] = -np.log(s5["score"])
    parts = [s5.assign(source="study5")]
    if a.gpu_scores:
        parts.append(load_gpu(a.gpu_scores, framework_to_model(a.main_cells), a.gpu_replace).assign(source="gpu_fits"))
    restr = pd.concat(parts, ignore_index=True)
    models = CPU + (GPU if a.gpu_scores else [])
    subsets = [("cpu", CPU)] + ([("all", models)] if a.gpu_scores else [])
    print(f"restricted arms: {len(restr)} cells, models {sorted(restr.model.unique())}", flush=True)

    # 2. Sugar spectral range
    sr = restr[restr["variant"].str.startswith("sugar_400_1800__")].copy()
    sr["recipe"] = sr["variant"].str.split("__").str[1]
    reg = sr.merge(main_c[["model", "recipe", "key", "nat", "dataset"]], on=["model", "recipe", "key"],
                   suffixes=("_restricted", "_global"), validate="one_to_one")
    assert len(reg) == len(sr) == len(CPU) * N_RECIPES * 8 + len(models[len(CPU):]) * (N_RECIPES - 1) * 8, len(reg)
    reg["region_benefit"] = snap(reg["nat_restricted"] - reg["nat_global"])
    reg["snr_arm"] = reg["dataset"].map({v: k for k, v in SUGAR.items()})
    reg["model_family"] = reg["model"].map(family)
    print("Sugar spectral range:", flush=True)
    cpu26 = summarise(reg[reg.model.isin(CPU)], "region_benefit", ["snr_arm"])
    for arm in SUGAR:
        r = cpu26[(cpu26.level == "ALL") & (cpu26.snr_arm == arm)].iloc[0]
        check(f"region {arm}, 26 recipes", (r["median"], r.share_pos, r.n_cells), STUDY5["region"][arm])
    noc = reg[reg.recipe.eq(NO_CROP)]
    print(f"  {NO_CROP}: restricted equals full input in {noc.region_benefit.eq(0).mean():.0%} of its "
          f"{len(noc)} cells (the rest within fit noise, median |diff| {noc.region_benefit.abs().median():.1e}); left out",
          flush=True)
    reg = reg[reg.recipe.ne(NO_CROP)]
    reg.to_csv(a.out_dir / "region_cells.csv", index=False)
    reg_sum = pd.concat([summarise(reg[reg.model.isin(m)], "region_benefit", ["snr_arm"]).assign(subset=n)
                         for n, m in subsets])
    reg_sum.to_csv(a.out_dir / "sugar_region.csv", index=False)

    # 3. MSC fitting region on bioprocess_substrates
    lr = restr[restr["variant"].isin(LANGE_RESTRICTED)].copy()
    lr["recipe"] = lr["variant"].map(LANGE_RESTRICTED)
    lm = main_c[main_c["dataset"].eq(LANGE)]
    lan = (lr.merge(lm[["model", "recipe", "key", "nat"]], on=["model", "recipe", "key"],
                    suffixes=("_restricted", "_full"), validate="one_to_one")
             .merge(lm[lm.recipe.eq("none")][["model", "key", "nat"]].rename(columns={"nat": "nat_none"}),
                    on=["model", "key"], validate="many_to_one"))
    assert len(lan) == len(models) * 2 * 8, len(lan)
    lan["delta_vs_full"] = snap(lan["nat_restricted"] - lan["nat_full"])
    lan["delta_restricted_vs_none"] = snap(lan["nat_restricted"] - lan["nat_none"])
    lan["delta_full_vs_none"] = snap(lan["nat_full"] - lan["nat_none"])
    lan["model_family"] = lan["model"].map(family)
    lan.to_csv(a.out_dir / "lange_cells.csv", index=False)
    rows = []
    for n, m in subsets:
        for (ctx, col), sub in ((k, lan[lan.model.isin(m) & lan.recipe.eq(k[0])])
                                for k in [(c, d) for c in LANGE_RESTRICTED.values()
                                          for d in ("delta_vs_full", "delta_restricted_vs_none", "delta_full_vs_none")]):
            per_target = sub.groupby("key")[col].median()
            fam = sub.groupby("model_family")[col].median()
            rows.append({"subset": n, "context": ctx, "contrast": col, "median": sub[col].median(),
                         "median_pct_rmse": float(pct(sub[col].median())), "share_pos": float((sub[col] > 0).mean()),
                         "n_cells": len(sub), "targets_pos_median": int((per_target > 0).sum()),
                         "n_targets": len(per_target), "sign_test_p_targets_median": sign_p(per_target),
                         **{f"median_pct_{f}": float(pct(v)) for f, v in fam.items()}})
    lan_sum = pd.DataFrame(rows)
    lan_sum.to_csv(a.out_dir / "lange_msc_region.csv", index=False)
    print("MSC fitting region:", flush=True)
    for ctx in LANGE_RESTRICTED.values():
        r = lan_sum[(lan_sum.subset == "cpu") & (lan_sum.context == ctx) & (lan_sum.contrast == "delta_vs_full")].iloc[0]
        check(f"MSC region {ctx}", (r["median"], r.targets_pos_median), STUDY5["lange"][ctx])

    # summary
    last = subsets[-1][0]
    c = con_sum[(con_sum.subset == "all") & (con_sum.level == "ALL")].iloc[0]
    print(f"Contrast, all {con.model.nunique()} models: median {c['median']:+.4f} log ratio, positive in "
          f"{c.share_pos:.0%} of {c.n_cells} configurations", flush=True)
    for arm in SUGAR:
        r = reg_sum[(reg_sum.subset == last) & (reg_sum.level == "ALL") & (reg_sum.snr_arm == arm)].iloc[0]
        print(f"Range {arm} ({last}): median {r.median_pct_rmse:+.1f}% RMSE, restriction better in "
              f"{r.share_pos:.0%} of {r.n_cells}", flush=True)
    for ctx in LANGE_RESTRICTED.values():
        r = lan_sum[(lan_sum.subset == last) & (lan_sum.context == ctx) & (lan_sum.contrast == "delta_vs_full")].iloc[0]
        print(f"MSC region {ctx} ({last}): median {r.median_pct_rmse:+.1f}% RMSE, worse on "
              f"{r.n_targets - r.targets_pos_median} of {r.n_targets} targets (p = {r.sign_test_p_targets_median:.3f})",
              flush=True)
    print(f"-> {a.out_dir}", flush=True)


if __name__ == "__main__":
    main()
