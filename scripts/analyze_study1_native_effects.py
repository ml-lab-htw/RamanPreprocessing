#!/usr/bin/env python3
r"""Main-grid effects in native units, recipe-selection rules, model-vs-recipe structure and
statistical robustness, from one ``analyze_prep_effects_kfold.py`` output directory.

Companion to the normalised-score analysis (which stays the headline metric): everything here is
computed from the same ``cell_scores.csv`` (repeat 0, three folds) and the same fixed-best recipes
(``oracle_vs_used.csv``), so the two views describe the same configurations.

Effects are per (model, target) pair. Regression: log RMSE ratio recipe / ``none``, reported as
the relative change ``exp(.) - 1`` in % (negative = better). Classification (binary and
multiclass, one stratum): difference in balanced accuracy, reported in
percentage points (positive = better); the ``*_pct`` columns of the classification rows are
therefore pp. Summaries:

  median     median over (model, target) pairs
  dsw        weighted mean with a dataset-cluster bootstrap 95% interval (``--n-bootstrap``
             resamples). ``--weighting target`` (default, the paper's unit): pairs -> target
             mean -> mean over targets; the bootstrap resamples datasets with all their targets.
             ``--weighting dataset``: target means -> dataset mean -> mean over datasets.
             The recipe a transferred or fixed in-sample rule picks follows the same weighting.

Outputs (``--out-dir``, default ``results/main_grid/native_effects``):

  recipe_effects.csv         per stratum x recipe: median [CI] and 25th-75th percentile
                             (pair_iqr_*) over pairs, median [CI] over targets
                             (target_median_*), >=5% better/worse shares, dsw [CI],
                             training-time multiplier vs none
  family_recipe_effects.csv  per stratum x family x recipe: dsw [CI] and median [CI] (effect map)
  model_gains.csv            per stratum x model: SNV, fixed-best (in-sample), per-task (cross-
                             fitted), transferred (leave-one-dataset-out), oracle and, with
                             ``--pred-metrics``, nested per-task effects
  selection_rules.csv        per stratum x rule: median, share worse than none, dsw [CI]
  selection_pairs_<s>.csv    per (model, target) values of every rule
  snv_vs_alternatives.csv    plain SNV against other leading recipes, paired
  variance_decomposition.csv per target: shares of model / recipe / model x recipe, F-tests
  variance_summary.csv       per stratum and model subset: mean and dataset-weighted shares
  model_gap.csv              per stratum x model: median error above each target's best config
  strata.csv                 SNV and per-task effects by provider preprocessing, domain, SERS
  noise_budget.csv           fold noise vs between-dataset spread; jackknife sign flips
  many_to_one.csv            Nemenyi / Bonferroni-Dunn / Holm-Wilcoxon against none per blocking
  subsample_sensitivity.csv  classification with and without the 30k-subsampled targets
  tiny_selection.csv         per-task selection on the tiny datasets vs main grid, regression
                             (nested rule too with ``--study9-val`` and ``--pred-metrics``)
  gbm_without_tied.csv       LightGBM regression with and without its all-tied targets
  selection_by_size_pairs.csv  per (model, target) values and size bin, Fig. 5's models, regression
  tiny_selection_pairs.csv   per (model, target) values of every rule on the tiny datasets (Fig. 5)
  selection_by_target_size.csv  selection rules on the main grid by labelled spectra per target,
                             all models and the tiny-dataset models (needs ``--pred-metrics``)
  recipe_effects_by_unit.csv mean effect per recipe with pairs, targets or datasets weighted
                             equally (bootstrap over that unit)
  nested_selection.csv       per-task selection by the inner (bagged out-of-fold) validation
  rules_vs_family.csv        every rule paired against the family recipe on the same pairs
                             score, scored on the outer test fold, against the cross-fitted pick
                             (needs ``--pred-metrics``)
  calibration_check.csv      classification recipe effects in raw log loss, temperature-scaled log
                             loss and balanced accuracy (needs ``--pred-metrics``)
  subject_split.csv          the six subject-structured targets: best score with per-spectrum
                             (``--per-spectrum-cells``) and subject-grouped folds, and the inner
                             bagged validation score against the outer test score
                             (``--grouped-fold-scores``)

    python scripts/analyze_study1_native_effects.py \
        --analysis-dir results/main_grid/analysis --cells results/main_grid/fold_scores.csv.gz
"""

from __future__ import annotations

import argparse
import json
import zlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from recipe_rule import median_rule, nested_pick  # noqa: E402
from analyze_prep_effects_kfold import drop_degenerate  # noqa: E402
from sample_series import to_unit  # noqa: E402

FAMILY = {
    "PLS": "Chemometric", "PCR": "Chemometric", "RIDGE": "Chemometric", "KNN": "Chemometric",
    "PCALDA": "Chemometric", "SVM": "Kernel methods", "RF": "Tree ensembles", "GBM": "Tree ensembles",
    "XGB": "Tree ensembles", "DEEPCNN": "Deep learning", "REZERONET": "Deep learning",
    "TABPFN-V3.5": "Tabular foundation", "TABICLV2": "Tabular foundation",
    "KUMO-TABULAR": "Tabular foundation", "RAMANPFN": "Tabular foundation",
}
FOUNDATION = ["TABPFN-V3.5", "TABICLV2", "KUMO-TABULAR", "RAMANPFN"]
STRATA = ("regression", "classification")
LOWER_BETTER = {"rmse": True, "log_loss": True, "roc_auc": False, "balanced_accuracy": False}
# Targets whose largest classes were subsampled to 30k spectra (paper Sec. 2), so test folds
# are not uniform across models.
SUBSAMPLED = ("mlrod", "wheat_lines", "bacteria_identification")
SUBJECT_DATASETS = ("alzheimer", "parkinson", "covid19_salvia", "comfile_stroke",
                    "serum_alzheimer_disease", "serum_prostate_cancer")
SNV_ALTERNATIVES = ("msc", "emsc", "bc_sg_snv", "wavelet_bc_snv", "sg_rubberband_snv", "gcu_lvse",
                    "crr_snv", "lvse")
LOG_5PCT = np.log(1.05)
# Internal effect scale, negative = better in both strata: regression log RMSE, classification
# minus balanced accuracy. ``pct`` converts to the reported unit: % change in RMSE (negative =
# better), or the change in balanced accuracy in percentage points (positive = better).
MEANINGFUL = {"regression": LOG_5PCT, "classification": 0.02}  # 5% RMSE, 2 pp balanced accuracy


def tr(x, task: str):
    """Score -> internal effect scale (negative = better)."""
    return np.log(x) if task == "regression" else -x


def pct(v, task: str = "regression"):
    v = np.asarray(v, dtype=float) if np.ndim(v) else float(v)
    return 100.0 * (np.exp(v) - 1.0) if task == "regression" else -100.0 * v


def _conv_ci(m, lo, hi, task):
    """Convert a mean and its interval; the classification flip swaps the bounds."""
    a, b, c = pct(m, task), pct(lo, task), pct(hi, task)
    return (a, b, c) if task == "regression" else (a, c, b)


WEIGHTING = "target"  # set from --weighting in main()


def _target_means(df, col: str) -> pd.Series:
    """Mean of ``col`` per (dataset, key): one value per target."""
    return df.groupby(["dataset", "key"])[col].mean().dropna()


def unit_mean(E: pd.DataFrame) -> pd.Series:
    """Per-recipe mean of an effect matrix indexed by (..., dataset, key), under ``WEIGHTING``."""
    T = E.groupby(level=["dataset", "key"]).mean()
    return T.mean() if WEIGHTING == "target" else T.groupby(level="dataset").mean().mean()


class Boot:
    """Cluster bootstrap over datasets or, with ``unit_of`` (dataset -> unit, e.g.
    ``study10_meta_learning._family``; ``--cluster family``), over dataset
    families. Each call draws from a generator seeded by ``seed`` and a hash of the values it
    resamples, so an interval does not depend on which other intervals were computed before it
    (dropping or adding a stratum or rule leaves every other interval unchanged)."""

    def __init__(self, n: int, seed: int, unit_of=None):
        self.n, self.seed, self.unit_of = n, seed, unit_of

    def _unit(self, datasets):
        return datasets if self.unit_of is None else pd.Index(datasets).map(self.unit_of)

    def rng_for(self, *arrays: np.ndarray) -> np.random.Generator:
        h = zlib.crc32(b"".join(np.ascontiguousarray(a, dtype=float).tobytes() for a in arrays))
        return np.random.default_rng([self.seed, h])

    def dsw(self, df: pd.DataFrame, col: str) -> tuple[float, float, float, int]:
        """Weighted mean of ``col`` (targets or datasets weighted equally, ``WEIGHTING``) with a
        dataset-cluster bootstrap 95% interval; returns (mean, lo, hi, n_datasets)."""
        tm = _target_means(df, col)
        if len(tm) == 0:
            return np.nan, np.nan, np.nan, 0
        g = tm.groupby(self._unit(tm.index.get_level_values("dataset")))
        s, c = g.sum().to_numpy(), g.size().to_numpy().astype(float)
        if WEIGHTING == "dataset":
            s, c = s / c, np.ones_like(c)
        idx = self.rng_for(s, c).integers(0, len(s), size=(self.n, len(s)))
        bs = s[idx].sum(axis=1) / c[idx].sum(axis=1)
        return float(s.sum() / c.sum()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(s)


    def median(self, df: pd.DataFrame, col: str) -> tuple[float, float]:
        """Dataset-cluster bootstrap 95% interval of the median of ``col`` over all rows (the
        (model, target) pairs): datasets are resampled with their pairs. Own generator stream
        (``rng_for`` on the values and a tag), so adding it left every ``dsw`` interval as it was."""
        d = df[["dataset", col]].dropna()
        if len(d) == 0:
            return np.nan, np.nan
        groups = [g[col].to_numpy() for _, g in d.groupby(self._unit(d["dataset"]).to_numpy())]
        rng = self.rng_for(d[col].to_numpy(), np.array([1.0]))
        idx = rng.integers(0, len(groups), size=(self.n, len(groups)))
        bs = np.array([np.median(np.concatenate([groups[i] for i in row])) for row in idx])
        return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def _row(boot: Boot, df: pd.DataFrame, col: str, prefix: str = "", task: str = "regression") -> dict:
    m, lo, hi, n = boot.dsw(df, col)
    x = df[col].dropna()
    m, lo, hi = _conv_ci(m, lo, hi, task)
    med, mlo, mhi = _conv_ci(x.median(), *boot.median(df, col), task)
    return {f"{prefix}median_pct": med, f"{prefix}median_lo_pct": mlo, f"{prefix}median_hi_pct": mhi,
            f"{prefix}dsw_pct": m,
            f"{prefix}dsw_lo_pct": lo, f"{prefix}dsw_hi_pct": hi,
            f"{prefix}share_worse_than_none": float((x > 0).mean()), f"{prefix}n_datasets": n,
            f"{prefix}n_pairs": int(len(x))}


def _target_row(boot: Boot, df: pd.DataFrame, col: str, task: str = "regression") -> dict:
    """Target-level summary of Fig. 5: per target the median over its models,
    then the median over targets with a dataset-cluster interval; the share of targets whose
    median is worse than ``none``."""
    t = df.groupby(["dataset", "key"])[col].median().dropna().reset_index()
    med, lo, hi = _conv_ci(t[col].median(), *boot.median(t, col), task)
    return {"target_median_pct": med, "target_median_lo_pct": lo, "target_median_hi_pct": hi,
            "target_share_worse_than_none": float((t[col] > 0).mean()), "n_targets": len(t)}


# ---------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------

def cells_file(analysis_dir: Path) -> Path:
    """The cell scores of an analysis: its ``cell_scores.csv``, or in the published tree the
    ``fold_scores.csv.gz`` next to the analysis folder."""
    local = analysis_dir / "cell_scores.csv"
    return local if local.is_file() else analysis_dir.parent / "fold_scores.csv.gz"


def load(analysis_dir: Path, cells_path: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    cells = pd.read_csv(cells_path or cells_file(analysis_dir), low_memory=False)
    cells = cells[cells["repeat"] == 0]
    cells = drop_degenerate(cells, analysis_dir / "degenerate_pools.csv")  # all-tied pools, as in the analysis
    cells["family"] = cells["model"].map(FAMILY)
    cfg = (cells.groupby(["task_type", "metric", "dataset", "key", "model", "recipe"], as_index=False)
           .agg(score=("score", "mean"), t_train=("time_train_s", "sum")))
    cfg["family"] = cfg["model"].map(FAMILY)
    ovu = pd.read_csv(analysis_dir / "oracle_vs_used.csv")
    fixed_best = {(r.task_type, r.model): r.fixed_best_recipe for r in ovu.itertuples()}
    meta = json.loads((REPO_ROOT / "configs/dataset_metadata.json").read_text())
    series = json.loads((REPO_ROOT / "configs/datasets/sample_series.json").read_text())
    sers = set(json.loads((REPO_ROOT / "configs/datasets/sers_study1.json").read_text())["datasets"])
    related = {d: name for name, members in series["series"].items() for d in members}
    info = {"meta": meta, "source_processed": set(series["source_processed"]), "sers": sers,
            "related": related}
    return cells, cfg, {"fixed_best": fixed_best, **info}


def effect_matrix(cfg: pd.DataFrame, task: str) -> pd.DataFrame:
    """(model, dataset, key) x recipe matrix of effects vs none on the internal scale (``tr``,
    negative = better)."""
    d = cfg[cfg["task_type"] == task]
    L = tr(d.pivot_table(index=["model", "dataset", "key"], columns="recipe", values="score"), task)
    return L.sub(L["none"], axis=0).drop(columns="none")


# ---------------------------------------------------------------------------------------------
# Selection rules
# ---------------------------------------------------------------------------------------------

def crossfit_selection(cells: pd.DataFrame, task: str) -> pd.DataFrame:
    """Per (model, target): recipe picked on two folds (mean log score), scored on the third,
    averaged over the three held-out folds; also the in-sample oracle. Internal scale vs none."""
    d = cells[cells["task_type"] == task]
    L = tr(d.pivot_table(index=["model", "dataset", "key", "fold"], columns="recipe", values="score"), task)
    rows = []
    for (m, ds, k), g in L.groupby(level=[0, 1, 2]):
        g = g.droplevel([0, 1, 2])
        if len(g) != 3 or g.isna().any().any():
            continue
        cand = g.drop(columns="none")
        held = []
        for f in g.index:
            pick = cand.drop(index=f).mean().idxmin()
            held.append(g.loc[f, pick] - g.loc[f, "none"])
        full = g.mean()
        # the oracle may pick ``none``, so it is never worse than ``none``
        rows.append({"model": m, "dataset": ds, "key": k, "per_task": float(np.mean(held)),
                     "oracle": float(min(0.0, (full.drop("none") - full["none"]).min()))})
    return pd.DataFrame(rows)


def _value(E: pd.DataFrame, idx, recipe: str) -> np.ndarray:
    """Effects of ``recipe`` on rows ``idx`` (0 for ``none``, which ``E`` has no column for)."""
    return np.zeros(len(idx)) if recipe == "none" else E.loc[idx, recipe].to_numpy()


def heldout_rule(E: pd.DataFrame, task: str, group: str = "model",
                 related: dict | None = None) -> tuple[pd.Series, pd.Series]:
    """A fixed recipe chosen by the median rule (``recipe_rule.median_rule``) on all other datasets
    and scored on the held-out one. ``group``: ``model`` (per-model recipe, was "transferred"),
    ``family`` (family recipe) or ``all`` (global recipe). With ``related``, datasets of the
    held-out dataset's related group are left out of the choice too. Returns (effect, recipe)."""
    keys = {"model": E.index.get_level_values("model"),
            "family": E.index.get_level_values("model").map(FAMILY),
            "all": pd.Index(["all"] * len(E))}[group]
    out, pick = pd.Series(index=E.index, dtype=float), pd.Series(index=E.index, dtype=object)
    for g in keys.unique():
        Eg = E[keys == g]
        datasets = Eg.index.get_level_values("dataset")
        for ds in datasets.unique():
            grp = related.get(ds, ds) if related is not None else ds
            keep = [x for x in datasets.unique()
                    if (related.get(x, x) if related is not None else x) != grp]
            r = median_rule(Eg[datasets.isin(keep)], task)
            idx = Eg.index[datasets == ds]
            out.loc[idx], pick.loc[idx] = _value(E, idx, r), r
    return out, pick


def transferred(E: pd.DataFrame, related: dict | None = None, task: str = "regression") -> pd.Series:
    """Per-model recipe (median rule) chosen on all other datasets, scored on the held-out one."""
    return heldout_rule(E, task, "model", related)[0]


# ---------------------------------------------------------------------------------------------
# Analyses
# ---------------------------------------------------------------------------------------------

def recipe_effects(cfg: pd.DataFrame, boot: Boot) -> pd.DataFrame:
    rows = []
    base_t = cfg[cfg["recipe"] == "none"].set_index(["task_type", "model", "key"])["t_train"]
    cfg = cfg.assign(t_ratio=cfg["t_train"].to_numpy()
                     / cfg.set_index(["task_type", "model", "key"]).index.map(base_t).to_numpy())
    for task in STRATA:
        E = effect_matrix(cfg, task)
        for r in E.columns:
            x = E[r].rename("eff").reset_index()
            # median over targets of the per-target mean over its models, dataset-cluster interval
            t = _target_means(x, "eff").reset_index()
            tmed, tlo, thi = _conv_ci(t["eff"].median(), *boot.median(t, "eff"), task)
            # Table 4: spread of the single pairs (25th-75th percentile, in display units), not the
            # interval of their median
            _, q_lo, q_hi = _conv_ci(np.nan, *x["eff"].quantile([0.25, 0.75]), task)
            row = {"task_type": task, "recipe": r, **_row(boot, x, "eff", task=task),
                   "pair_iqr_lo_pct": q_lo, "pair_iqr_hi_pct": q_hi,
                   "target_median_pct": tmed, "target_median_lo_pct": tlo, "target_median_hi_pct": thi,
                   "share_5pct_better": float((x["eff"] < -MEANINGFUL[task]).mean()),
                   "share_5pct_worse": float((x["eff"] > MEANINGFUL[task]).mean()),
                   "time_multiplier": float(cfg[(cfg.task_type == task) & (cfg.recipe == r)].t_ratio.median())}
            rows.append(row)
    return pd.DataFrame(rows)


def family_recipe_effects(cfg: pd.DataFrame, boot: Boot) -> pd.DataFrame:
    rows = []
    for task in STRATA:
        E = effect_matrix(cfg, task)
        for fam, Ef in E.groupby(lambda i: FAMILY[i[0]]):
            for r in E.columns:
                x = Ef[r].rename("eff").reset_index()
                rows.append({"task_type": task, "family": fam, "recipe": r, **_row(boot, x, "eff", task=task)})
        for r in E.columns:  # all models
            x = E[r].rename("eff").reset_index()
            rows.append({"task_type": task, "family": "All models", "recipe": r, **_row(boot, x, "eff", task=task)})
    return pd.DataFrame(rows)


def global_recipe(cfg: pd.DataFrame, task: str) -> str:
    """The paper's global recipe of a task type: the median rule over all models and targets."""
    return median_rule(effect_matrix(cfg, task), task)


def rules_and_model_gains(cells, cfg, info, boot, out_dir, nested: pd.DataFrame | None = None):
    """``nested``: per (model, target) effect of the nested per-task pick (``nested_pairs``)."""
    rule_rows, model_rows = [], []
    for task in STRATA:
        E = effect_matrix(cfg, task)
        P = pd.DataFrame(index=E.index)
        P["snv"] = E["snv"]
        fb = [info["fixed_best"][(task, i[0])] for i in E.index]
        P["fixed_best"] = [0.0 if r == "none" else E.loc[i, r] for i, r in zip(E.index, fb)]
        # In-sample counterpart of ``transferred``: the model's recipe by the median rule on all
        # datasets, scored on the same datasets (the model's best recipe).
        best_native = pd.Series({m: median_rule(E.xs(m, level="model"), task)
                                 for m in E.index.get_level_values("model").unique()})
        P["fixed_native_insample"] = [0.0 if best_native[i[0]] == "none" else E.loc[i, best_native[i[0]]]
                                      for i in E.index]
        # Fixed recipes chosen on the other datasets by the median rule: family
        # recipe, per-model recipe (``transferred``) and, for reference only, the global recipe
        # chosen held out (``global_heldout``). The paper's global recipe (``global``) is the median
        # rule's choice over all models and datasets of the task type, in-sample (``global_recipe.csv``).
        # ``snv`` stays as a reference column.
        for name, group in (("global_heldout", "all"), ("family", "family"), ("transferred", "model")):
            P[name], picks = heldout_rule(E, task, group)
            P[f"{name}_related_out"] = heldout_rule(E, task, group, info["related"])[0]
            print(f"[{task}] {name} held-out picks: {picks.value_counts().to_dict()}", flush=True)
        P["global"] = E[global_recipe(cfg, task)]
        cf = crossfit_selection(cells, task).set_index(["model", "dataset", "key"])
        P = P.join(cf[["per_task", "oracle"]])
        if nested is not None:
            nt = nested[nested["task_type"] == task].set_index(["model", "dataset", "key"])["nested"]
            P = P.join(nt)
        P = P.reset_index()
        P.to_csv(out_dir / f"selection_pairs_{task}.csv", index=False)
        rules = ["snv", "global", "family", "fixed_best", "fixed_native_insample", "transferred", "per_task",
                 "oracle"]
        if nested is not None:
            rules.append("nested")
        for rule in ["snv", "global", "global_heldout", "global_heldout_related_out", "family", "family_related_out",
                     "fixed_native_insample", "transferred", "transferred_related_out", "fixed_best",
                     "per_task", "oracle"] + (["nested"] if nested is not None else []):
            rule_rows.append({"task_type": task, "rule": rule, **_row(boot, P, rule, task=task)})
        for m, g in P.groupby("model"):
            row = {"task_type": task, "model": m, "family": FAMILY[m],
                   "fixed_best_recipe": info["fixed_best"][(task, m)]}
            row["fixed_native_recipe"] = best_native[m]
            for rule in rules:
                row.update(_row(boot, g, rule, prefix=f"{rule}_", task=task))
            model_rows.append(row)
        for fam, g in P.groupby(P["model"].map(FAMILY)):
            row = {"task_type": task, "model": f"[{fam}]", "family": fam, "fixed_best_recipe": ""}
            for rule in rules:
                row.update(_row(boot, g, rule, prefix=f"{rule}_", task=task))
            model_rows.append(row)
    return pd.DataFrame(rule_rows), pd.DataFrame(model_rows)


def snv_vs_alternatives(cfg, boot) -> pd.DataFrame:
    rows = []
    for task in STRATA:
        E = effect_matrix(cfg, task)
        for alt in SNV_ALTERNATIVES:
            x = (E["snv"] - E[alt]).rename("d").reset_index()
            m, lo, hi, n = boot.dsw(x, "d")
            m, lo, hi = _conv_ci(m, lo, hi, task)
            rows.append({"task_type": task, "alternative": alt, "median_pct": pct(x["d"].median(), task),
                         "share_snv_better": float((x["d"] < 0).mean()), "dsw_pct": m,
                         "dsw_lo_pct": lo, "dsw_hi_pct": hi, "n_datasets": n})
    return pd.DataFrame(rows)


def variance_decomposition(cells: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """Per target: two-way ANOVA of the score (log RMSE; balanced accuracy) on model x recipe with folds as replicates-in-block
    (model x recipe x fold residual as the error stratum).

    ``without_collapsed`` drops, per target, every model with a constant-prediction configuration on
    that target (whole models, so the model x recipe grid stays balanced); ``all_but_svm_gbm`` drops
    the two models that account for most flags everywhere. ``noise_share_interaction`` =
    df_mr * MS_e / SS_mr = 1/F, the share of the interaction sum of squares that fold noise alone
    would produce in expectation (capped at 1). ``share_noise`` = share_interaction x that
    fraction is the part of the interaction share drawn as fold noise in Fig. 3b,
    ``share_interaction_net`` the rest."""
    rows = []
    subsets = {"all": None, "all_but_svm": [m for m in FAMILY if m != "SVM"],
               "all_but_svm_gbm": [m for m in FAMILY if m not in ("SVM", "GBM")],
               # the two weakest models at default settings left out
               "all_but_svm_knn": [m for m in FAMILY if m not in ("SVM", "KNN")],
               "without_collapsed": "flags", "foundation": FOUNDATION}
    flagged = flags[flags["constant_prediction"]].groupby("key")["model"].agg(set)
    for (task, key), d in cells[cells["task_type"].isin(STRATA)].groupby(["task_type", "key"]):
        for sname, models in subsets.items():
            if models == "flags":
                dd = d[~d["model"].isin(flagged.get(key, set()))]
            else:
                dd = d if models is None else d[d["model"].isin(models)]
            Y = tr(dd.pivot_table(index=["model", "recipe"], columns="fold", values="score"), task)
            if Y.isna().any().any() or Y.shape[1] != 3:
                continue
            ms = Y.index.get_level_values(0).unique()
            rs = Y.index.get_level_values(1).unique()
            arr = np.stack([Y.xs(m, level=0).loc[rs].to_numpy() for m in ms])
            M, R, F = arr.shape
            gm = arr.mean()
            mm, rr, ff = arr.mean((1, 2)), arr.mean((0, 2)), arr.mean((0, 1))
            mr, mf, rf = arr.mean(2), arr.mean(1), arr.mean(0)
            ss_m = R * F * ((mm - gm) ** 2).sum()
            ss_r = M * F * ((rr - gm) ** 2).sum()
            ss_mr = F * ((mr - mm[:, None] - rr[None, :] + gm) ** 2).sum()
            ss_rf = M * ((rf - rr[:, None] - ff[None, :] + gm) ** 2).sum()
            resid = (arr - mr[:, :, None] - mf[:, None, :] - rf[None, :, :] + mm[:, None, None]
                     + rr[None, :, None] + ff[None, None, :] - gm)
            ss_e = (resid ** 2).sum()
            df_mr, df_e = (M - 1) * (R - 1), (M - 1) * (R - 1) * (F - 1)
            df_r, df_rf = R - 1, (R - 1) * (F - 1)
            tot = ss_m + ss_r + ss_mr
            f_mr = (ss_mr / df_mr) / (ss_e / df_e) if ss_e > 0 else np.inf
            f_r = (ss_r / df_r) / (ss_rf / df_rf) if ss_rf > 0 else np.inf
            rows.append({"task_type": task, "key": key, "dataset": d["dataset"].iloc[0], "subset": sname,
                         "n_models": M, "share_model": ss_m / tot, "share_recipe": ss_r / tot,
                         "share_interaction": ss_mr / tot, "f_interaction": f_mr,
                         "noise_share_interaction": (noise := min(1.0, 1.0 / f_mr) if f_mr > 0 else 1.0),
                         "share_noise": ss_mr / tot * noise, "share_interaction_net": ss_mr / tot * (1 - noise),
                         "p_interaction": float(stats.f.sf(f_mr, df_mr, df_e)),
                         "f_recipe": f_r, "p_recipe": float(stats.f.sf(f_r, df_r, df_rf))})
    return pd.DataFrame(rows)


def variance_summary(dec: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (task, sub), g in dec.groupby(["task_type", "subset"]):
        dw = g.groupby("dataset")[["share_model", "share_recipe", "share_interaction"]].mean().mean()
        rows.append({"task_type": task, "subset": sub, "n_targets": len(g), "n_datasets": g.dataset.nunique(),
                     "mean_share_model": g.share_model.mean(), "mean_share_recipe": g.share_recipe.mean(),
                     "mean_share_interaction": g.share_interaction.mean(),
                     "mean_noise_share_interaction": g.noise_share_interaction.mean(),
                     "mean_share_noise": g.share_noise.mean(),
                     "mean_share_interaction_net": g.share_interaction_net.mean(),
                     "median_noise_share_interaction": g.noise_share_interaction.median(),
                     # medians over targets, the paper's summary; unlike the means they need not
                     # add up to one
                     "median_share_model": g.share_model.median(), "median_share_recipe": g.share_recipe.median(),
                     "median_share_interaction": g.share_interaction.median(),
                     "median_share_noise": g.share_noise.median(),
                     "median_share_interaction_net": g.share_interaction_net.median(),
                     "dsw_share_model": dw.share_model, "dsw_share_recipe": dw.share_recipe,
                     "dsw_share_interaction": dw.share_interaction,
                     "share_targets_interaction_p05": float((g.p_interaction < 0.05).mean()),
                     "share_targets_recipe_p05": float((g.p_recipe < 0.05).mean())})
    return pd.DataFrame(rows)


def model_gap(cfg: pd.DataFrame, fixed_best: dict, nested: pd.DataFrame | None = None) -> pd.DataFrame:
    """Distance to each target's best configuration (relative RMSE above it, balanced accuracy
    below it), median over the model's targets, under none, snv, the global recipe
    (``global_recipe``), the model's best recipe (``fixed_best``), per-task CV (``nested``: the
    recipe chosen per training fold, its test-fold scores averaged over the folds) and the
    per-target oracle, and over all its configurations (``gap_all``)."""
    rows = []
    for task in STRATA:
        g_task = global_recipe(cfg, task)
        d = cfg[cfg["task_type"] == task]
        if task == "regression":  # relative RMSE above the target's best configuration
            best = d.groupby("key")["score"].min()
            d = d.assign(gap=d["score"] / d["key"].map(best) - 1.0)
            winners = d.loc[d.groupby("key")["score"].idxmin(), "model"].value_counts()
            gap_of = lambda score, key: score / key.map(best) - 1.0  # noqa: E731
        else:  # balanced accuracy below the best configuration, as a fraction
            best = d.groupby("key")["score"].max()
            d = d.assign(gap=d["key"].map(best) - d["score"])
            winners = d.loc[d.groupby("key")["score"].idxmax(), "model"].value_counts()
            gap_of = lambda score, key: key.map(best) - score  # noqa: E731
        if nested is not None:
            nt = nested[nested["task_type"] == task]
            nt = nt.assign(gap=gap_of(nt["nested_score"], nt["key"]))
            # can be slightly negative: the fold-wise choice may beat every single configuration's fold mean
            assert nt["gap"].notna().all(), "per-task CV on a target without a best configuration"
        for m, g in d.groupby("model"):
            rows.append({"task_type": task, "model": m, "family": FAMILY[m],
                         "gap_none_median_pct": 100 * g[g.recipe == "none"].gap.median(),
                         "gap_snv_median_pct": 100 * g[g.recipe == "snv"].gap.median(),
                         "gap_global_median_pct": 100 * g[g.recipe == g_task].gap.median(),
                         "gap_fixed_best_median_pct": 100 * g[g.recipe == fixed_best[(task, m)]].gap.median(),
                         "gap_all_median_pct": 100 * g.gap.median(),
                         "gap_oracle_median_pct": 100 * g.groupby("key").gap.min().median(),
                         **({} if nested is None else {
                             "gap_nested_median_pct": 100 * nt[nt.model == m].gap.median(),
                             "n_targets_nested": int((nt.model == m).sum())}),
                         "n_targets_best_config": int(winners.get(m, 0)), "n_targets": g.key.nunique()})
    return pd.DataFrame(rows)


def strata(cfg, info, boot, out_dir) -> pd.DataFrame:
    meta = info["meta"]
    rows = []
    for task in STRATA:
        P = pd.read_csv(out_dir / f"selection_pairs_{task}.csv")
        P["provider_preprocessed"] = P["dataset"].isin(info["source_processed"])
        P["domain"] = P["dataset"].map(lambda x: meta.get(x, {}).get("domain"))
        P["sers"] = P["dataset"].isin(info["sers"])
        for col in ["provider_preprocessed", "domain", "sers"]:
            for val, g in P.groupby(col):
                row = {"task_type": task, "stratum": col, "value": val}
                for rule in ["snv", "per_task"]:
                    row.update(_row(boot, g, rule, prefix=f"{rule}_", task=task))
                rows.append(row)
    return pd.DataFrame(rows)


def noise_budget(cells: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for task in STRATA:
        d = cells[cells["task_type"] == task]
        L = tr(d.pivot_table(index=["dataset", "key", "model", "fold"], columns="recipe", values="score"), task)
        D = L.sub(L["none"], axis=0).drop(columns="none")
        snv = D["snv"].rename("d").reset_index()
        fold_var = snv.groupby(["key", "model"])["d"].var(ddof=1).mean()
        pair = snv.groupby(["dataset", "key", "model"])["d"].mean().reset_index()
        ds = pair.groupby("dataset")["d"].mean()
        n = len(ds)
        se_between = ds.std(ddof=1) / np.sqrt(n)
        npd = pair.groupby("dataset").size()
        fold_se = np.sqrt((fold_var / 3 / npd).sum()) / n
        flips = []
        for _, x in D.groupby(level=[1, 2]):
            x = x.to_numpy()
            if x.shape[0] != 3:
                continue
            full = np.sign(x.mean(0))
            jk = np.array([np.sign(np.delete(x, i, 0).mean(0)) for i in range(3)])
            flips.append((jk != full).any(0))
        rows.append({"task_type": task, "snv_dsw_pct": pct(ds.mean(), task), "n_datasets": n,
                     "se_dsw_between_datasets": se_between, "se_dsw_fold_noise": fold_se,
                     "fold_share_of_dsw_variance": fold_se ** 2 / se_between ** 2,
                     "fold_share_of_pair_variance": (fold_var / 3) / pair["d"].var(),
                     "share_signs_flip_dropping_one_fold": float(np.mean(flips))})
    return pd.DataFrame(rows)


def _holm(p: pd.Series) -> pd.Series:
    p = p.sort_values()
    m, running, out = len(p), 0.0, {}
    for i, (k, v) in enumerate(p.items()):
        running = max(running, min(1.0, (m - i) * v))
        out[k] = running
    return pd.Series(out)


def many_to_one(long: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Recipes against none on the paper's block ranks: Nemenyi (all pairs, the paper's test),
    Bonferroni-Dunn (comparisons with a control, Demsar 2006) and Holm-corrected Wilcoxon."""
    import analyze_prep_effects as ape
    from analyze_prep_effects_kfold import CD_BLOCKINGS, _block_ranks
    rows = []
    for (task, metric), g in long.groupby(["task_type", "metric"]):
        for blocking in CD_BLOCKINGS:
            ranks = _block_ranks(g, blocking)
            n, k = ranks.shape
            avg = ranks.mean()
            se = np.sqrt(k * (k + 1) / (6.0 * n))
            cd_nem = ape._nemenyi_cd(k, n, alpha)
            cd_bd = stats.norm.ppf(1 - alpha / (2 * (k - 1))) * se
            diff = avg["none"] - avg.drop("none")  # positive = recipe ranks better than none
            pv = {}
            for r in diff.index:
                x = ranks["none"] - ranks[r]
                pv[r] = 1.0 if np.allclose(x, 0) else float(stats.wilcoxon(x).pvalue)
            holm = _holm(pd.Series(pv))
            for r in diff.sort_values(ascending=False).index:
                rows.append({"task_type": task, "metric": metric, "blocking": blocking, "n_blocks": n,
                             "recipe": r, "rank_diff_vs_none": diff[r], "cd_nemenyi": cd_nem,
                             "cd_bonferroni_dunn": cd_bd, "holm_p": holm[r],
                             "better_nemenyi": bool(diff[r] > cd_nem),
                             "better_bonferroni_dunn": bool(diff[r] > cd_bd),
                             "better_holm_wilcoxon": bool(holm[r] < alpha and diff[r] > 0),
                             "worse_holm_wilcoxon": bool(holm[r] < alpha and diff[r] < 0)})
    return pd.DataFrame(rows)


def subsample_sensitivity(long: pd.DataFrame) -> pd.DataFrame:
    import analyze_prep_effects as ape
    from analyze_prep_effects_kfold import _block_ranks
    mc = long[long["task_type"] == "classification"]
    full_order = mc.groupby("recipe")["within_norm_score"].mean()
    rows = []
    for label, sub in [("all", mc), ("without_subsampled", mc[~mc["dataset"].isin(SUBSAMPLED)])]:
        ranks = _block_ranks(sub, "model_target")
        n, k = ranks.shape
        avg = ranks.mean()
        diff = avg["none"] - avg.drop("none")
        cd = ape._nemenyi_cd(k, n, 0.05)
        sep = sorted(diff[diff > cd].index)
        score = sub.groupby("recipe")["within_norm_score"].mean().sort_values(ascending=False)
        rows.append({"subset": label, "n_targets": sub["key"].nunique(), "n_blocks": n, "cd": cd,
                     "n_better_than_none": len(sep), "better_than_none": ";".join(sep),
                     "none_place_by_score": list(score.index).index("none") + 1, "n_recipes": k,
                     "spearman_vs_all": float(stats.spearmanr(full_order, score.loc[full_order.index])[0])})
    return pd.DataFrame(rows)


def tiny_selection(cells_main: pd.DataFrame, study9_cells: Path, boot: Boot,
                   nested_main: pd.DataFrame | None = None, study9_val: Path | None = None,
                   related_main: dict | None = None, *, g_main: str, pairs_out: Path) -> pd.DataFrame:
    """Per-task cross-fitted selection and plain SNV, regression, on Study 9's tiny datasets and on
    the main grid with the same models. Models whose every configuration is constant are dropped.
    With ``nested_main`` (``nested_pairs`` of the main grid) and ``study9_val`` (Study 9 fold
    extract with ``val_score``), also the nested per-task pick. ``*_related_out`` holds
    out datasets that share samples together, on both suites by ``related_main``
    (``sample_series.json``; among the small-data targets the two fuel instruments). ``global``
    applies ``g_main``, the main grid's global regression recipe (``global_recipe``), to both;
    ``family`` and ``transferred`` apply each model's family and
    per-model recipe chosen on the whole benchmark (all models of the main grid, not only these), the
    recipes a practitioner would take to a new small dataset."""
    s9 = pd.read_csv(study9_cells)
    s9 = s9[(s9["repeat"] == 0) & (s9["task_type"] == "regression")]
    # small data: the sample series is the unit (fuel instruments together) for the held-out
    # fixed recipes and the bootstrap (sample_series.py)
    s9 = s9.assign(dataset=to_unit(s9["dataset"]))
    collapsed = s9.groupby("model")["constant_prediction"].all()
    s9 = s9[~s9["model"].isin(collapsed[collapsed].index)]
    s9 = drop_degenerate(s9, study9_cells.parent / "degenerate_pools.csv")  # e.g. the SVM's all-tied acid titrations
    models = sorted(s9["model"].unique())
    nested9 = None
    if study9_val is not None:
        v = pd.read_csv(study9_val, low_memory=False)
        v = v[v["repeat"] == 0].assign(model=lambda x: x["framework"].map(FRAMEWORK_TO_MODEL))
        meta = s9.drop_duplicates("key").set_index("key")[["dataset", "task_type"]]
        v = v[v["key"].isin(meta.index) & v["recipe"].isin(s9["recipe"].unique())].join(meta, on="key")
        v = v[pd.MultiIndex.from_frame(v[["model", "key"]]).isin(
            pd.MultiIndex.from_frame(s9[["model", "key"]].drop_duplicates()))]
        nested9 = nested_pairs(v[v["model"].isin(models)])
    cfg_main = cells_main.groupby(["task_type", "dataset", "key", "model", "recipe"], as_index=False).agg(
        score=("score", "mean"), t_train=("time_train_s", "sum"))
    E_main = effect_matrix(cfg_main, "regression")
    mm = E_main.index.get_level_values("model")
    bench_family = {f: median_rule(E_main[mm.map(FAMILY) == f], "regression") for f in set(mm.map(FAMILY))}
    bench_model = {m: median_rule(E_main[mm == m], "regression") for m in models}
    print(f"[small data] recipes chosen on the benchmark: family {bench_family}, per model {bench_model}", flush=True)
    rows = []
    for label, c in [("n<50 (Study 9)", s9), ("n>=50 (main grid)",
                                                cells_main[cells_main["model"].isin(models)])]:
        sel = crossfit_selection(c, "regression")
        cfg = c.groupby(["task_type", "dataset", "key", "model", "recipe"], as_index=False).agg(
            score=("score", "mean"), t_train=("time_train_s", "sum"))
        E = effect_matrix(cfg, "regression")
        sel = sel.set_index(["model", "dataset", "key"]).join(E["snv"].rename("snv")).reset_index()
        idx = pd.MultiIndex.from_frame(sel[["model", "dataset", "key"]])
        # Small data: ``family`` and ``transferred`` are the recipes chosen on the
        # whole benchmark, the ones a practitioner takes to a new small dataset; the same rules chosen within
        # the suite on the other datasets are kept as ``*_within`` (audit only).
        for name, group in (("global_heldout", "all"), ("family_within", "family"), ("transferred_within", "model")):
            sel[name] = heldout_rule(E, "regression", group)[0].reindex(idx).to_numpy()
            sel[f"{name}_related_out"] = heldout_rule(E, "regression", group, related_main)[0].reindex(idx).to_numpy()
        sel["global"] = E[g_main].reindex(idx).to_numpy()  # the main grid's global recipe
        for name, choice in (("family", lambda m: bench_family[FAMILY[m]]), ("transferred", bench_model.get)):
            sel[name] = [0.0 if choice(m) == "none" else E.loc[(m, d, k), choice(m)]
                         for m, d, k in zip(sel["model"], sel["dataset"], sel["key"])]
        nst = nested9 if label.startswith("n<50") else nested_main
        rules = ["snv", "global", "global_heldout", "family", "transferred", "family_within",
                 "family_within_related_out", "transferred_within", "transferred_within_related_out", "per_task"]
        if nst is not None:
            nst = nst[(nst["task_type"] == "regression") & nst["model"].isin(models)]
            sel = sel.merge(nst[["model", "key", "nested"]], on=["model", "key"], how="left")
            assert sel["nested"].notna().all(), (label, int(sel["nested"].isna().sum()))
            rules.append("nested")
        for rule in rules:
            rows.append({"sample_size": label, "rule": rule, "models": ";".join(models), **_row(boot, sel, rule),
                         **_target_row(boot, sel, rule)})
        if label.startswith("n<50"):
            sel[["model", "dataset", "key", *rules]].to_csv(pairs_out, index=False)
    return pd.DataFrame(rows)


# (0, 50): the small-data targets, part of the main grid (empty before)
SIZE_BINS = [(0, 50), (50, 100), (100, 200), (200, 500), (500, np.inf)]


def selection_by_target_size(pm: pd.DataFrame, out_dir: Path, boot: Boot, models: list[str]) -> pd.DataFrame:
    """Selection rules on the main grid by the number of labelled spectra of the target (test rows
    summed over the three folds), for every model and for the ``models`` subset (Fig. 5's)."""
    n = (pm[pm["recipe"] == "none"].groupby(["key", "model"])["n_test"].sum()
         .groupby("key").median().rename("n_spectra"))
    rows = []
    for task in STRATA:
        q = pd.read_csv(out_dir / f"selection_pairs_{task}.csv").join(n, on="key")
        assert q["n_spectra"].notna().all()
        if task == "regression":  # panel (b) of Fig. 5 draws every pair
            f5 = q[q["model"].isin(models)]
            f5.assign(n_lo=[next(lo for lo, hi in SIZE_BINS if lo <= n < hi) for n in f5["n_spectra"]])[
                ["model", "dataset", "key", "n_spectra", "n_lo", "global", "family", "nested"]
            ].to_csv(out_dir / "selection_by_size_pairs.csv", index=False)
        for subset, qq in [("all", q), ("fig5_models", q[q["model"].isin(models)])]:
            for lo, hi in SIZE_BINS:
                b = qq[(qq["n_spectra"] >= lo) & (qq["n_spectra"] < hi)]
                if b.empty:
                    continue
                for rule in ["snv", "global", "family", "transferred", "per_task", "nested", "oracle"]:
                    rows.append({"task_type": task, "models": subset, "n_lo": lo, "n_hi": hi, "rule": rule,
                                 **_row(boot, b, rule, task=task), **_target_row(boot, b, rule, task)})
    return pd.DataFrame(rows)


def models_on_small_targets(pm: pd.DataFrame, out_dir: Path) -> list[str]:
    """Merged benchmark: Fig. 5's models are those with a selection pair on every target with
    fewer than 50 labelled spectra, so every size group holds the same models (GBM is all-tied there)."""
    n = (pm[pm["recipe"] == "none"].groupby(["key", "model"])["n_test"].sum().groupby("key").median())
    small = set(n[n < 50].index)
    assert small, "no target with fewer than 50 labelled spectra: run without --small-data-merged"
    q = pd.read_csv(out_dir / "selection_pairs_regression.csv")
    models = sorted(m for m, g in q.groupby("model") if small <= set(g["key"]))
    print(f"Fig. 5 models (pairs on all {len(small)} small-data targets): {len(models)} {models}", flush=True)
    return models


def gbm_without_tied(analysis_dir: Path, out_dir: Path, boot: Boot) -> pd.DataFrame:
    """LightGBM regression with and without the targets on which every recipe scores identically
    (its leaf-size limit allows no split). The analysis drops these pools (``degenerate_pools.csv``),
    so the selection pairs hold only the other targets (``without_tied``); ``all`` adds the tied
    targets back with a change of 0 against ``none`` under every rule, which is what any recipe
    gives there."""
    deg = pd.read_csv(analysis_dir / "degenerate_pools.csv")
    tied = deg[(deg["model"] == "GBM") & (deg["task_type"] == "regression")][["dataset", "key"]]
    p = pd.read_csv(out_dir / "selection_pairs_regression.csv")
    p = p[p["model"] == "GBM"]
    assert not p["key"].isin(tied["key"]).any(), "tied GBM pools in the selection pairs"
    rules = ["snv", "fixed_best", "nested", "per_task"]
    zeros = tied.assign(model="GBM", **{r: 0.0 for r in rules})
    ovu = pd.read_csv(analysis_dir / "oracle_vs_used.csv")
    fb = ovu[(ovu["task_type"] == "regression") & (ovu["model"] == "GBM")]["fixed_best_recipe"].iloc[0]
    rows = []
    for subset, pp in [("all", pd.concat([p, zeros], ignore_index=True)), ("without_tied", p)]:
        row = {"subset": subset, "n_targets": pp["key"].nunique(), "n_tied": len(tied), "fixed_best_recipe": fb}
        for rule in rules:
            row.update(_row(boot, pp, rule, prefix=f"{rule}_"))
        rows.append(row)
    return pd.DataFrame(rows)


def recipe_effects_by_unit(cfg: pd.DataFrame, boot: Boot) -> pd.DataFrame:
    rows = []
    for task in STRATA:
        E = effect_matrix(cfg, task)
        for r in E.columns:
            x = E[r].rename("eff").reset_index()
            for unit, grp in [("pair", None), ("target", "key"), ("dataset", "dataset")]:
                v = x["eff"].to_numpy() if grp is None else x.groupby(grp)["eff"].mean().to_numpy()
                bs = boot.rng_for(v).choice(v, size=(boot.n, len(v)), replace=True).mean(axis=1)
                mm, lo, hi = _conv_ci(v.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), task)
                rows.append({"task_type": task, "recipe": r, "unit": unit, "n_units": len(v),
                             "mean_pct": mm, "lo_pct": lo, "hi_pct": hi})
    return pd.DataFrame(rows)


def _weighted_median(v: np.ndarray, w: np.ndarray) -> float:
    o = np.argsort(v)
    cw = np.cumsum(w[o])
    return float(v[o][np.searchsorted(cw, 0.5 * cw[-1])])


def family_weighted(cfg: pd.DataFrame, boot: Boot, out_dir: Path) -> pd.DataFrame:
    """Sensitivity of the main summaries to the few large sample series:
    the median over (model, target) pairs with every dataset family (``study10_meta_learning._family``)
    carrying the same total weight, for each recipe and each selection rule, with a family-cluster
    bootstrap 95% interval. Bioprocess (24 targets) and the gasoline pair (22) then count as two of
    the 11 regression families instead of 46 of 91 targets."""
    from study10_meta_learning import _family
    rng_boot = Boot(boot.n, boot.seed, _family)
    rows = []

    def summarize(task, kind, name, d):
        d = d.dropna(subset=["v"])
        fam = d["dataset"].map(_family).to_numpy()
        w = 1.0 / pd.Series(fam).map(pd.Series(fam).value_counts()).to_numpy()
        v = d["v"].to_numpy()
        units = np.unique(fam)
        idx_of = {u: np.flatnonzero(fam == u) for u in units}
        rng = rng_boot.rng_for(v, np.array([2.0]))
        bs = []
        for row in rng.integers(0, len(units), size=(boot.n, len(units))):
            ii = np.concatenate([idx_of[units[i]] for i in row])
            bs.append(_weighted_median(v[ii], w[ii]))
        med, lo, hi = _conv_ci(_weighted_median(v, w), np.percentile(bs, 2.5), np.percentile(bs, 97.5), task)
        rows.append({"task_type": task, "kind": kind, "name": name, "family_weighted_median_pct": med,
                     "lo_pct": lo, "hi_pct": hi, "n_families": len(units), "n_pairs": len(v)})

    for task in STRATA:
        E = effect_matrix(cfg, task)
        for r in E.columns:
            summarize(task, "recipe", r, E[r].rename("v").reset_index())
        P = pd.read_csv(out_dir / f"selection_pairs_{task}.csv")
        for rule in [c for c in P.columns if c not in ("model", "dataset", "key")]:
            summarize(task, "rule", rule, P[["dataset", rule]].rename(columns={rule: "v"}))
    return pd.DataFrame(rows)


def subject_split(cfg_grouped: pd.DataFrame, per_spectrum_cells: Path, grouped_folds: Path) -> pd.DataFrame:
    ps = pd.read_csv(per_spectrum_cells, low_memory=False)
    ps = ps[(ps["repeat"] == 0) & ps["dataset"].isin(SUBJECT_DATASETS)]
    ps = ps.groupby(["task_type", "metric", "key", "model", "recipe"], as_index=False)["score"].mean()
    g = cfg_grouped[cfg_grouped["dataset"].isin(SUBJECT_DATASETS)]
    rows = []
    for key, x in g.groupby("key"):
        hb = not LOWER_BETTER[x["metric"].iloc[0]]
        y = ps[ps["key"] == key]
        best = (lambda s: s.max()) if hb else (lambda s: s.min())
        rows.append({"key": key, "task_type": x["task_type"].iloc[0], "metric": x["metric"].iloc[0],
                     "best_per_spectrum": best(y["score"]), "best_grouped": best(x["score"]),
                     "median_per_spectrum": y["score"].median(), "median_grouped": x["score"].median()})
    out = pd.DataFrame(rows)
    if grouped_folds.exists():
        f = pd.read_csv(grouped_folds)
        f = f[f["repeat"] == 0]
        agg = f.groupby("key").agg(median_test=("score", "median"), median_val=("val_score", "median"))
        hb = f.groupby("key")["metric"].first().map(lambda m: not LOWER_BETTER[m])
        share = f.assign(hb=f["key"].map(hb)).groupby("key").apply(
            lambda z: float(np.mean(z["val_score"] > z["score"]) if z["hb"].iloc[0]
                            else np.mean(z["val_score"] < z["score"])), include_groups=False)
        out = out.merge(agg.assign(share_val_better=share), left_on="key", right_index=True, how="left")
    return out


FRAMEWORK_TO_MODEL = {"DeepCNN": "DEEPCNN", "KNeighbors": "KNN", "RamanPFN": "RAMANPFN",
                      "ReZeroNet": "REZERONET", "TA-Kumo-Tabular": "KUMO-TABULAR", "TA-TabICLv2": "TABICLV2",
                      "TA-TabPFN-3.5": "TABPFN-V3.5", "LightGBM": "GBM", "RandomForest": "RF", "XGBoost": "XGB",
                      "PCA-LDA": "PCALDA", "PCR": "PCR", "PLS": "PLS", "Ridge": "RIDGE", "SVM": "SVM"}


def pred_metrics_paths(paths: list[Path]) -> list[Path]:
    """The ``--pred-metrics`` files to read. An empty list switches the outputs that need them off
    (per-task CV, size bins, calibration check, GBMs without tied pools); a missing file is an error, since skipping those
    outputs silently would leave stale CSVs of an earlier run in the output directory."""
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"--pred-metrics file(s) not found: {missing}; pass --pred-metrics "
                                "without values to skip the outputs that need them")
    return paths


def load_pred_metrics(paths: list[Path], cells: pd.DataFrame) -> pd.DataFrame:
    """Fold rows of the prediction-metrics extracts, later files replacing earlier ones per
    (model, recipe, key, fold), restricted to the configurations of ``cells``."""
    frames = []
    for i, pth in enumerate(paths):
        f = pd.read_csv(pth, low_memory=False)
        f = f[f["repeat"] == 0].assign(model=lambda x: x["framework"].map(FRAMEWORK_TO_MODEL), _src=i)
        frames.append(f)
    # Stable: the bootstrap draws follow the row order.
    f = pd.concat(frames).sort_values("_src", kind="stable").drop_duplicates(["model", "recipe", "key", "fold"], keep="last")
    meta = cells.drop_duplicates("key").set_index("key")[["dataset", "task_type"]]
    f = f[f["key"].isin(meta.index)].join(meta, on="key")
    # Only the (model, target) pools of the analysis (all-tied pools are not in ``cells``).
    pools = pd.MultiIndex.from_frame(cells[["model", "key"]].drop_duplicates())
    f = f[pd.MultiIndex.from_frame(f[["model", "key"]]).isin(pools)]
    # The extracts can hold more recipes than the analysis (the balanced-accuracy extraction covers
    # every recipe of a tree, parameter-sweep variants included); keep the analysis's recipes only.
    f = f[f["recipe"].isin(cells["recipe"].unique())]
    cls = f["task_type"] == "classification"
    if cls.any():
        f["native_score"] = f["score"]
        f.loc[cls, "score"] = f.loc[cls, "balanced_accuracy"]
        f.loc[cls, "val_score"] = f.loc[cls, "val_balanced_accuracy"]
    return f[f["model"].isin(FAMILY)]


def nested_pairs(pm: pd.DataFrame) -> pd.DataFrame:
    """Per (model, target): the recipe with the best bagged out-of-fold validation score inside
    each training fold, scored on that fold's test fold against ``none``, averaged over folds
    (``nested``); ``nested_score``: the chosen recipes' test-fold scores averaged over folds."""
    pairs = []
    for task in STRATA:
        d = pm[pm["task_type"] == task]
        for (m, ds, k, f), x in d.groupby(["model", "dataset", "key", "fold"]):
            x = x.set_index("recipe")
            if "none" not in x.index or x["val_score"].isna().all():
                continue
            pick = nested_pick(tr(x["val_score"], task))  # internal scale: lower is better
            pairs.append({"task_type": task, "model": m, "dataset": ds, "key": k, "fold": f, "pick": pick,
                          "nested": float(tr(x.loc[pick, "score"], task) - tr(x.loc["none", "score"], task)),
                          "nested_score": float(x.loc[pick, "score"])})
    return (pd.DataFrame(pairs).groupby(["task_type", "model", "dataset", "key"], as_index=False)
            [["nested", "nested_score"]].mean())


def nested_selection(P: pd.DataFrame, boot: Boot, out_dir: Path) -> pd.DataFrame:
    rows = []
    for task in STRATA:
        cf = pd.read_csv(out_dir / f"selection_pairs_{task}.csv")
        q = P[P["task_type"] == task].merge(cf[["model", "key", "per_task", "snv"]], on=["model", "key"])
        for rule in ["nested", "per_task", "snv"]:
            rows.append({"task_type": task, "rule": rule, **_row(boot, q, rule, task=task)})
        sub = q[~q["dataset"].isin(SUBJECT_DATASETS)]
        for rule in ["nested", "per_task", "snv"]:
            rows.append({"task_type": task, "rule": f"{rule}_without_subject_datasets",
                         **_row(boot, sub, rule, task=task)})
    return pd.DataFrame(rows)


def rules_vs_family(boot: Boot, out_dir: Path) -> pd.DataFrame:
    """Each rule paired against the family recipe on the same (model, target) pairs: median of the per-pair difference with its dataset-cluster
    interval, in % RMSE or pp of BA relative to the family recipe (``median_pct``; negative = better
    in regression, positive = better in classification), and the share of pairs on which the rule
    beats the family recipe (``share_better_than_family``; ties count as not better)."""
    rows = []
    for task in STRATA:
        P = pd.read_csv(out_dir / f"selection_pairs_{task}.csv")
        for rule in ["global", "transferred", "nested", "oracle", "snv"]:
            d = P[["model", "dataset", "key"]].copy()
            d["diff"] = P[rule] - P["family"]
            r = _row(boot, d, "diff", task=task)
            r.pop("share_worse_than_none")
            rows.append({"task_type": task, "rule": rule, **r,
                         "share_better_than_family": float((d["diff"].dropna() < 0).mean())})
    return pd.DataFrame(rows)


def calibration_check(pm: pd.DataFrame, boot: Boot) -> pd.DataFrame:
    """Classification recipe effects in raw and temperature-scaled log loss next to the balanced-
    accuracy effects of the main analysis (all classification targets, binary and multiclass)."""
    d = pm[pm["task_type"] == "classification"]
    c = d.groupby(["model", "dataset", "key", "recipe"])[["log_loss", "log_loss_ts", "balanced_accuracy"]].mean()
    rows = []
    for r in c.index.get_level_values("recipe").unique().drop("none"):
        a, b = c.xs(r, level="recipe"), c.xs("none", level="recipe")
        # A temperature-scaled log loss can reach 0 on separable folds; floor both sides at 1e-4.
        ts = np.log(np.maximum(a["log_loss_ts"], 1e-4) / np.maximum(b["log_loss_ts"], 1e-4))
        x = pd.DataFrame({"raw": np.log(np.maximum(a["log_loss"], 1e-4) / np.maximum(b["log_loss"], 1e-4)), "ts": ts,
                          "bacc": a["balanced_accuracy"] - b["balanced_accuracy"]}).dropna().reset_index()
        row = {"recipe": r}
        for col in ["raw", "ts"]:
            mm, lo, hi, n = boot.dsw(x, col)
            row.update({f"{col}_dsw_pct": pct(mm), f"{col}_lo_pct": pct(lo), f"{col}_hi_pct": pct(hi),
                        f"{col}_median_pct": pct(x[col].median())})
        mm, lo, hi, n = boot.dsw(x, "bacc")
        row.update({"bacc_dsw_pp": 100 * mm, "bacc_lo_pp": 100 * lo, "bacc_hi_pp": 100 * hi,
                    "bacc_median_pp": 100 * x["bacc"].median()})
        rows.append(row)
    out = pd.DataFrame(rows)
    for col in ["raw_dsw_pct", "ts_dsw_pct", "bacc_dsw_pp"]:
        out[f"rank_{col}"] = out[col].rank(ascending=(col != "bacc_dsw_pp"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis-dir", type=Path,
                    default=REPO_ROOT / "results/main_grid/analysis")
    ap.add_argument("--study9-cells", type=Path,
                    default=REPO_ROOT / "results/small_data/analysis/cell_scores.csv.gz")
    ap.add_argument("--per-spectrum-cells", type=Path,
                    default=REPO_ROOT / "results/design_checks/per_spectrum_split/fold_scores.csv.gz")
    ap.add_argument("--grouped-fold-scores", type=Path,
                    default=REPO_ROOT / "results/main_grid/subject_grouped_fold_scores.csv.gz")
    ap.add_argument("--pred-metrics", type=Path, nargs="*",
                    default=[REPO_ROOT / "results/main_grid/prediction_metrics.csv.gz"],
                    help="extract_kfold_fold_scores.py --prediction-metrics outputs, later files "
                         "replacing earlier ones (main grid, then the subject-grouped refit, ...)")
    ap.add_argument("--small-data-merged", action="store_true",
                    help="the small-data targets are in the main cells: no separate small-data "
                         "comparison; Fig. 5's <50 group comes from the main grid")
    ap.add_argument("--study9-val", type=Path, default=REPO_ROOT / "results/small_data/validation_scores.csv.gz",
                    help="Small-data fold extract with val_score (extract_kfold_fold_scores.py, repeat 0); "
                         "adds the nested rule to tiny_selection.csv")
    ap.add_argument("--cells", type=Path, default=REPO_ROOT / "results/main_grid/fold_scores.csv.gz",
                    help="Per-fold scores of the analysis run (default: <analysis-dir>/cell_scores.csv)")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results/main_grid/native_effects")
    ap.add_argument("--n-bootstrap", type=int, default=2000)
    ap.add_argument("--weighting", choices=["target", "dataset"], default="target",
                    help="Unit weighted equally in the means (the bootstrap always resamples datasets)")
    ap.add_argument("--seed", type=int, default=20261101)
    ap.add_argument("--cluster", choices=["dataset", "family"], default="dataset",
                    help="bootstrap unit: datasets, or dataset families (study10_meta_learning._family)")
    args = ap.parse_args()
    out = args.out_dir or args.analysis_dir / "native"
    out.mkdir(parents=True, exist_ok=True)
    global WEIGHTING
    WEIGHTING = args.weighting
    if args.cluster == "family":
        from study10_meta_learning import _family
    boot = Boot(args.n_bootstrap, args.seed, _family if args.cluster == "family" else None)

    cells, cfg, info = load(args.analysis_dir, args.cells)
    long = pd.read_csv(args.analysis_dir / "within_cell_ranks.csv")

    recipe_effects(cfg, boot).to_csv(out / "recipe_effects.csv", index=False)
    family_recipe_effects(cfg, boot).to_csv(out / "family_recipe_effects.csv", index=False)
    pm = nested = None
    if pred_metrics_paths(args.pred_metrics):
        pm = load_pred_metrics(args.pred_metrics, cells)
        nested = nested_pairs(pm)
    rules, gains = rules_and_model_gains(cells, cfg, info, boot, out, nested)
    pd.DataFrame({"task_type": STRATA, "recipe": [global_recipe(cfg, t) for t in STRATA]}).to_csv(
        out / "global_recipe.csv", index=False)
    rules.to_csv(out / "selection_rules.csv", index=False)
    gains.to_csv(out / "model_gains.csv", index=False)
    snv_vs_alternatives(cfg, boot).to_csv(out / "snv_vs_alternatives.csv", index=False)
    dec = variance_decomposition(cells, pd.read_csv(args.analysis_dir / "collapse_flags.csv"))
    dec.to_csv(out / "variance_decomposition.csv", index=False)
    variance_summary(dec).to_csv(out / "variance_summary.csv", index=False)
    model_gap(cfg, info["fixed_best"], nested).to_csv(out / "model_gap.csv", index=False)
    strata(cfg, info, boot, out).to_csv(out / "strata.csv", index=False)
    noise_budget(cells).to_csv(out / "noise_budget.csv", index=False)
    many_to_one(long).to_csv(out / "many_to_one.csv", index=False)
    subsample_sensitivity(long).to_csv(out / "subsample_sensitivity.csv", index=False)
    if args.small_data_merged:
        if pm is not None:
            selection_by_target_size(pm, out, boot, models_on_small_targets(pm, out)).to_csv(
                out / "selection_by_target_size.csv", index=False)
    elif args.study9_cells.exists():
        tiny = tiny_selection(cells, args.study9_cells, boot, nested, args.study9_val, info["related"],
                              g_main=global_recipe(cfg, "regression"), pairs_out=out / "tiny_selection_pairs.csv")
        tiny.to_csv(out / "tiny_selection.csv", index=False)
        if pm is not None:
            selection_by_target_size(pm, out, boot, tiny["models"].iloc[0].split(";")).to_csv(
                out / "selection_by_target_size.csv", index=False)
    recipe_effects_by_unit(cfg, boot).to_csv(out / "recipe_effects_by_unit.csv", index=False)
    family_weighted(cfg, boot, out).to_csv(out / "family_weighted.csv", index=False)
    if pm is not None:
        nested_selection(nested, boot, out).to_csv(out / "nested_selection.csv", index=False)
        rules_vs_family(boot, out).to_csv(out / "rules_vs_family.csv", index=False)
        gbm_without_tied(args.analysis_dir, out, boot).to_csv(out / "gbm_without_tied.csv", index=False)
        calibration_check(pm, boot).to_csv(out / "calibration_check.csv", index=False)
    if args.per_spectrum_cells.exists():
        subject_split(cfg, args.per_spectrum_cells, args.grouped_fold_scores).to_csv(
            out / "subject_split.csv", index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
