#!/usr/bin/env python
r"""Collect the compute consumed by the studies reported in the paper, per study and device.

Since 2026-11-03 the paper's ``tables/compute_resources.tex`` comes from
``collect_compute_used.py`` (only the fits that enter an analysis); this script counts every fit
that was run and by default writes its table into ``results/analysis/``, not the paper.

Rewritten 2026-10-21. The previous version summed every result file found on local disk by
result layout (flat / k-fold). That table went stale: it listed the superseded single-split
Study 1 runs and their retired roster (TABICL, TABPFN-V3, REALTABPFN-V2.5, CoatNet, ...), had no
k-fold GPU row, and counted only the k-fold pickles synced locally (82,645), while the
complete Study 1 / Study 2 / Study 9 trees live on the HTW cluster (and partly on BHT). Every
reported study is now read from its own authoritative per-fit record:

  Study 1 (main grid, k-fold, CPU + GPU)
      ``results/kfold/v1/analysis/study1/cell_scores.csv`` (the parsed-cell cache that
      ``analyze_prep_effects_kfold.py`` builds from the HTW-synced pickles; it only holds the
      97,566 expected Study 1 fits) plus ``--study1-extra`` (the foundation-model fits run on
      the BHT cluster, ``results/kfold/v1/analysis/study1_extra/*.csv``).
  Study 2 (parameter sweeps, k-fold, CPU)
      ``results/kfold/v1/analysis/study2/study2_fold_scores_htw_*.csv`` (HTW scan of every
      Study 2 fit, written by ``scripts/extract_kfold_fold_scores.py``), restricted to the nine
      CPU models; fits already counted under Study 1 (the shared ``none`` baseline at repeat 0
      on Study 1 targets) are dropped by result path so nothing is counted twice.
  Study 9 (small-n suite, k-fold, CPU)
      ``results/kfold/study9/analysis/study9_fold_times_htw_*.csv`` (HTW per-file scan).
  Study 4a (Microgel fingerprint region, single holdout, 5 seeds)
      ``results/microgel_fp_*/seed_*/stats/*.json`` (RamanBench's per-run instrumentation).
  Study 5 (dataset families, with 3b, 4b and 4c fitted on the same grid; k-fold, CPU)
      the fits of ``cluster/jobspecs/study5_v2/study5_v2_rep0_full_scope.txt`` found in the
      HTW ``kfold/v1`` tree and not already counted under Study 1 or 2, plus every fit of the
      2026-10-24 3-bag-fold refit tree (``kfold/study5_bag3``).
  Study 3c-i (replicate averaging, k-fold, CPU)
      every fit of the raw and full-matrix averaged trees (``replicate_averaging/{raw,
      averaged_fullmatrix}``).
  Study 3c-ii, Study 2's isolated groups (k-fold, CPU)
      every fit of ``cross_instrument_averaging`` / ``kfold/study2_isolated``, added only when
      their scan files are present (``--fit-times``), i.e. once those arrays are complete.

Studies 3a, 8 and 10 reuse Study 1/2 fits and add no compute. The superseded single-split runs
of the earlier Study 1 / Study 2 protocol (``results/prep_*``, ``results/pilot_prep_*``,
``results/paramabl_*``) and Study 3c-i's first averaged arm (per-target grouping,
``replicate_averaging/averaged``) are excluded and their size is given in the table note.

Times are per-fit wall-clock training time (``time_train_s`` / ``train_time_s``; for bagged
fits this covers every bag child) and inference time on the test fold (``time_infer_s`` /
``inference_time_s``). The fold-score CSVs of Studies 2 and 9 carry training time only, so
inference time comes from ``scripts/extract_fit_times.py``'s HTW scans (``--fit-times``, one CSV
per result tree), joined on result path. Fits that were overwritten by a rerun (e.g. Study 1's
2026-10-20 bag-fold rerun) are not recoverable and are not counted, so all totals are lower
bounds on the compute actually used; they also exclude queueing, retries and idle allocation.
Energy is not reported: the k-fold result files carry no energy field.

Output:
  - ``<results-root>/analysis/compute_resources.csv``          (one row per study x device)
  - ``<results-root>/analysis/compute_resources_by_model.csv`` (one row per model)
  - ``results/analysis/compute_resources.tex`` (the paper's compute table)

Standalone:
    python scripts/collect_compute_resources.py
    python scripts/collect_compute_resources.py --out-table /tmp/compute_resources.tex
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
KFOLD_ANALYSIS = REPO_ROOT / "results" / "kfold" / "v1" / "analysis"

# Result-directory framework prefix -> model key (the k-fold pipeline's AutoGluon/TabArena names).
FRAMEWORK_TO_MODEL_KEY = {
    "PLS": "PLS", "PCR": "PCR", "Ridge": "RIDGE", "KNeighbors": "KNN", "SVM": "SVM",
    "PCA-LDA": "PCALDA", "RandomForest": "RF", "XGBoost": "XGB", "LightGBM": "GBM",
    "DeepCNN": "DEEPCNN", "ReZeroNet": "REZERONET", "RamanPFN": "RAMANPFN",
    "TA-Kumo-Tabular": "KUMO-TABULAR", "TA-TabICLv2": "TABICLV2", "TA-TabPFN-3.5": "TABPFN-V3.5",
}

STUDY_ORDER = ["Study 1", "Study 2", "Study 3c-i", "Study 3c-ii", "Study 4a", "Study 5", "Study 9"]
STUDY_PROTOCOL = {
    "Study 1": r"k-fold, $1\times3$",
    "Study 2": r"k-fold, $3\times3$ / $1\times3$",
    "Study 3c-i": r"k-fold, $1\times3$",
    "Study 3c-ii": r"k-fold, $1\times3$",
    "Study 4a": "holdout, 5 seeds",
    "Study 5": r"k-fold, $1\times3$",
    "Study 9": r"k-fold, $10\times3$",
}
FIT_TIMES_DIR = REPO_ROOT / "results" / "analysis" / "fit_times"  # extract_fit_times.py output
STUDY5_JOBSPEC = REPO_ROOT / "cluster" / "jobspecs" / "study5_v2" / "study5_v2_rep0_full_scope.txt"
MODEL_TO_FRAMEWORK = {v: k for k, v in FRAMEWORK_TO_MODEL_KEY.items()}


def _framework(rel_path: pd.Series) -> pd.Series:
    return rel_path.str.split("/").str[0].str.split("_c").str[0]


def _map_models(frame: pd.DataFrame, source: str) -> pd.Series:
    models = frame["framework"].map(FRAMEWORK_TO_MODEL_KEY)
    unknown = sorted(set(frame.loc[models.isna(), "framework"]))
    if unknown:
        raise SystemExit(f"{source}: unknown framework prefix(es) {unknown}; add them to "
                         "FRAMEWORK_TO_MODEL_KEY after checking the result directory names.")
    return models


def _study1(cell_scores: Path, extra: list[Path]) -> pd.DataFrame:
    local = pd.read_csv(cell_scores, usecols=["model", "key", "rel_path", "time_train_s", "time_infer_s"])
    local["cluster"] = "HTW"
    parts = [local]
    for path in extra:
        e = pd.read_csv(path, usecols=["rel_path", "task_name", "time_train_s", "time_infer_s"]).rename(
            columns={"task_name": "key"})
        e = e[~e["rel_path"].isin(local["rel_path"])]
        e["framework"] = _framework(e["rel_path"])
        e["model"] = _map_models(e, str(path))
        e["cluster"] = "BHT"
        parts.append(e.drop(columns="framework"))
    df = pd.concat(parts, ignore_index=True).drop_duplicates("rel_path")
    df["study"] = "Study 1"
    return df


def _study2(fold_scores: list[Path], study1_paths: set[str], cpu_models: set[str]) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(p, usecols=["rel_path", "framework", "recipe", "key", "time_train_s"])
                    for p in fold_scores], ignore_index=True).drop_duplicates("rel_path")
    # The HTW extract also holds `none` fits on targets outside Study 2's scope (other studies'
    # baselines); Study 2's targets are those with at least one swept parameter variant.
    scope = set(df.loc[df["recipe"] != "none", "key"])
    n_out = int((~df["key"].isin(scope)).sum())
    df = df[df["key"].isin(scope)].drop(columns="recipe")
    print(f"Study 2: {len(scope)} targets; dropped {n_out} `none` fits on other targets")
    df["model"] = _map_models(df, "Study 2 fold scores")
    n_shared = int(df["rel_path"].isin(study1_paths).sum())
    df = df[~df["rel_path"].isin(study1_paths)]
    n_noncpu = int((~df["model"].isin(cpu_models)).sum())
    df = df[df["model"].isin(cpu_models)]
    print(f"Study 2: dropped {n_shared} fits already counted under Study 1 and {n_noncpu} "
          f"non-CPU fits outside Study 2's nine-model roster")
    # Since 2026-10-21 Study 2 is ANALYSED on repeat 0 only (user decision, all studies). The table
    # keeps every fit actually run -- that is the compute spent -- and this line reports how much of
    # it the analysis uses.
    r0 = df["rel_path"].str.split("/").str[2].str.startswith("0_")
    print(f"Study 2: of {len(df):,} fits, {int(r0.sum()):,} are repeat 0 (the analysed run; "
          f"{df.loc[r0, 'time_train_s'].sum() / 3600.0:,.1f} of {df['time_train_s'].sum() / 3600.0:,.1f} "
          f"training hours); repeats 1-2: {int((~r0).sum()):,} fits, run but not analysed")
    df["cluster"] = "HTW"
    df["study"] = "Study 2"
    return df.drop(columns="framework")


def _study9(fold_times: list[Path]) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(p, usecols=["run", "key", "rf", "time_train_s"])
                    for p in fold_times], ignore_index=True)
    df["rel_path"] = df["run"] + "/" + df["key"] + "/" + df["rf"].astype(str) + "/results.pkl"
    df = df.drop_duplicates("rel_path")
    df["framework"] = df["run"].str.split("_c").str[0]
    df["model"] = _map_models(df, "Study 9 fold times")
    df["cluster"] = "HTW"
    df["study"] = "Study 9"
    return df[["model", "key", "rel_path", "time_train_s", "cluster", "study"]]


def _load_fit_times(fit_dir: Path) -> dict[str, pd.DataFrame]:
    """Tree label -> scan of ``scripts/extract_fit_times.py`` (one CSV per HTW result tree)."""
    out = {}
    for path in sorted(fit_dir.glob("*.csv")):
        df = pd.read_csv(path)
        bad = int(df["err"].notna().sum())
        if bad:
            print(f"WARNING: {path.name}: {bad} unreadable fits (counted, contribute 0 h)")
        out[path.stem] = df
    return out


def _add_infer(df: pd.DataFrame, scan: pd.DataFrame | None, source: str) -> pd.DataFrame:
    """Join the scan's inference time on result path (the per-study CSVs lack it)."""
    if scan is None:
        print(f"WARNING: {source}: no fit-time scan, inference time left empty")
        return df.assign(time_infer_s=float("nan"))
    joined = df.merge(scan[["rel_path", "time_infer_s"]], on="rel_path", how="left", validate="one_to_one")
    n_missing = int(joined["time_infer_s"].isna().sum())
    if n_missing:
        print(f"WARNING: {source}: {n_missing} fits not in the scan (no inference time)")
    return joined


def _tree_fits(scan: pd.DataFrame, study: str, source: str) -> pd.DataFrame:
    df = scan.copy()
    df["model"] = _map_models(df, source)
    df["cluster"] = "HTW"
    df["study"] = study
    return df[["model", "key", "rel_path", "time_train_s", "time_infer_s", "cluster", "study"]]


def _study5(scans: dict[str, pd.DataFrame], jobspec: Path, counted: set[str]) -> tuple[pd.DataFrame, int]:
    """Study 5's own fits, and the number of its jobspec fits already counted under Studies 1/2."""
    js = pd.read_csv(jobspec, sep=r"\s+", header=None,
                     names=["recipe_config", "dataset", "target_idx", "model", "repeat", "fold"])
    js["framework"] = js["model"].map(MODEL_TO_FRAMEWORK)
    if js["framework"].isna().any():
        raise SystemExit(f"Study 5 jobspec: unknown models {sorted(js.loc[js.framework.isna(), 'model'].unique())}")
    js["recipe"] = js["recipe_config"].str.replace(r".*/", "", regex=True).str.replace(r"\.json$", "", regex=True)
    js["key"] = js["dataset"] + "__" + js["target_idx"].astype(str)
    js["rf"] = js["repeat"].astype(str) + "_" + js["fold"].astype(str)
    scoped = scans["kfold_v1"].merge(js[["framework", "recipe", "key", "rf"]].drop_duplicates(),
                                     on=["framework", "recipe", "key", "rf"], how="inner")
    n_shared = int(scoped["rel_path"].isin(counted).sum())
    print(f"Study 5: {len(scoped):,} of {len(js):,} jobspec fits found in kfold/v1; "
          f"{n_shared:,} already counted under Studies 1/2")
    scoped = scoped[~scoped["rel_path"].isin(counted)]
    refit = scans["kfold_study5_bag3"].assign(rel_path=lambda d: "study5_bag3/" + d["rel_path"])
    return pd.concat([_tree_fits(scoped, "Study 5", "Study 5 (kfold/v1)"),
                      _tree_fits(refit, "Study 5", "Study 5 (bag-3 refit)")], ignore_index=True), n_shared


def _flat_stats(results_root: Path, pattern: str) -> pd.DataFrame:
    rows = []
    for stats_path in sorted(results_root.glob(f"{pattern}/seed_*/stats/*.json")):
        try:
            rec = json.loads(stats_path.read_text())
        except (json.JSONDecodeError, OSError) as exc:
            print(f"  skipping unreadable {stats_path}: {exc}")
            continue
        if rec.get("model") is None:
            continue
        rows.append({"model": rec["model"], "key": rec.get("dataset"),
                     "rel_path": str(stats_path.relative_to(results_root)),
                     "time_train_s": rec.get("train_time_s"), "time_infer_s": rec.get("inference_time_s"),
                     "status": rec.get("status", "unknown")})
    return pd.DataFrame(rows)


def _summarize(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    agg = dict(n_fits=("rel_path", "size"), n_timed=("time_train_s", "count"),
               n_infer_timed=("time_infer_s", "count"),
               n_models=("model", "nunique"), n_targets=("key", "nunique"),
               train_hours=("time_train_s", lambda s: s.sum(skipna=True) / 3600.0),
               infer_hours=("time_infer_s", lambda s: s.sum(skipna=True) / 3600.0))
    by_study = df.groupby(["study", "device", "cluster"]).agg(**agg).reset_index()
    by_study["order"] = by_study["study"].map({s: i for i, s in enumerate(STUDY_ORDER)})
    by_study = by_study.sort_values(["order", "device", "cluster"], ascending=[True, False, False])
    total = df.agg({"rel_path": "size"}).rename({"rel_path": "n_fits"}).to_dict()
    total_row = {"study": "Total", "device": "", "cluster": "", "n_fits": total["n_fits"],
                 "n_timed": int(df["time_train_s"].notna().sum()),
                 "n_infer_timed": int(df["time_infer_s"].notna().sum()), "n_models": df["model"].nunique(),
                 "n_targets": df["key"].nunique(), "train_hours": df["time_train_s"].sum() / 3600.0,
                 "infer_hours": df["time_infer_s"].sum() / 3600.0}
    by_study = pd.concat([by_study.drop(columns="order"), pd.DataFrame([total_row])], ignore_index=True)
    by_model = (df.groupby(["model", "device"]).agg(**agg, studies=("study", lambda s: ", ".join(
        sorted(set(s), key=STUDY_ORDER.index)))).reset_index()
        .sort_values("train_hours", ascending=False))
    return by_study, by_model


def _write_latex_table(by_study: pd.DataFrame, by_model: pd.DataFrame, superseded: dict,
                       pending: list[str], out_path: Path,
                       display_names: dict[str, str] | None = None, study5_shared: int = 0) -> None:
    """LaTeX tables for the paper. Model keys are printed via `display_names`
    (configs/model_display_names.json, the paper's spellings, e.g. RIDGE -> Ridge, KNN -> $k$NN);
    an unmapped key fails loudly rather than leaking a raw key into the paper."""
    display_names = display_names or {}
    missing = sorted(set(by_model["model"]) - set(display_names)) if display_names else []
    if missing:
        raise SystemExit(f"No display name for model(s) {missing}; add them to "
                         "configs/model_display_names.json")
    pending_note = (f" {' and '.join(pending)} {'is' if len(pending) == 1 else 'are'} still running and not included."
                    if pending else "")
    lines = [
        r"\begin{table}[tbp]",
        r"\centering",
        r"\caption{Compute by study and device.",
        r"A fit is one (model, recipe or parameter variant, target, repeat and fold or seed) training run; "
        r"the $k$-fold studies use cross-validation (repeats $\times$ folds) and Study 4a one random 80--20 holdout split per seed (five seeds).",
        r"Only the first repeat of each $k$-fold study is analysed, but every fit that was run is counted, "
        r"including the second and third repeats of Study~2's first seven parameter groups and Study~9's later repeats.",
        r"Study 5 includes Studies 3b, 4b and 4c, which were fitted on its grid; Studies 3a and 8 reuse the fits of Studies 1 and 2 and add no compute. "
        r"A fit shared by two studies is counted once, under the lower-numbered study, so Study~5's row omits the "
        + f"{study5_shared:,d}".replace(",", "{,}")
        + r" fits it shares with Studies~1 and~2.",
        r"Hours are sums of each fit's measured wall-clock time for training (including all bag folds) and for predicting its test fold; "
        r"queueing, data loading, retries, idle allocation and fits overwritten by later reruns are excluded, so totals are lower bounds."
        + pending_note,
        f"Excluded superseded runs: {superseded['text']}.}}",
        r"\label{tab:compute_resources}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lllrrrrr}",
        r"\toprule",
        r"Study & Protocol & Device (cluster) & Models & Targets & Fits & Training h & Inference h \\",
        r"\midrule",
    ]
    for r in by_study.itertuples():
        if r.study == "Total":
            lines.append(r"\midrule")
            lines.append(f"Total & & & {r.n_models:d} & {r.n_targets:d} & {r.n_fits:,d} & "
                         f"{r.train_hours:,.1f} & {r.infer_hours:,.1f} \\\\")
            continue
        lines.append(f"{r.study} & {STUDY_PROTOCOL[r.study]} & {r.device} ({r.cluster}) & "
                     f"{r.n_models:d} & {r.n_targets:d} & {r.n_fits:,d} & {r.train_hours:,.1f} & "
                     f"{r.infer_hours:,.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""]
    lines += [
        r"\begin{table}[tbp]",
        r"\centering",
        r"\caption{Compute by model, summed over the studies in \cref{tab:compute_resources} and sorted by training hours.",
        r"Targets counts distinct (dataset, target) pairs over all studies; "
        r"inference is the median time to predict one test fold.}",
        r"\label{tab:compute_resources_by_model}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lllrrrrr}",
        r"\toprule",
        r"Model & Device & Studies & Targets & Fits & Training h & Inference h & Median inference (s) \\",
        r"\midrule",
    ]
    for r in by_model.itertuples():
        studies = r.studies.replace("Study ", "")
        lines.append(f"{display_names.get(r.model, r.model)} & {r.device} & {studies} & {r.n_targets:d} & {r.n_fits:,d} & "
                     f"{r.train_hours:,.1f} & {r.infer_hours:,.1f} & {r.median_infer_s:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"]
    out_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-root", default=str(REPO_ROOT / "results"))
    parser.add_argument("--cpu-only", default=str(REPO_ROOT / "configs" / "models" / "cpu_only.json"))
    parser.add_argument("--study1-cells", default=str(KFOLD_ANALYSIS / "study1" / "cell_scores.csv"))
    parser.add_argument("--study1-extra", nargs="*",
                        default=sorted(str(p) for p in (KFOLD_ANALYSIS / "study1_extra").glob("*.csv")))
    parser.add_argument("--study2-fold-scores", nargs="*",
                        default=sorted(str(p) for p in (KFOLD_ANALYSIS / "study2").glob(
                            "study2_fold_scores_htw_*.csv"))[-1:])
    parser.add_argument("--study9-fold-times", nargs="*",
                        default=sorted(str(p) for p in (REPO_ROOT / "results" / "kfold" / "study9"
                                                        / "analysis").glob("study9_fold_times_htw_*.csv"))[-1:])
    parser.add_argument("--fit-times", default=str(FIT_TIMES_DIR),
                        help="directory of scripts/extract_fit_times.py scans, one CSV per HTW tree")
    parser.add_argument("--study5-jobspec", default=str(STUDY5_JOBSPEC))
    parser.add_argument("--display-names", default=str(REPO_ROOT / "configs" / "model_display_names.json"),
                        help="Model key -> paper label map used in the LaTeX output.")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--out-table", default=str(REPO_ROOT / "results" / "analysis" / "compute_resources.tex"))
    args = parser.parse_args()

    results_root = Path(args.results_root)
    out_dir = Path(args.out_dir) if args.out_dir else results_root / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    cpu_models = set(json.loads(Path(args.cpu_only).read_text()))
    for name in ("study2_fold_scores", "study9_fold_times"):
        if not getattr(args, name):
            raise SystemExit(f"--{name.replace('_', '-')}: no input file found")
    scans = _load_fit_times(Path(args.fit_times))
    required = ["kfold_v1", "kfold_study9", "kfold_study5_bag3", "replicate_averaging_raw",
                "replicate_averaging_averaged_fullmatrix", "replicate_averaging_averaged"]
    absent = [t for t in required if t not in scans]
    if absent:
        raise SystemExit(f"--fit-times {args.fit_times}: missing scans {absent} "
                         "(run scripts/extract_fit_times.py on HTW and copy the CSVs here)")

    s1 = _study1(Path(args.study1_cells), [Path(p) for p in args.study1_extra])
    s2 = _study2([Path(p) for p in args.study2_fold_scores], set(s1["rel_path"]), cpu_models)
    s2 = _add_infer(s2, scans["kfold_v1"], "Study 2")
    pending = []
    if "kfold_study2_isolated" in scans:
        iso = _tree_fits(scans["kfold_study2_isolated"].assign(
            rel_path=lambda d: "study2_isolated/" + d["rel_path"]), "Study 2", "Study 2 isolated groups")
        s2 = pd.concat([s2, iso], ignore_index=True)
    else:
        pending.append(r"Study~2's isolated-method groups")
    s9 = _add_infer(_study9([Path(p) for p in args.study9_fold_times]), scans["kfold_study9"], "Study 9")
    s4a = _flat_stats(results_root, "microgel_fp_*").assign(cluster="HTW", study="Study 4a")
    # One target in two input representations (global / fingerprint): count it once.
    s4a["key"] = s4a["key"].str.replace(r"_(global|fingerprint)_", "_", regex=True)
    s4a["key"] = s4a["key"].str.replace(r"_(\d+)$", r"__\1", regex=True)  # k-fold key form
    s5, s5_shared = _study5(scans, Path(args.study5_jobspec), set(s1["rel_path"]) | set(s2["rel_path"]))
    s3ci = pd.concat([
        _tree_fits(scans[t].assign(rel_path=lambda d, t=t: f"{t}/" + d["rel_path"]), "Study 3c-i", t)
        for t in ("replicate_averaging_raw", "replicate_averaging_averaged_fullmatrix")], ignore_index=True)
    parts = [s1, s2, s3ci, s4a.drop(columns="status"), s5, s9]
    if "cross_instrument_averaging" in scans:
        parts.append(_tree_fits(scans["cross_instrument_averaging"].assign(
            rel_path=lambda d: "xinstr/" + d["rel_path"]), "Study 3c-ii", "Study 3c-ii"))
    else:
        pending.insert(0, "Study 3c-ii")

    superseded = pd.concat([_flat_stats(results_root, pat)
                            for pat in ("prep_*", "pilot_prep_*", "paramabl_*")], ignore_index=True)
    first_avg = scans["replicate_averaging_averaged"]
    superseded_summary = {"text": (
        f"single-split runs of an earlier protocol ({len(superseded):,d} fits, "
        f"{superseded['time_train_s'].sum() / 3600.0:,.0f}~h training) and Study~3c-i's first averaged arm, "
        f"which grouped replicates by the modelled target only ({len(first_avg):,d} fits, "
        f"{first_avg['time_train_s'].sum() / 3600.0:,.0f}~h)")}

    df = pd.concat(parts, ignore_index=True)
    df["device"] = df["model"].map(lambda m: "CPU" if m in cpu_models else "GPU")
    for col in ("time_train_s", "time_infer_s"):
        missing = df.groupby("study")[col].apply(lambda s: int(s.isna().sum()))
        if missing.any():
            print(f"WARNING: fits without {col} (counted, contribute 0 h): {missing[missing > 0].to_dict()}")
    print(f"Excluded superseded runs: {superseded_summary['text']}")

    by_study, by_model = _summarize(df)
    by_model["median_infer_s"] = by_model["model"].map(df.groupby("model")["time_infer_s"].median())
    by_study.to_csv(out_dir / "compute_resources.csv", index=False)
    by_model.to_csv(out_dir / "compute_resources_by_model.csv", index=False)

    out_table = Path(args.out_table)
    out_table.parent.mkdir(parents=True, exist_ok=True)
    display_names = {k: v for k, v in json.loads(Path(args.display_names).read_text()).items()
                     if not k.startswith("_")}
    _write_latex_table(by_study, by_model, superseded_summary, pending, out_table, display_names,
                       study5_shared=s5_shared)
    print(by_study.to_string(index=False))
    print(by_model.to_string(index=False))
    print(f"Wrote {out_dir / 'compute_resources.csv'}, {out_dir / 'compute_resources_by_model.csv'} "
          f"and {out_table}")


if __name__ == "__main__":
    main()
