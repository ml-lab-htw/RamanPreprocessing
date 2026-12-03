"""The main benchmark of this study: the RamanBench v1 target list through the funnel in
``configs/datasets/benchmark_funnel.json``.

Steps, in this order, each applied to what the previous ones left:
  1. datasets the provider had preprocessed (``provider_preprocessed``), excluded from the benchmark
     and from the small-data ablation
  2. trivial, 3. not learnable: RamanBench v1's own exclusions (``target_list.json`` ->
     ``excluded``); elapsed time as target (``time_h``) counts as not learnable
  4. tiny: targets with fewer than ``min_labelled`` labelled spectra (counted from raman_data for
     datasets whose loader reports missing labels, else the dataset's spectra) -> small-data ablation

Outputs (``--out-dir``):
  funnel.csv            one row per step: removed and left datasets/targets, per task type
  targets.csv           one row per v1 target: task type, spectra, labelled spectra, the step
                        that removed it (empty: in the benchmark)
  benchmark.json        {"classification"|"regression": {dataset: [target indices]}}
  tiny.json             small-data ablation: the tiny targets that pass steps 1-3

    python scripts/build_benchmark_funnel.py --out-dir results/benchmark_funnel
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
TASKS = ("classification", "regression")


def labelled_counts(datasets: list[str]) -> dict[tuple[str, int], int]:
    """Labelled spectra per (dataset, target) for datasets whose loader reports missing labels."""
    import raman_data
    from raman_data import datasets as D

    out = {}
    todo = [d for d in datasets if D.get_dataset_info(d).has_missing_labels]
    for i, d in enumerate(todo, 1):
        y = np.asarray(raman_data.raman_data(d).targets, dtype=float)
        y = y.reshape(len(y), -1)
        for t, n in enumerate((~np.isnan(y)).sum(0)):
            out[(d, t)] = int(n)
        print(f"[{i}/{len(todo)}] {d}: labelled per target {(~np.isnan(y)).sum(0).tolist()}", flush=True)
    return out


def funnel(T: pd.DataFrame) -> pd.DataFrame:
    """Removed and left counts per step; ``T.step`` names the step that removed a target."""
    order = ["provider_preprocessed", "trivial", "not_learnable", "tiny"]
    rows, left = [], T
    rows.append({"step": "ramanbench_v1", **counts(T, "left"), **counts(T.iloc[:0], "removed")})
    for s in order:
        rem = left[left.step == s]
        left = left[left.step != s]
        gone = rem[~rem.dataset.isin(left.dataset)]  # datasets with no target left
        rows.append({"step": s, **counts(left, "left"), **counts(rem, "removed"),
                     "removed_datasets": gone.dataset.nunique()})
    return pd.DataFrame(rows)


def counts(S: pd.DataFrame, prefix: str) -> dict:
    r = {f"{prefix}_datasets": S.dataset.nunique(), f"{prefix}_targets": len(S)}
    for t in TASKS:
        s = S[S.task_type == t]
        r[f"{prefix}_{t}_datasets"], r[f"{prefix}_{t}_targets"] = s.dataset.nunique(), len(s)
    return r


def as_json(S: pd.DataFrame) -> dict:
    return {t: {d: sorted(g.target_idx.tolist()) for d, g in S[S.task_type == t].groupby("dataset")} for t in TASKS}


def assign_steps(T: pd.DataFrame, cfg: dict, labelled: dict) -> pd.Series:
    reason = T.exclusion_reason.fillna("")
    step = pd.Series("", index=T.index)
    step[T.dataset.isin(cfg["provider_preprocessed"])] = "provider_preprocessed"
    step[(step == "") & (reason == "trivial")] = "trivial"
    step[(step == "") & (reason == "not_learnable")] = "not_learnable"
    assert (T[(step == "") & T.excluded].target_name == "time_h").all(), "unexpected v1 exclusion"
    step[(step == "") & T.excluded] = "not_learnable"
    # subject-structured targets that are not learnable on subject-grouped folds
    step[(step == "") & T.dataset.isin(cfg.get("not_learnable_grouped", {}))] = "not_learnable"
    few = np.array([labelled.get((d, t), n) < cfg["min_labelled"] for d, t, n in zip(T.dataset, T.target_idx, T.num_instances)])
    step[(step == "") & few] = "tiny"
    return step


def latex_table(F: pd.DataFrame, steps: dict) -> str:
    """Tabular of tab:benchmark_funnel: one row per step with the datasets and targets it removes and
    what is left, per task type."""
    # a step marked in_benchmark removes nothing (the small-data targets)
    F = F[[not steps[k].get("in_benchmark") for k in F.step]].fillna(0)
    rows = []
    for r in F.itertuples():
        s = steps[r.step]
        crit = s["criterion"]
        if "ablation" in s:
            crit += f"\\newline\\emph{{$\\rightarrow$ {s['ablation']} (\\cref{{{s['ref']}}})}}"
        removed = "-- & --" if r.step == "ramanbench_v1" else f"{int(r.removed_datasets)} & {int(r.removed_targets)}"
        rows.append(f"{s['name']} & {crit} & {removed} & {int(r.left_datasets)} & {int(r.left_targets)} & "
                    f"{int(r.left_classification_targets)} & {int(r.left_regression_targets)} \\\\")
    last = F.iloc[-1]
    total = (f"\\textbf{{Main benchmark}} & & & & \\textbf{{{int(last.left_datasets)}}} & "
             f"\\textbf{{{int(last.left_targets)}}} & \\textbf{{{int(last.left_classification_targets)}}} & "
             f"\\textbf{{{int(last.left_regression_targets)}}} \\\\")
    head = ("\\begin{tabularx}{\\textwidth}{l>{\\raggedright\\arraybackslash}Xrrrrrr}\n\\toprule\n"
            " & & \\multicolumn{2}{c}{Removed} & \\multicolumn{4}{c}{Remaining} \\\\\n"
            "\\cmidrule(lr){3-4}\\cmidrule(l){5-8}\n"
            "Step & Criterion & Datasets & Targets & Datasets & Targets & Class. & Regr. \\\\\n\\midrule\n")
    return head + "\n\\addlinespace\n".join(rows) + "\n\\midrule\n" + total + "\n\\bottomrule\n\\end{tabularx}\n"


def excluded_table(T: pd.DataFrame, steps: dict) -> str:
    """Tabular of tab:excluded_targets (ESI): per step, the targets it removes, as dataset ids with the
    target names of multi-target datasets in parentheses."""
    T = T.assign(step=T.step.fillna(""))
    n_targets = T.groupby("dataset").size()
    rows = []
    for key, s in steps.items():
        g = T[T.step == key]
        if g.empty or s.get("in_benchmark"):
            continue
        items = []
        for d, h in g.groupby("dataset", sort=True):
            name = "\\texttt{" + d.replace("_", "\\_") + "}"
            if n_targets[d] > 1:
                tn = ["elapsed time" if t == "time_h" else t for t in h.target_name]
                name += " (" + ", ".join(x.replace("_", "\\_").replace("%", "\\%") for x in tn) + ")"
            items.append(name)
        rows.append(f"{s['name']} & {len(g)} & {'; '.join(items)} \\\\")
    return ("\\begin{tabularx}{\\textwidth}{lr>{\\raggedright\\arraybackslash}X}\n\\toprule\n"
            "Step & Targets & Datasets (targets of multi-target datasets) \\\\\n\\midrule\n"
            + "\n\\addlinespace\n".join(rows) + "\n\\bottomrule\n\\end{tabularx}\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "configs/datasets/benchmark_funnel.json")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--table", type=Path, default=None,
                    help="Also write the LaTeX table of the funnel (tab:benchmark_funnel) here")
    ap.add_argument("--excluded-table", type=Path, default=None,
                    help="Also write the LaTeX list of excluded targets per step (tab:excluded_targets) here")
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    T = pd.DataFrame(json.loads((REPO_ROOT / cfg["target_list"]).read_text()))
    cls = set(json.loads((REPO_ROOT / cfg["classification_datasets"]).read_text()))
    T["task_type"] = np.where(T.dataset.isin(cls), "classification", "regression")
    assert set(cfg["provider_preprocessed"]) <= set(T.dataset), sorted(set(cfg["provider_preprocessed"]) - set(T.dataset))

    labelled = labelled_counts(sorted(T.dataset.unique()))
    T["n_labelled"] = [labelled.get((d, t), n) for d, t, n in zip(T.dataset, T.target_idx, T.num_instances)]
    T["step"] = assign_steps(T, cfg, labelled)

    a.out_dir.mkdir(parents=True, exist_ok=True)
    F = funnel(T)
    F.to_csv(a.out_dir / "funnel.csv", index=False)
    if a.table is not None:
        a.table.write_text(latex_table(F, cfg["steps"]))
        print(f"-> {a.table}", flush=True)
    if a.excluded_table is not None:
        a.excluded_table.write_text(excluded_table(T, cfg["steps"]))
        print(f"-> {a.excluded_table}", flush=True)
    T[["dataset", "target_idx", "target_name", "task_type", "num_instances", "n_labelled", "step"]].rename(
        columns={"num_instances": "n_spectra"}).to_csv(a.out_dir / "targets.csv", index=False)
    (a.out_dir / "benchmark.json").write_text(json.dumps(as_json(T[T.step == ""]), indent=1))
    (a.out_dir / "tiny.json").write_text(json.dumps(as_json(T[T.step == "tiny"]), indent=1))
    cols = ["step", "removed_datasets", "removed_targets", "left_datasets", "left_targets",
            "left_classification_datasets", "left_classification_targets", "left_regression_datasets",
            "left_regression_targets"]
    print(F[cols].fillna(0).astype({c: int for c in cols[1:]}).to_string(index=False))
    b = T[T.step == ""]
    print(f"Benchmark: {b.dataset.nunique()} datasets, {len(b)} targets "
          f"({(b.task_type == 'classification').sum()} classification, {(b.task_type == 'regression').sum()} regression) "
          f"-> {a.out_dir}", flush=True)


if __name__ == "__main__":
    main()
