#!/usr/bin/env python
"""Extract one row per Pipeline-B ``results.pkl`` (per-fold score + protocol fields) to a CSV.

Why this exists: the Study 2 parameter-calibration tree is ~100k result pickles (~110-130 GB,
mostly the linear models' stored OOF predictions) and lives complete only on the HTW cluster.
Syncing it to a laptop is not practical (measured 2026-10-21: ~11.5 MB/s, ~3 h, would fill the
local disk to ~95%). The analyses only need a handful of scalars per pickle, so this script runs
where the pickles are and writes a small CSV that ``analyze_kfold_param_ablation.py`` and
``analyze_param_hpo_generalization.py`` read via ``--fold-scores`` -- the same pattern as Study
1's ``analyze_prep_effects_kfold.py --extra-cell-scores``.

Scope is config-driven: every recipe directory whose ``__recipe_<variant>`` suffix is a Study 2
variant (``configs/param_ablation`` via ``analyze_param_ablation._variants``) plus ``none``
(every framework -- out-of-scope models are filtered at analysis time, not here).

Columns: rel_path, mtime, framework, recipe, key, repeat, fold, problem_type, metric,
metric_error, score (native metric: ROC AUC / log loss / RMSE), n_bag_folds (fitted bag
children, counted exactly as analyze_prep_effects_kfold._load_cell does), time_limit,
time_train_s, num_samples (training rows), constant_prediction, err, config (``c1`` for the
default, ``r<i>`` for a random-search config) and val_score (the native metric of the bagged
out-of-fold predictions on the training fold, used to select a random-search config without
touching the test fold).

``--prediction-metrics`` adds metrics recomputed from the stored predictions: n_test and n_val
(test-fold and out-of-fold rows; the cheap check of which cells were fitted on a subsample), and
for classification balanced_accuracy, brier (multiclass Brier score), ece (top-label expected
calibration error, 15 equal-width bins), val_balanced_accuracy (balanced accuracy of the out-of-fold
predictions on the training fold, for selection rules), log_loss / val_log_loss (raw log loss of the test / out-of-fold
probabilities, for binary as well as multiclass tasks), temperature (one softmax temperature fitted on the
out-of-fold training predictions by log loss) and log_loss_ts / val_log_loss_ts (log loss after
applying that temperature to the test / out-of-fold probabilities).

``--recipes`` replaces that default scope with an explicit recipe list (then the Study 2 config
dir is never read, so the script also runs from a bare copy), and ``--repeats`` keeps only the
listed outer CV repeats (path component ``<repeat>_<fold>``). Study 9 (tiny datasets) uses both:
its tree holds 10 repeats, of which only repeat 0 is analysed (docs/studies.md (Analysis conventions)).

Read-only: never writes into the data root.

    python scripts/extract_kfold_fold_scores.py --data-root results/kfold/v1/data \
        --out results/kfold/v1/analysis/study2_fold_scores.csv --workers 8
    python scripts/extract_kfold_fold_scores.py --data-root results/kfold/study9/data \
        --recipes none sg ... --repeats 0 --out study9_fold_scores.csv --workers 4
"""
from __future__ import annotations

import argparse
import csv
import gzip
import os
import pickle
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

_RUN_DIR_RE = re.compile(r"^(?P<framework>.+)_(?P<config>[cr]\d+)_BAG_L\d+__recipe_(?P<recipe>.+)$")
COLUMNS = ["rel_path", "mtime", "framework", "recipe", "key", "repeat", "fold", "problem_type",
           "metric", "metric_error", "score", "n_bag_folds", "time_limit", "time_train_s",
           "num_samples", "constant_prediction", "err", "config", "val_score"]
PRED_COLUMNS = ["n_test", "n_val", "balanced_accuracy", "val_balanced_accuracy", "brier", "ece", "log_loss", "val_log_loss",
                "temperature", "log_loss_ts", "val_log_loss_ts"]


def _get(d, *path):
    for p in path:
        if not isinstance(d, dict):
            return None
        d = d.get(p)
    return d


def _constant_prediction(result: dict) -> bool:
    """Same rule as analyze_prep_effects_kfold._constant_prediction (kept inline so this
    script runs on the cluster without that module's Study 1 jobspec imports)."""
    preds = (result.get("simulation_artifacts") or {}).get("pred_proba_dict_test") or {}
    if not preds:
        return False
    pred = np.asarray(next(iter(preds.values())), dtype=float)
    if pred.size == 0:
        return False
    if result["problem_type"] == "regression":
        return float(pred.std()) <= 1e-9 * max(float(np.abs(pred).max()), 1.0)
    labels = (pred > 0.5).astype(int) if pred.ndim == 1 else pred.argmax(axis=1)
    return np.unique(labels).size == 1


def _native_score(metric: str, y, pred) -> float | None:
    """ROC AUC / log loss / RMSE of stored predictions (labels as stored, i.e. 0..k-1)."""
    from sklearn.metrics import log_loss, roc_auc_score

    y = np.asarray(y)
    pred = np.asarray(pred, dtype=float)
    if y.size == 0 or pred.size == 0:
        return None
    if metric == "rmse":
        return float(np.sqrt(np.mean((pred.ravel() - y.astype(float).ravel()) ** 2)))
    if metric == "roc_auc":
        return float(roc_auc_score(y, pred if pred.ndim == 1 else pred[:, 1]))
    if metric == "log_loss":
        return float(log_loss(y, pred, labels=np.arange(pred.shape[1])))
    return None


def _val_score(result: dict) -> float | None:
    """tabarena's own ``metric_error_val`` (ROC AUC flipped back), else recomputed from the stored
    out-of-fold predictions."""
    if result.get("metric_error_val") is not None:
        err = float(result["metric_error_val"])
        return 1.0 - err if result["metric"] == "roc_auc" else err
    sa = result.get("simulation_artifacts") or {}
    preds = sa.get("pred_proba_dict_val") or {}
    if not preds or sa.get("y_val") is None:
        return None
    return _native_score(result["metric"], sa["y_val"], next(iter(preds.values())))


def _as_proba(pred) -> np.ndarray:
    p = np.asarray(pred, dtype=float)
    if p.ndim == 1:  # binary: probability of class 1
        p = np.column_stack([1.0 - p, p])
    return np.clip(p, 1e-15, 1.0)


def _scaled(p: np.ndarray, t: float) -> np.ndarray:
    z = np.log(p) / t
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _nll(p: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1.0))))


def _prediction_metrics(result: dict) -> dict:
    from scipy.optimize import minimize_scalar
    from sklearn.metrics import balanced_accuracy_score

    sa = result.get("simulation_artifacts") or {}
    test = next(iter((sa.get("pred_proba_dict_test") or {}).values()), None)
    val = next(iter((sa.get("pred_proba_dict_val") or {}).values()), None)
    y_test, y_val = sa.get("y_test"), sa.get("y_val")
    out = {"n_test": None if y_test is None else len(y_test),
           "n_val": None if y_val is None else len(y_val)}
    if result["problem_type"] == "regression" or test is None or y_test is None:
        return out
    p, y = _as_proba(test), np.asarray(y_test).astype(int)
    onehot = np.eye(p.shape[1])[y]
    conf, pred = p.max(axis=1), p.argmax(axis=1)
    bins = np.minimum((conf * 15).astype(int), 14)
    ece = sum(abs(np.mean(pred[bins == b] == y[bins == b]) - conf[bins == b].mean()) * np.mean(bins == b)
              for b in range(15) if np.any(bins == b))
    out.update({"balanced_accuracy": float(balanced_accuracy_score(y, pred)),
                "brier": float(np.mean(((p / p.sum(axis=1, keepdims=True)) - onehot) ** 2) * p.shape[1]),
                "ece": float(ece),
                "log_loss": _nll(p / p.sum(axis=1, keepdims=True), y)})
    if val is not None and y_val is not None:
        pv, yv = _as_proba(val), np.asarray(y_val).astype(int)
        out["val_log_loss"] = _nll(pv / pv.sum(axis=1, keepdims=True), yv)
        out["val_balanced_accuracy"] = float(balanced_accuracy_score(yv, pv.argmax(axis=1)))
        res = minimize_scalar(lambda lt: _nll(_scaled(pv, np.exp(lt)), yv), bounds=(-3.0, 3.0),
                              method="bounded")
        t = float(np.exp(res.x))
        out.update({"temperature": t, "log_loss_ts": _nll(_scaled(p, t), y),
                    "val_log_loss_ts": _nll(_scaled(pv, t), yv)})
    return out


def _time_limit(mm: dict):
    for path in (("info", "ag_args_fit", "max_time_limit"),
                 ("hyperparameters", "ag_args_ensemble", "ag_args_fit", "max_time_limit"),
                 ("model_hyperparameters", "ag_args_ensemble", "ag.max_time_limit")):
        value = _get(mm, *path)
        if value is not None:
            return value
    return None


def extract_one(args: tuple) -> dict:
    data_root, rel_path, *rest = args
    with_pred = bool(rest and rest[0])
    run, key, repeat_fold, _ = rel_path.split("/")
    m = _RUN_DIR_RE.match(run)
    repeat, fold = (int(x) for x in repeat_fold.split("_"))
    abs_path = os.path.join(data_root, rel_path)
    row = {"rel_path": rel_path, "mtime": os.path.getmtime(abs_path),
           "framework": m.group("framework"), "recipe": m.group("recipe"), "key": key,
           "repeat": repeat, "fold": fold, "config": m.group("config")}
    try:
        with gzip.open(abs_path, "rb") as f:
            r = pickle.load(f)
    except Exception as exc:  # noqa: BLE001 -- recorded, analysis decides
        row["err"] = repr(exc)[:120]
        return row
    if r["task_metadata"]["name"] != key:
        row["err"] = f"task name {r['task_metadata']['name']!r} != path key"
    error = float(r["metric_error"])
    bag_info = (r.get("simulation_artifacts") or {}).get("bag_info") or {}
    mm = r.get("method_metadata") or {}
    row.update({
        "problem_type": r["problem_type"], "metric": r["metric"], "metric_error": error,
        # tabarena reports every metric as an error; ROC AUC is the one flipped.
        "score": 1.0 - error if r["metric"] == "roc_auc" else error,
        "n_bag_folds": len(bag_info.get("val_idx_per_child") or []) or None,
        "time_limit": _time_limit(mm), "time_train_s": r.get("time_train_s"),
        # Training rows of the fitted model: equal per-fold sizes across two runs are the
        # cheap split-identity check (a changed split or subsampling shows up here).
        "num_samples": _get(mm, "info", "num_samples"),
        "constant_prediction": _constant_prediction(r),
        "val_score": _val_score(r),
    })
    if with_pred:
        try:
            row.update(_prediction_metrics(r))
        except Exception as exc:  # noqa: BLE001
            row["err"] = (row.get("err") or "") + f" pred-metrics: {exc!r}"[:120]
    return row


def list_result_files(data_root: Path, recipes: set[str], repeats: set[int] | None = None
                      ) -> list[str]:
    rel = []
    for run_dir in sorted(os.listdir(data_root)):
        m = _RUN_DIR_RE.match(run_dir)
        if not m or (recipes is not None and m.group("recipe") not in recipes):
            continue
        for key in sorted(os.listdir(data_root / run_dir)):
            key_dir = data_root / run_dir / key
            if not key_dir.is_dir():
                continue
            for rf in sorted(os.listdir(key_dir)):
                if repeats is not None and int(rf.split("_")[0]) not in repeats:
                    continue
                if (key_dir / rf / "results.pkl").is_file():
                    rel.append(f"{run_dir}/{key}/{rf}/results.pkl")
    return rel


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--config-dir", default=str(REPO_ROOT / "configs" / "param_ablation"))
    ap.add_argument("--variant-prefix", default="paramabl_")
    ap.add_argument("--extra-recipes", nargs="*", default=["none"])
    ap.add_argument("--recipes", nargs="+", default=None,
                    help="Explicit recipe list ('all': every recipe directory); replaces the Study 2 variants + --extra-recipes scope.")
    ap.add_argument("--repeats", nargs="+", type=int, default=None,
                    help="Keep only these outer CV repeats (default: all on disk).")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--prediction-metrics", action="store_true",
                    help="Also recompute n_test/n_val, balanced accuracy, Brier, ECE and "
                         "temperature-scaled log loss from the stored predictions.")
    ap.add_argument("--classification-only", action="store_true",
                    help="Keep only task keys of classification datasets (configs/dataset_metadata.json).")
    ap.add_argument("--keys", nargs="+", default=None,
                    help="Keep only these task keys (e.g. mlrod__0).")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    if args.recipes == ["all"]:
        recipes = None
    elif args.recipes:
        recipes = set(args.recipes)
    else:
        from analyze_param_ablation import _variants
        recipes = (set(_variants(Path(args.config_dir), args.variant_prefix)["variant"])
                   | set(args.extra_recipes))
    repeats = set(args.repeats) if args.repeats is not None else None
    files = list_result_files(data_root, recipes, repeats)
    if args.keys:
        keys = set(args.keys)
        files = [f for f in files if f.split("/")[1] in keys]
    if args.classification_only:
        import json
        meta = json.loads((REPO_ROOT / "configs" / "dataset_metadata.json").read_text())
        cls = {d for d, m in meta.items() if m.get("task_type") == "Classification"}
        files = [f for f in files if f.split("/")[1].rsplit("__", 1)[0] in cls]
    print(f"{len(files)} result files across {'all' if recipes is None else len(recipes)} recipes, repeats "
          f"{sorted(repeats) if repeats is not None else 'all'}", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out + ".partial"
    with Pool(args.workers) as pool, open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS + (PRED_COLUMNS if args.prediction_metrics else []))
        w.writeheader()
        for i, row in enumerate(pool.imap(extract_one, [(str(data_root), p, args.prediction_metrics) for p in files],
                                          chunksize=100)):
            w.writerow(row)
            if i % 10000 == 0:
                print(i, flush=True)
    os.replace(tmp, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
