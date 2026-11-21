#!/usr/bin/env python3
"""Recipe configs and jobspecs for the design-check refits.

Three arms, each a variant of the main grid (same cells, folds, bag folds and time limit):

A  tuned models. PLS, PCR and PCA-LDA choose the number of components (PLS also autoscaling) and
   ridge its penalty by 5-fold inner CV on the training data (``n_components="cv"`` /
   ``alpha="cv"``); the SVM is tuned by random search over 10 configs of its RamanBench search
   space (config indices 1-10, selected afterwards on the bagged validation score). 23 recipes,
   100 targets.
B  preprocessing parameters in physical units, reference spacing 1 cm^-1 (the median spacing of
   the 42 datasets, so the defaults are the 1 cm^-1 values). Whittaker penalties scale with
   (h0/h)^4, Savitzky-Golay windows with h0/h, the wavelet level with log2(h0/h); cosmic-ray
   removal stays in channels. 14 recipes on the datasets whose spacing is not 1 cm^-1, all models.
   airPLS uses the reference weight update here as well.
C  airPLS with the reference weight update of Zhang et al.'s code (``airpls_snv``,
   ``prep_ensemble``), all datasets and models.
G  subject-grouped outer folds for the six classification datasets whose original sources ship
   subject IDs that the HF mirror drops (``scripts/audit_split_groups.py``): the unchanged
   Study 1 cells, run with ``NO_MIRROR=1`` so the folds keep each subject on one side.

Writes ``configs/revision/{tuned_ncomp,tuned_alpha,airpls_ref,physical/<dataset>}/<recipe>.json``
and ``cluster/jobspecs/revision/<arm>_{cpu,gpu}.txt`` (``A_svm_cpu`` needs ``NUM_RANDOM_CONFIGS=10``,
``G_*`` needs ``NO_MIRROR=1``).

    python scripts/generate_revision_configs.py --study1-cpu <study1 cpu jobspec> --study1-gpu <gpu jobspec>
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RECIPE_DIR = REPO_ROOT / "configs" / "preprocessing_ablation_dl"
OUT_CONFIGS = REPO_ROOT / "configs" / "revision"
OUT_JOBSPECS = REPO_ROOT / "cluster" / "jobspecs" / "revision"

REFERENCE_SPACING = 1.0  # cm^-1
# Axis problems found in the review: head_neck_cancer is on a wavelength axis (789-910 nm at
# 0.12 nm, 785 nm excitation), about 1.66 cm^-1 per channel; the two serum_* datasets have
# channel-index axes with no known spacing and keep the defaults.
SPACING_OVERRIDES = {"head_neck_cancer": 1.66}
NO_PHYSICAL_AXIS = {"serum_alzheimer_disease", "serum_prostate_cancer"}

PHYSICAL_RECIPES = ["all", "airpls_snv", "arpls_snv", "bc", "bc_sg", "bc_sg_msc", "bc_sg_snv", "bc_snv",
                    "sg", "sg_d1_snv", "sg_d2_snv", "sg_rubberband_snv", "wavelet_bc_snv", "prep_ensemble"]
AIRPLS_RECIPES = ["airpls_snv", "prep_ensemble"]
NCOMP_MODELS = {"PLS", "PCR", "PCALDA"}
ALPHA_MODELS = {"RIDGE"}
RANDOM_SEARCH_MODELS = {"SVM"}
SUBJECT_GROUPED = {"alzheimer", "parkinson", "covid19_salvia", "comfile_stroke",
                   "serum_alzheimer_disease", "serum_prostate_cancer"}
N_RANDOM_CONFIGS = 10

# RamanBench defaults (raman_bench/preprocessing/mixin.py, v1.3.0).
DEFAULTS = {"prep_bl_lam": 1e5, "prep_airpls_lam": 1e5, "prep_arpls_lam": 1e5,
            "prep_denoise_wl": 9, "prep_denoise_po": 3, "prep_deriv_wl": 11, "prep_deriv_po": 2,
            "prep_wavelet_level": 4}
WAVELET_FILTER_LENGTH = 14  # sym7


def _odd_window(w0: int, factor: float, polyorder: int) -> int:
    w = max(int(round(w0 * factor)), polyorder + 2)
    return w if w % 2 == 1 else w + 1


def physical_params(cfg: dict, spacing: float, n_features: int) -> dict:
    """``preprocessing_params`` for one recipe on a dataset with the given spacing."""
    factor = REFERENCE_SPACING / spacing
    steps = {k for k, v in cfg.get("preprocessing", {}).items() if v}
    params = dict(cfg.get("preprocessing_params", {}))
    ensemble = params.get("prep_ensemble_enabled", False)
    if "baseline_correction" in steps:
        params["prep_bl_lam"] = DEFAULTS["prep_bl_lam"] * factor ** 4
    if "airpls" in steps or ensemble:
        params["prep_airpls_lam"] = DEFAULTS["prep_airpls_lam"] * factor ** 4
        params["prep_airpls_reference_update"] = True
    if "arpls" in steps:
        params["prep_arpls_lam"] = DEFAULTS["prep_arpls_lam"] * factor ** 4
    if "denoising" in steps:
        po = params.get("prep_denoise_po", DEFAULTS["prep_denoise_po"])
        params["prep_denoise_wl"] = _odd_window(params.get("prep_denoise_wl", DEFAULTS["prep_denoise_wl"]), factor, po)
    if "derivative" in steps:
        po = params.get("prep_deriv_po", DEFAULTS["prep_deriv_po"])
        params["prep_deriv_wl"] = _odd_window(params.get("prep_deriv_wl", DEFAULTS["prep_deriv_wl"]), factor, po)
    if "wavelet_denoise" in steps:
        max_level = max(1, int(math.floor(math.log2(n_features / (WAVELET_FILTER_LENGTH - 1)))))
        level = DEFAULTS["prep_wavelet_level"] + int(round(math.log2(factor)))
        params["prep_wavelet_level"] = int(min(max(level, 1), max_level))
    return params


def _write(path: Path, cfg: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=4) + "\n")
    return str(path.relative_to(REPO_ROOT))


def _with_params(cfg: dict, extra: dict) -> dict:
    out = copy.deepcopy(cfg)
    out["preprocessing_params"] = {**out.get("preprocessing_params", {}), **extra}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study1-cpu", required=True, help="Study 1 CPU jobspec (build_kfold_jobspecs_study1.py)")
    ap.add_argument("--study1-gpu", required=True, help="Study 1 GPU jobspec")
    ap.add_argument("--dataset-metadata", default=str(REPO_ROOT / "configs" / "dataset_metadata.json"))
    args = ap.parse_args()

    metadata = json.loads(Path(args.dataset_metadata).read_text())
    recipes = {p.stem: json.loads(p.read_text()) for p in RECIPE_DIR.glob("*.json")}

    tuned_ncomp = {r: _write(OUT_CONFIGS / "tuned_ncomp" / f"{r}.json", _with_params(c, {"n_components": "cv"}))
                   for r, c in recipes.items()}
    tuned_alpha = {r: _write(OUT_CONFIGS / "tuned_alpha" / f"{r}.json", _with_params(c, {"alpha": "cv"}))
                   for r, c in recipes.items()}
    airpls_ref = {r: _write(OUT_CONFIGS / "airpls_ref" / f"{r}.json",
                            _with_params(recipes[r], {"prep_airpls_reference_update": True}))
                  for r in AIRPLS_RECIPES}

    physical: dict[tuple[str, str], str] = {}
    summary = {}
    study1 = set()
    for path in (args.study1_cpu, args.study1_gpu):
        study1 |= {line.split()[1] for line in Path(path).read_text().splitlines() if line.strip()}
    for dataset, meta in sorted(metadata.items()):
        if dataset not in study1 or dataset in NO_PHYSICAL_AXIS:
            continue
        spacing = SPACING_OVERRIDES.get(dataset, meta.get("resolution"))
        if not spacing or abs(spacing - REFERENCE_SPACING) < 1e-9:
            continue
        for r in PHYSICAL_RECIPES:
            params = physical_params(recipes[r], spacing, meta["n_features"])
            cfg = copy.deepcopy(recipes[r])
            cfg["preprocessing_params"] = params
            physical[(dataset, r)] = _write(OUT_CONFIGS / "physical" / dataset / f"{r}.json", cfg)
        summary[dataset] = {"spacing": spacing,
                            **{k: v for k, v in physical_params(recipes["all"], spacing, meta["n_features"]).items()
                               if k in ("prep_bl_lam", "prep_denoise_wl")},
                            "prep_deriv_wl": physical_params(recipes["sg_d1_snv"], spacing, meta["n_features"])["prep_deriv_wl"],
                            "prep_wavelet_level": physical_params(recipes["wavelet_bc_snv"], spacing, meta["n_features"])["prep_wavelet_level"]}
    _write(OUT_CONFIGS / "physical" / "scaling_summary.json", summary)

    # The SVM's random-search lines need NUM_RANDOM_CONFIGS=10 in the worker, which the other
    # models must not get (PCR's small search space cannot supply 10 distinct configs), so they
    # go into their own jobspec.
    arms: dict[str, list[str]] = {f"{a}_{t}": [] for a in ("A", "A_svm", "B", "C", "G") for t in ("cpu", "gpu")}
    for tier, path in (("cpu", args.study1_cpu), ("gpu", args.study1_gpu)):
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            config, dataset, target, model, repeat, fold = line.split()
            recipe = Path(config).stem
            rest = f"{dataset} {target} {model} {repeat} {fold}"
            if model in NCOMP_MODELS:
                arms[f"A_{tier}"].append(f"{tuned_ncomp[recipe]} {rest}")
            elif model in ALPHA_MODELS:
                arms[f"A_{tier}"].append(f"{tuned_alpha[recipe]} {rest}")
            elif model in RANDOM_SEARCH_MODELS:
                arms[f"A_svm_{tier}"].extend(f"{config} {rest} {i}" for i in range(1, N_RANDOM_CONFIGS + 1))
            if (dataset, recipe) in physical:
                arms[f"B_{tier}"].append(f"{physical[(dataset, recipe)]} {rest}")
            if recipe in airpls_ref:
                arms[f"C_{tier}"].append(f"{airpls_ref[recipe]} {rest}")
            if dataset in SUBJECT_GROUPED:
                arms[f"G_{tier}"].append(f"{config} {rest}")

    OUT_JOBSPECS.mkdir(parents=True, exist_ok=True)
    for name, lines in arms.items():
        if lines:
            (OUT_JOBSPECS / f"{name}.txt").write_text("\n".join(lines) + "\n")
        print(f"{name}: {len(lines):,} lines")
    print(f"physical-unit datasets: {len(summary)}")


if __name__ == "__main__":
    main()
