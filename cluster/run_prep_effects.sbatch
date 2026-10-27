#!/bin/bash
#SBATCH --cpus-per-task=5
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --output=.logs/%A_%a_%x.log
#SBATCH --error=.logs/%A_%a_%x.log
#SBATCH --job-name=RPP_prep

# HTW SLURM worker for the RamanPreprocessing preprocessing-effects grid. Pattern
# copied from raman_bench_paper/cluster/run_prep_ablation_dl_htw.sbatch (see that
# file's comments for the array-index/jobspec mechanics this mirrors) -- adapted
# for this repo's config layout (configs/preprocessing_ablation_dl[_pilot]/) and
# curated model list (chemometric baselines + DL architectures + TFMs + RamanPFN,
# not RamanBench's full roster).
#
# Runs against a DEDICATED checkout (~/workspace/prep_effects/{RamanBench,
# RamanPreprocessing}) and conda env (prep_effects) -- deliberately NOT the shared
# ~/workspace/RamanBench checkout other jobs are actively using (confirmed via
# `squeue` before this repo's setup: RB_ROCKET/RB_CAT_v1/etc. queued under the
# same user). See docs/reproduction.md for how to create this checkout/env.
#
# Each jobspec line: "CONFIG MODEL SEED[,SEED...] [DATASET_KEY]"
# where CONFIG is a repo-relative path under configs/preprocessing_ablation_dl/
# or configs/preprocessing_ablation_dl_pilot/. Multiple comma-separated seeds run
# as concurrent processes sharing this job's one GPU.
#
# Required env (set via --export):
#   JOBSPEC    -- path to the jobspec file
#   OVERWRITE  -- 1 to recompute existing predictions, 0 (default) to resume

echo "SLURM Job ID:   $SLURM_JOB_ID  (array $SLURM_ARRAY_JOB_ID task $SLURM_ARRAY_TASK_ID)"
echo "SLURM Nodes:    $SLURM_NODELIST"
echo "SLURM CPUs:     $SLURM_CPUS_PER_TASK"
echo "CUDA_VISIBLE_DEVICES (GPU index, not count): $CUDA_VISIBLE_DEVICES"
echo "Jobspec:        $JOBSPEC"

LINE_NO=$((SLURM_ARRAY_TASK_ID + 1))
SPEC=$(sed -n "${LINE_NO}p" "${JOBSPEC}")
if [ -z "${SPEC}" ]; then
    echo "ERROR: no spec found at line ${LINE_NO} of ${JOBSPEC}"
    exit 1
fi
CONFIG=$(echo "${SPEC}" | awk '{print $1}')
MODEL=$(echo  "${SPEC}" | awk '{print $2}')
SEED=$(echo   "${SPEC}" | awk '{print $3}')
KEY=$(echo    "${SPEC}" | cut -d" " -f4-)   # optional 4th column: a single dataset key
echo "Config:         ${CONFIG}"
echo "Model:          ${MODEL}"
echo "Seed:           ${SEED}"
echo "Dataset key:    ${KEY:-<all>}"
echo "Job started on $(hostname) at $(date)"

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "${REPO_ROOT}"

source ~/.bashrc
conda activate prep_effects
[ -f ~/.hf_credentials ] && source ~/.hf_credentials
[ -f "${REPO_ROOT}/.env" ] && { set -a; source "${REPO_ROOT}/.env"; set +a; }
which python

echo "RamanPreprocessing: $(git -C ${REPO_ROOT} rev-parse --short HEAD 2>/dev/null)"
echo "RamanBench:         $(git -C ${REPO_ROOT}/../RamanBench rev-parse --short HEAD 2>/dev/null)"

# Fail fast on a GPU this PyTorch cannot use. CPU_ONLY is used for the cpu-model
# array (PLS/RIDGE/KNN) and for pipeline-correctness smoke tests.
if [ "${CPU_ONLY:-0}" = "1" ]; then
    export CUDA_VISIBLE_DEVICES=""
    echo "CPU-only mode -- GPU check skipped"
else
    python - <<'PY' || exit 1
import sys
import torch
if not torch.cuda.is_available():
    sys.exit("FATAL: no CUDA device visible")
name = torch.cuda.get_device_name(0)
major, minor = torch.cuda.get_device_capability(0)
arch = f"sm_{major}{minor}"
supported = torch.cuda.get_arch_list()
print(f"GPU: {name}  capability {arch}  torch supports {supported}")
if arch not in supported:
    sys.exit(f"FATAL: {name} ({arch}) unsupported by this PyTorch build ({supported})")
PY
fi

export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,garbage_collection_threshold:0.8"

set -e

OVERWRITE_FLAG=""
if [ "${OVERWRITE:-0}" = "1" ]; then
    OVERWRITE_FLAG="--overwrite"
fi

DATASET_FLAG=""
if [ -n "${KEY}" ]; then
    DATASET_FLAG="--dataset ${KEY}"
fi

IFS=',' read -r -a SEED_LIST <<< "${SEED}"

if [ "${#SEED_LIST[@]}" -eq 1 ]; then
    python scripts/run_benchmark.py \
        --config     "${CONFIG}" \
        --model      "${MODEL}" \
        --step       predictions \
        --seed-index "${SEED}" \
        ${DATASET_FLAG} \
        ${OVERWRITE_FLAG}
else
    # Multiple seeds as concurrent processes on the one GPU (used only for the
    # full grid's 3-seed jobs, not the 1-seed pilot).
    PIDS=()
    TAGS=()
    for s in "${SEED_LIST[@]}"; do
        LOG=".logs/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_${MODEL}_seed_${s}.log"
        python scripts/run_benchmark.py \
            --config     "${CONFIG}" \
            --model      "${MODEL}" \
            --step       predictions \
            --seed-index "${s}" \
            ${DATASET_FLAG} \
            ${OVERWRITE_FLAG} \
            > "${LOG}" 2>&1 &
        PIDS+=($!)
        TAGS+=("seed_${s}")
        echo "  seed ${s} started (PID ${PIDS[-1]}) -> ${LOG}"
    done
    echo "Running ${#PIDS[@]} process(es) concurrently on one GPU"
    FAILED=0
    for i in "${!PIDS[@]}"; do
        if wait "${PIDS[$i]}"; then
            echo "  ${TAGS[$i]} done."
        else
            echo "ERROR: ${TAGS[$i]} failed (PID ${PIDS[$i]})" >&2
            FAILED=1
        fi
    done
    if [ "${FAILED}" -eq 1 ]; then
        exit 1
    fi
fi

echo "Done: ${CONFIG} ${MODEL} seed(s) ${SEED} ${KEY:-<all>} at $(date)"
