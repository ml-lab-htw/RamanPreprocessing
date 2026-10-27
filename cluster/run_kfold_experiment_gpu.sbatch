#!/bin/bash
#SBATCH --cpus-per-task=5
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --output=.logs/%A_%a_%x.log
#SBATCH --error=.logs/%A_%a_%x.log

# GPU variant of cluster/run_kfold_experiment.sbatch -- identical Pipeline B contract
# (one array TASK = one (recipe, dataset, target_idx, model, repeat, fold) job, same
# 6-field jobspec line format), the only difference being this script requests one GPU
# (--gres=gpu:1) and does NOT blank CUDA_VISIBLE_DEVICES, for Study 1's DL/foundation-model
# tier (DEEPCNN, REZERONET, REALTABPFN-V2.5, TABPFN-V3, TABICL, RAMANPFN) which the CPU-only
# worker cannot run. See run_kfold_experiment.sbatch's header comment for the full jobspec/env
# contract this mirrors.
#
# Cluster has only 8 GPUs total (kiwinode01/02, gpu:4 each, confirmed via `scontrol show node`
# 2026-09-25) -- keep any array's throttle <= 8 (or lower, if sharing with other users/jobs).

echo "SLURM Job ID:   $SLURM_JOB_ID  (array $SLURM_ARRAY_JOB_ID task $SLURM_ARRAY_TASK_ID)"
echo "SLURM Nodes:    $SLURM_NODELIST"
echo "SLURM CPUs:     $SLURM_CPUS_PER_TASK"
echo "Jobspec:        $JOBSPEC"

RPP_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "${RPP_ROOT}"

LINE_NO=$((SLURM_ARRAY_TASK_ID + 1))
SPEC=$(sed -n "${LINE_NO}p" "${JOBSPEC}")
if [ -z "${SPEC}" ]; then
    echo "ERROR: no spec found at line ${LINE_NO} of ${JOBSPEC}"
    exit 1
fi
read -r RECIPE_CONFIG DATASET TARGET_IDX MODEL REPEAT FOLD <<< "${SPEC}"
echo "Recipe config:  ${RECIPE_CONFIG}"
echo "Dataset:        ${DATASET}"
echo "Target idx:     ${TARGET_IDX}"
echo "Model:          ${MODEL}"
echo "Repeat/fold:    ${REPEAT}/${FOLD}"
echo "Job started on $(hostname) at $(date)"

source ~/.bashrc
conda activate prep_effects
[ -f ~/.hf_credentials ] && source ~/.hf_credentials
[ -f "${RPP_ROOT}/.env" ] && { set -a; source "${RPP_ROOT}/.env"; set +a; }
which python
# GPU compute nodes (kiwinode01/02) ship with NO system C toolchain at all (confirmed
# 2026-10-11: /usr/bin/gcc on these nodes can't even find /usr/include/stdlib.h -- the
# login node has full headers, which is why this was never caught before). KUMO-TABULAR's
# Triton kernel JIT-compiles a small CUDA-utils C extension at fit time and needs a real
# compiler to do it. Point Triton (which honors the CC env var directly, see
# site-packages/triton/runtime/build.py) at the self-contained compiler+sysroot installed
# into this conda env (`conda install -c conda-forge gcc_linux-64 gxx_linux-64
# sysroot_linux-64=2.17` -- pinned to 2.17, NOT the conda-forge default 2.39, because that
# default's glibc is newer than these nodes' runtime glibc (2.28, confirmed via `ldd
# --version`) and produces binaries that fail at runtime with `GLIBC_2.34' not found`).
# Harmless for every other GPU-tier model (DEEPCNN/REZERONET/TABICL/RAMANPFN/TABPFN-V3.5),
# none of which compile anything at fit time -- verified by re-running one TABPFN-V3.5 fit
# with this set and confirming it still succeeds unchanged.
export CC="${CONDA_PREFIX}/bin/x86_64-conda-linux-gnu-gcc"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
nvidia-smi -L 2>&1 || true

echo "RamanPreprocessing: $(git -C "${RPP_ROOT}" rev-parse --short HEAD 2>/dev/null)"
RB_ROOT="${RPP_ROOT}/../RamanBench"
echo "RamanBench:         $(git -C "${RB_ROOT}" rev-parse --short HEAD 2>/dev/null)"

RESULTS_DIR="${RESULTS_DIR:-${RPP_ROOT}/results/kfold/v1/data}"
# Shared scratch cache (2026-10-01), not a per-checkout home-dir cache -- same path
# RamanBenchV1's own sweep points at, so raw-dataset/derived-split caches are shared
# across sessions instead of each duplicating them. Was "${RB_ROOT}/.cache_v1" (home dir).
CACHE_DIR="${RAMAN_BENCH_CACHE:-${HOME}/.cache/raman_bench}"

mkdir -p "${RESULTS_DIR}"

# Same OpenML-cache-race mitigation as the CPU worker -- see that script's comment.
export OPENML_CACHE_DIR
OPENML_CACHE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/openml_cache_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.XXXXXX")"

# Same AutoGluon scratch-dir isolation as the CPU worker -- see that script's comment.
AG_SCRATCH_DIR="$(mktemp -d "${TMPDIR:-/tmp}/ag_scratch_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.XXXXXX")"
trap 'rm -rf "${OPENML_CACHE_DIR}" "${AG_SCRATCH_DIR}"' EXIT

export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,garbage_collection_threshold:0.8"

set -e
cd "${RB_ROOT}"
# --num-random-configs 0: see run_kfold_experiment.sbatch's comment for why this is required
# (ExhaustedSearchSpaceError on PCR's finite grid) -- applied uniformly here for consistency,
# though DL/foundation models don't hit that specific failure mode.
#
# MAX_TRAIN_SAMPLES_MODELS / MAX_TRAIN_SAMPLES_DATASETS / MAX_TRAIN_SAMPLES (2026-10-16):
# per-model row-cap mechanism, same --max-train-samples flag and fixed-random_state=0
# subsampling as run_kfold_experiment_batched.sbatch's CPU-tier mechanism and the same
# per-model-cap convention RamanBench's own protocol.json::model_max_train_samples_overrides
# already uses for other models (e.g. LIMIX -> bacteria_identification:5000, mlrod:2000) --
# that dict only feeds RamanBench's own leaderboard scoring (folds.py/evaluate.py), not
# run_experiment.py, so our Pipeline B cluster jobs need their own copy of the same pattern.
# Defaults below are OFF for every model except KUMO-TABULAR -- unlike the CPU worker, most
# GPU-tier models (DEEPCNN/REZERONET/TABICL/RAMANPFN/TABPFN-V3.5) have run mlrod/
# bacteria_identification at full size without issue, so this must not silently change their
# behavior. Added after KUMO-TABULAR's row_embedding layer OOM'd on an 80GiB GPU on
# bacteria_identification/mlrod (wanted 100-167GiB in one allocation -- a real
# architecture memory-scaling issue, not fragmentation) during the Study 1 GPU-split gap-fill
# (job 225101, 2026-10-16). Override MAX_TRAIN_SAMPLES_MODELS/_DATASETS/MAX_TRAIN_SAMPLES via
# --export at submission time only to change this default, not to add a cap per-run.
MAX_TRAIN_SAMPLES_ARGS=()
for GAP_MODEL in ${MAX_TRAIN_SAMPLES_MODELS-KUMO-TABULAR}; do
    for GAP_DATASET in ${MAX_TRAIN_SAMPLES_DATASETS-bacteria_identification mlrod}; do
        if [ "${MODEL}" = "${GAP_MODEL}" ] && [ "${DATASET}" = "${GAP_DATASET}" ]; then
            MAX_TRAIN_SAMPLES_ARGS=(--max-train-samples "${MAX_TRAIN_SAMPLES:-30000}")
        fi
    done
done
python scripts/run_experiment.py \
    --dataset "${DATASET}" \
    --target-idx "${TARGET_IDX}" \
    --model "${MODEL}" \
    --repeat "${REPEAT}" \
    --fold "${FOLD}" \
    --n-repeats "${N_REPEATS:-3}" \
    --n-splits "${N_SPLITS:-3}" \
    --config-index 0 \
    --num-random-configs 0 \
    --recipe-config "${RPP_ROOT}/${RECIPE_CONFIG}" \
    --results-dir "${RESULTS_DIR}" \
    --cache-dir "${CACHE_DIR}" \
    --time-limit "${TIME_LIMIT:-18000}" \
    --num-bag-folds "${NUM_BAG_FOLDS:-3}" \
    --scratch-dir "${AG_SCRATCH_DIR}" \
    "${MAX_TRAIN_SAMPLES_ARGS[@]}" \
    --use-mirror \
    --use-gpu

echo "Done: ${RECIPE_CONFIG} ${DATASET} target=${TARGET_IDX} ${MODEL} repeat=${REPEAT} fold=${FOLD} at $(date)"
