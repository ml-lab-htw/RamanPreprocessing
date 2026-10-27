#!/bin/bash
# Submit RamanPreprocessing's Pipeline B (repeated k-fold) Study 2
# (parameter-calibration ablation) batch.
#
# Direct adaptation of cluster/submit_kfold_phase1_ablations_fast.sh (Study 5's
# proven orchestrator) to Study 2's manifest schema -- same chunking/retry/
# resume machinery, only the jobspec generator and its inputs differ.
#
# Scope (config-driven, read live from
# scripts/build_kfold_jobspecs_param_ablation.py and
# configs/param_ablation/manifest.json, not duplicated here):
#   - 80 parameter-sweep variants (configs/param_ablation/manifest.json::variants)
#   - 16 datasets / 31 targets (manifest's selection_table -- uniform across
#     every variant, unlike Study 5's per-variant target_keys)
#   - 9 CPU models: configs/models/cpu_only.json (PLS PCR RIDGE KNN PCALDA
#     SVM RF GBM XGB) -- PCA-LDA emitted only for classification targets
#   - Pipeline B: n_repeats=3, n_splits=3 (9 fits/cell)
#   Expected total: 185,040 rows (per docs/studies.md Study 2
#   scope) -- chunked into ~185 arrays of <=1000 tasks each (cluster
#   MaxArraySize=1001). This is roughly double the full Study 5 Phase 1
#   rollout (~89 chunks); given that rollout is still in flight, this script
#   is meant to be run via a cron wrapper (cluster/cron_kfold_param_ablation_resume.sh,
#   paced like Study 5's cron_kfold_phase1_resume.sh), not fired as a single
#   ~185-array foreground burst -- see that script and cluster/CRON.md for
#   the pacing rationale.
#
# One SLURM array TASK per (recipe, dataset, target_idx, model, repeat, fold)
# -- matches RamanBench/scripts/run_experiment.py's own job-identity contract,
# same as Study 5's k-fold port. See cluster/run_kfold_experiment.sbatch's
# header comment.
#
# REQUIRED: a distinct --jobspec-name, forwarded into every array's job name
# (RPPPA_<NN>_<jobspec-name>_chunk_NNN, two-digit chunk number leading right
# after the RPPPA_ prefix so it survives squeue's default 8-char NAME-column
# truncation) -- RPPPA prefix distinguishes this from Study 5's RPPKF_* and
# Study 4's RPPMG_* (and RamanBench's own RB_*, and this repo's opportunistic
# scheduler's RPPOPP_*) -- see docs/reproduction.md, docs/studies.md (Analysis conventions) on the
# jobspec-name/job-name collision incident.
#
# Usage:
#   # Scoped test:
#   bash cluster/submit_kfold_param_ablation.sh --dry-run \
#       --jobspec-name kfold_param_ablation_scoped_test_v1 \
#       --variant sg_wl05_po2 --dataset head_neck_cancer --model PLS
#
#   # Full Study 2 batch (paced via cron wrapper -- do not fire the whole
#   # ~185-chunk scope in one foreground burst; see this script's header):
#   bash cluster/submit_kfold_param_ablation.sh --dry-run \
#       --jobspec-name kfold_param_ablation_v1
#   bash cluster/submit_kfold_param_ablation.sh \
#       --jobspec-name kfold_param_ablation_v1 --max-arrays 5
#
# NOTE: do NOT set -u before sourcing ~/.bashrc -- see
# cluster/submit_kfold_phase1_ablations_fast.sh's header comment / CRON.md's
# 2026-09-01 incident log for why. Activate conda first, only enable strict
# mode afterward.
#
# BATCHING (2026-09-06): same batched-worker cutover as Study 5's script --
# see cluster/submit_kfold_phase1_ablations_fast.sh's own header comment for
# the full rationale/arithmetic. Study 2 had barely started (checkpoint at
# chunk 4/186 under the old scheme) at cutover time, so it switches cleanly
# to the batched worker from --skip-lines 0 (no partial-chunk cutover math
# needed, unlike Study 5).

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"

# The jobspec generator uses modern type-hint syntax; the login node's bare
# `python3` is system Python 3.6.8 (too old) -- activate the conda env the
# sbatch workers use, matching the Study 5 script's own convention.
source ~/.bashrc
conda activate prep_effects || { echo "ERROR: failed to activate prep_effects environment"; exit 1; }

set -euo pipefail

MANIFEST="configs/param_ablation/manifest.json"
MODELS_FILE="configs/models/cpu_only.json"
PHASES=""
N_REPEATS=3
N_SPLITS=3
CPUS_PER_PROC=4   # reduced from 5 -- matches typical small shared-cluster job sizes (e.g. akochs's
                  # MinCPUsNode=4), lowers our total footprint 20% (20 tasks x 4 = 80 CPUs vs 100)
MEM_PER_PROC_G=16
PARTITION="Debug_node"
TIME_LIMIT="1-00:00:00"
CHUNK_SIZE=1000   # max array TASKS per chunk file; cluster MaxArraySize is 1001
                  # -- keep one below with margin. With batching, one chunk
                  # file holds up to CHUNK_SIZE * BATCH_SIZE jobspec LINES.
BATCH_SIZE=50     # consecutive jobspec lines processed per array task (see
                  # cluster/run_kfold_experiment_batched.sbatch).
SBATCH_SCRIPT="cluster/run_kfold_experiment_batched.sbatch"
MAX_CONCURRENT=20 # per-array %throttle, mirrors opportunistic_scheduler.py's default.
MAX_ARRAYS=999    # limit arrays submitted per run (0 = no limit); for cron-based
                  # pacing, set to small number (e.g. 5) so arrays have time to start.
DRY_RUN=0
START_CHUNK=0
SKIP_LINES=0      # skip this many leading lines of the freshly-generated jobspec
                  # before chunking (see Study 5's script for the cutover use case).
VARIANT=""
DATASET=""
MODEL=""
JOBSPEC_NAME=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run)         DRY_RUN=1 ;;
        --start-chunk)     START_CHUNK="$2"; shift ;;
        --skip-lines)      SKIP_LINES="$2"; shift ;;
        --jobspec-name)    JOBSPEC_NAME="$2"; shift ;;
        --models-file)     MODELS_FILE="$2"; shift ;;
        --phases)          PHASES="$2"; shift ;;
        --variant)         VARIANT="$2"; shift ;;
        --dataset)         DATASET="$2"; shift ;;
        --model)           MODEL="$2"; shift ;;
        --max-concurrent)  MAX_CONCURRENT="$2"; shift ;;
        --max-arrays)      MAX_ARRAYS="$2"; shift ;;
        --mem-per-proc)    MEM_PER_PROC_G="$2"; shift ;;
        --time)            TIME_LIMIT="$2"; shift ;;
        --chunk-size)      CHUNK_SIZE="$2"; shift ;;
        --batch-size)      BATCH_SIZE="$2"; shift ;;
        --sbatch-script)   SBATCH_SCRIPT="$2"; shift ;;
        *) echo "Unknown arg: $1" >&2; exit 1 ;;
    esac
    shift
done

if [ -z "${JOBSPEC_NAME}" ]; then
    echo "ERROR: --jobspec-name is required (distinct per submission -- see this script's header)." >&2
    exit 1
fi

JOBSPEC_DIR="cluster/jobspecs/kfold_param_ablation/${JOBSPEC_NAME}"
mkdir -p "${JOBSPEC_DIR}" .logs

JOBSPEC_FULL="${JOBSPEC_DIR}/jobspec.txt"

SCOPE_ARGS=()
[ -n "${VARIANT}" ] && SCOPE_ARGS+=(--variant "${VARIANT}")
[ -n "${DATASET}" ] && SCOPE_ARGS+=(--dataset "${DATASET}")
[ -n "${MODEL}" ]   && SCOPE_ARGS+=(--model "${MODEL}")
[ -n "${PHASES}" ]  && SCOPE_ARGS+=(--phases "${PHASES}")

python3 scripts/build_kfold_jobspecs_param_ablation.py \
    --manifest "${MANIFEST}" \
    --models "${MODELS_FILE}" \
    --n-repeats "${N_REPEATS}" --n-splits "${N_SPLITS}" \
    --out "${JOBSPEC_FULL}" \
    ${SCOPE_ARGS[@]+"${SCOPE_ARGS[@]}"}

N_TOTAL=$(wc -l < "${JOBSPEC_FULL}" | tr -d ' ')
echo "Total task rows: ${N_TOTAL}"

if [ "${N_TOTAL}" -eq 0 ]; then
    echo "ERROR: 0 rows generated -- check --variant/--dataset/--model scope filters." >&2
    exit 1
fi

# --skip-lines: see Study 5's script (submit_kfold_phase1_ablations_fast.sh)
# for the cutover rationale. Study 2 starts from --skip-lines 0 (barely
# started under the old scheme), included here for consistency/future use.
JOBSPEC_TO_CHUNK="${JOBSPEC_FULL}"
if [ "${SKIP_LINES}" -gt 0 ]; then
    if [ "${SKIP_LINES}" -ge "${N_TOTAL}" ]; then
        echo "ERROR: --skip-lines ${SKIP_LINES} >= ${N_TOTAL} total rows -- nothing left to submit." >&2
        exit 1
    fi
    JOBSPEC_TO_CHUNK="${JOBSPEC_DIR}/jobspec_from_line_$((SKIP_LINES + 1)).txt"
    tail -n "+$((SKIP_LINES + 1))" "${JOBSPEC_FULL}" > "${JOBSPEC_TO_CHUNK}"
    N_REMAINING=$(wc -l < "${JOBSPEC_TO_CHUNK}" | tr -d ' ')
    echo "Skipping first ${SKIP_LINES} already-submitted line(s); ${N_REMAINING} row(s) remain (lines $((SKIP_LINES + 1))-${N_TOTAL})."
fi

# Split into <=CHUNK_SIZE*BATCH_SIZE-line chunks (consolidated arrays, not
# fragmented). Each chunk file covers up to CHUNK_SIZE array tasks, each
# consuming up to BATCH_SIZE consecutive lines.
LINES_PER_CHUNK=$((CHUNK_SIZE * BATCH_SIZE))
rm -f "${JOBSPEC_DIR}"/chunk_*.txt
awk -v dir="${JOBSPEC_DIR}" -v size="${LINES_PER_CHUNK}" '{
    idx = int((NR - 1) / size)
    fname = sprintf("%s/chunk_%03d.txt", dir, idx)
    print > fname
}' "${JOBSPEC_TO_CHUNK}"

CHUNKS=("${JOBSPEC_DIR}"/chunk_*.txt)
N_CHUNKS=${#CHUNKS[@]}
echo "Chunked into ${N_CHUNKS} chunk file(s) of <=${LINES_PER_CHUNK} lines (<=${CHUNK_SIZE} tasks x ${BATCH_SIZE} lines/task) each."

if [ "${DRY_RUN}" -eq 1 ]; then
    echo "--- DRY RUN: would submit ${N_CHUNKS} sbatch array(s) ---"
    for chunk in "${CHUNKS[@]}"; do
        n=$(wc -l < "${chunk}" | tr -d ' ')
        n_tasks=$(( (n + BATCH_SIZE - 1) / BATCH_SIZE ))
        base=$(basename "${chunk}" .txt)
        chunk_num2=$(printf '%02d' "$((10#${base#chunk_}))")
        job_name="RPPPA_${chunk_num2}_${JOBSPEC_NAME}_${base}"
        if [ "${MAX_CONCURRENT}" -gt 0 ]; then
            dryrun_array_spec="0-$((n_tasks - 1))%${MAX_CONCURRENT}"
        else
            dryrun_array_spec="0-$((n_tasks - 1))"
        fi
        echo "  sbatch --array=${dryrun_array_spec} --job-name=${job_name} --partition=${PARTITION} --time=${TIME_LIMIT} --mem=${MEM_PER_PROC_G}G --cpus-per-task=${CPUS_PER_PROC} --export=ALL,JOBSPEC=${chunk},N_REPEATS=${N_REPEATS},N_SPLITS=${N_SPLITS},BATCH_SIZE=${BATCH_SIZE} ${SBATCH_SCRIPT}  # ${n} lines / ${n_tasks} tasks"
    done
    exit 0
fi

if [ "${START_CHUNK}" -gt 0 ]; then
    if [ "${START_CHUNK}" -ge "${N_CHUNKS}" ]; then
        echo "ERROR: --start-chunk ${START_CHUNK} >= ${N_CHUNKS} total chunks -- nothing to submit." >&2
        exit 1
    fi
    echo "Resuming from chunk index ${START_CHUNK} (skipping ${START_CHUNK} already-submitted chunk(s))."
    CHUNKS=("${CHUNKS[@]:${START_CHUNK}}")
fi

JOB_IDS=()
for idx in "${!CHUNKS[@]}"; do
    chunk="${CHUNKS[$idx]}"

    if [ "${MAX_ARRAYS}" -gt 0 ] && [ ${#JOB_IDS[@]} -ge "${MAX_ARRAYS}" ]; then
        next_chunk_num=$((10#$(basename "${chunk}" .txt | sed 's/chunk_//' | sed 's/^0*//') ))
        echo "Stopping at array limit (${MAX_ARRAYS}). Already submitted: ${#JOB_IDS[@]}. Resume next with: --start-chunk ${next_chunk_num}" >&2
        echo "--- Submitted ${#JOB_IDS[@]} array(s) this run (paced): ${JOB_IDS[*]} ---"
        exit 0
    fi

    n=$(wc -l < "${chunk}" | tr -d ' ')
    n_tasks=$(( (n + BATCH_SIZE - 1) / BATCH_SIZE ))
    base=$(basename "${chunk}" .txt)
    chunk_num2=$(printf '%02d' "$((10#${base#chunk_}))")
    job_name="RPPPA_${chunk_num2}_${JOBSPEC_NAME}_${base}"

    # MAX_CONCURRENT=0 means no artificial per-array throttle -- see
    # submit_kfold_phase1_ablations_fast.sh's header comment for the full opportunistic-scheduling
    # rationale (global max-1-array-in-flight + small arrays make a per-array throttle redundant).
    if [ "${MAX_CONCURRENT}" -gt 0 ]; then
        ARRAY_SPEC="0-$((n_tasks - 1))%${MAX_CONCURRENT}"
    else
        ARRAY_SPEC="0-$((n_tasks - 1))"
    fi

    JOB_ID=""
    for attempt in 1 2 3 4 5; do
        if JOB_ID=$(sbatch --parsable \
            --array="${ARRAY_SPEC}" \
            --job-name="${job_name}" \
            --partition="${PARTITION}" \
            --time="${TIME_LIMIT}" \
            --mem="${MEM_PER_PROC_G}G" \
            --cpus-per-task="${CPUS_PER_PROC}" \
            --export=ALL,JOBSPEC="${chunk}",N_REPEATS="${N_REPEATS}",N_SPLITS="${N_SPLITS}",BATCH_SIZE="${BATCH_SIZE}" \
            "${SBATCH_SCRIPT}"); then
            break
        fi
        echo "  sbatch failed for ${chunk} (attempt ${attempt}/5) -- retrying in $((attempt * 5))s" >&2
        sleep $((attempt * 5))
        JOB_ID=""
    done
    if [ -z "${JOB_ID}" ]; then
        echo "ERROR: sbatch failed 5x for ${chunk} -- stopping. Already-submitted arrays: ${JOB_IDS[*]:-none}." >&2
        echo "Resume with: --start-chunk $(( $(basename "${chunk}" .txt | sed 's/chunk_//' | sed 's/^0*//') ))" >&2
        exit 1
    fi
    sleep 2
    echo "Submitted ${chunk} (${n} lines / ${n_tasks} tasks) -> job ${JOB_ID}"
    JOB_IDS+=("${JOB_ID}")
done

echo "--- Submitted ${#JOB_IDS[@]} array(s): ${JOB_IDS[*]} ---"
