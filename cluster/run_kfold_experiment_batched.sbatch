#!/bin/bash
#SBATCH --cpus-per-task=5
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
#SBATCH --output=.logs/%A_%a_%x.log
#SBATCH --error=.logs/%A_%a_%x.log
# Explicit --time=2-00:00:00 (raised 2026-10-15): with no --time, SLURM falls back to the
# Debug_node partition's DefaultTime of 1-00:00:00 (24h), which is not a hard partition cap
# (MaxTime=UNLIMITED) -- it just wasn't being overridden. GBM task 132 on bacteria_identification
# hit this 24h default while still mid-batch (RF task 134 hit the same wall earlier), and
# scontrol update TimeLimit on an already-running job is not permitted for a regular user
# (Access/permission denied), so the fix has to be in the default going forward, not a live
# extension. 48h gives real headroom for the slowest observed batches (ensemble preprocessing +
# large-n datasets like bacteria_identification/wheat_lines) without masking a genuine hang --
# raise further only if a future batch still needs more.
# Explicit --mem=16G (found necessary 2026-10-11, Study 1 Pipeline B rollout): with no --mem,
# SLURM falls back to this cluster's partition default, DefMemPerNode=128000 (~125GB) applied PER
# TASK since this script requests --nodes=1 per task -- confirmed via `scontrol show config | grep
# DefMemPerCPU` (=4) and `scontrol show partition=Debug_node` (DefMemPerNode=128000). A plain PLS
# fit needs nowhere near that, but the default reservation alone silently throttled concurrency to
# a handful of tasks per node even with 40+ idle CPU cores available (memory-bound scheduling, not
# CPU-bound) -- symptom was a %N-throttled array running far fewer concurrent tasks than N despite
# visibly idle CPU capacity. 16G matches the old Pipeline A `mem_tier_gb()`'s baseline tier for
# non-TabPFN-backbone CPU models (see cluster/build_jobspecs.py); raise only if a real OOM is
# observed for a specific model in this tier (tree ensembles RF/GBM/XGB on the largest datasets
# are the most likely candidates, not PLS/RIDGE/KNN/PCALDA/SVM).

# HTW SLURM worker for RamanPreprocessing's Pipeline B (repeated k-fold) jobs --
# BATCHED variant. One SLURM array TASK now processes BATCH_SIZE (default 50)
# CONSECUTIVE jobspec lines in a sequential loop, instead of
# cluster/run_kfold_experiment.sbatch's original one-line-per-task granularity.
#
# Rationale (throughput/overhead optimization, not a correctness change): CPU
# models in scope here (fast tier: PLS/PCR/RIDGE/KNN/PCA-LDA/SVM; medium tier:
# RF/GBM/XGB) rarely OOM, so the original one-task-per-fit granularity --
# chosen specifically for OOM/failure isolation -- pays a conda/Python
# startup-cost overhead per fit that batching amortizes across 50 fits per
# task. This directly cuts the number of SLURM array tasks/chunks needed,
# which has been the recurring direct cause of `sbatch` admission congestion
# this project has fought all week (see cluster/CRON.md's 2026-09-03/05
# congestion entries). Empirically verified safe for wall-time budget (see
# cluster/CRON.md's 2026-09-06 batching entry): sampled 36,909 completed
# fast-tier fits (2026-09-03..06) had median 50s, p90 165s, p99 1188s (~20
# min), max 7665s (~2h9m, a single rare outlier) elapsed time; medium-tier
# (RF/GBM/XGB, Study 2 sample, n=1312) had median 12s, max 3320s (~55min).
# Even a pessimistic batch of 50 fits all landing at the observed p99 would
# total ~16.7h, still under this script's 24h --time budget -- see that
# CRON.md entry for the full arithmetic and why the original task brief's "5
# min/fit generous estimate" undersold the real tail (up to ~2h/fit) without
# changing the conclusion that 24h remains a safe budget.
#
# This file is a NEW, separate script from cluster/run_kfold_experiment.sbatch
# (which is NOT modified/removed) so that already-in-flight submissions
# referencing the original unbatched script are unaffected -- both can coexist
# indefinitely; only new submissions choose which one to use.
#
# Each jobspec line (6 space-separated fields), same jobspec file FORMAT as
# the unbatched worker (jobspec generators are unchanged by this batching
# work):
#   RECIPE_CONFIG_PATH DATASET TARGET_IDX MODEL REPEAT FOLD
#
# Required/optional env (set via --export):
#   JOBSPEC     -- path to the jobspec file (relative to RamanPreprocessing repo root)
#   N_REPEATS   -- must match every job for a given (dataset, target)
#   N_SPLITS    -- ditto
#   BATCH_SIZE  -- number of consecutive jobspec lines this array task consumes
#                  (default 50 if unset)
#   RESULTS_DIR -- where run_experiment.py caches results.pkl (repo-relative
#                  or absolute); default results/kfold/v1/data under
#                  RamanPreprocessing if unset
#   TIME_LIMIT  -- seconds passed to run_experiment.py's --time-limit (AutoGluon's
#                  per-fit internal budget across all bagged folds for one
#                  (dataset, model) cell); default 18000 if unset, matching
#                  run_experiment.py's own DEFAULT_TIME_LIMIT (raised from 3600 to
#                  18000 on 2026-09-18, after the largest datasets --
#                  mlrod/wheat_lines/bacteria_identification/sugar_mixtures_low_snr --
#                  hit TimeLimitExceeded at the 1h default once the earlier 8G OOM
#                  ceiling was raised to 32G; raising memory alone does not help this
#                  failure mode, only this knob does).
#   NUM_BAG_FOLDS -- passed to run_experiment.py's --num-bag-folds (AutoGluon's internal
#                  bagging-ensemble size per fit); default **3** as of 2026-10-11 (this
#                  script's own fallback here, independent of run_experiment.py's own
#                  internal default, which may differ -- always pass this explicitly).
#                  Not part of the cache-path key, so lowering it for a fresh submission
#                  never invalidates or collides with already-cached results computed at
#                  a different value (see run_experiment.py's own cache-path comment) --
#                  but a cell fit at a different num_bag_folds than another cell for the
#                  same knob group is a real comparability caveat, not just a
#                  cache-safety non-issue: any already-cached cell at a stale value must
#                  be explicitly deleted and refit, never silently left mixed in.
#                  History: lowered to 3 for Study 2's tree-ensemble backlog's not-yet-run
#                  cells on 2026-09-27 (see docs/studies.md's
#                  Study 2 section). Study 1 initially kept RamanBench's pre-PR-#58/#59
#                  default of 8 (decided 2026-09-25, docs/studies.md (Study 1)'s
#                  "Run protocol" section) specifically to match Study 2's
#                  already-computed-at-8 coverage and avoid a confound when cross-checking
#                  the two studies -- but that doc explicitly flagged this for revisit once
#                  RamanBench's own default moved past PRs #58/#59, which effectively
#                  happened with raman-bench 1.2.0 (see
#                  docs/reproduction.md's 2026-10-11 entry). Revisited 2026-10-11:
#                  switched Study 1 to 3 as well, both for the ~2.7x fit-cost reduction on
#                  the GPU tier (the real bottleneck resource, 8 shared cluster GPUs) and
#                  because bagging depth is not a convention Study 1's target venue (a
#                  chemometrics journal) treats as standard, so there is little reason to
#                  pay 8x the cost for it. Already-completed Study 1 cells computed at 8
#                  were deleted and refit at 3 the same day (see docs/reproduction.md).
#
# Output contract (unchanged): each individual fit still writes its own
# results.pkl at the exact same path run_experiment.py always writes it to --
# run_experiment.py itself is NOT modified by this batching work, so the
# existing backlog/resume logic (schedulers recompute what's missing from
# disk) keeps working unchanged regardless of how many fits ran per SLURM task.
#
# A single fit's failure (non-zero exit) does NOT abort the rest of the batch
# -- each fit's exit status is captured and logged individually, and a
# one-line batch summary is printed at the end, so a batch's log file is
# diagnosable without needing to cross-reference internal line numbers.

echo "SLURM Job ID:   $SLURM_JOB_ID  (array $SLURM_ARRAY_JOB_ID task $SLURM_ARRAY_TASK_ID)"
echo "SLURM Nodes:    $SLURM_NODELIST"
echo "SLURM CPUs:     $SLURM_CPUS_PER_TASK"
echo "Jobspec:        $JOBSPEC"

RPP_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "${RPP_ROOT}"

BATCH_SIZE="${BATCH_SIZE:-50}"
START_LINE=$((SLURM_ARRAY_TASK_ID * BATCH_SIZE + 1))
END_LINE=$((START_LINE + BATCH_SIZE - 1))
echo "Batch size:     ${BATCH_SIZE}"
echo "Line range:     ${START_LINE}-${END_LINE} of ${JOBSPEC}"

# sed just returns fewer lines than requested if the file ends early -- no
# special-casing needed for the last, possibly-partial batch.
BATCH_SPEC=$(sed -n "${START_LINE},${END_LINE}p" "${JOBSPEC}")
if [ -z "${BATCH_SPEC}" ]; then
    echo "ERROR: no spec lines found in range ${START_LINE}-${END_LINE} of ${JOBSPEC}"
    exit 1
fi
N_LINES_IN_BATCH=$(printf '%s\n' "${BATCH_SPEC}" | grep -c .)
echo "Lines in this batch: ${N_LINES_IN_BATCH}"
echo "Job started on $(hostname) at $(date)"

source ~/.bashrc
conda activate prep_effects
[ -f ~/.hf_credentials ] && source ~/.hf_credentials
[ -f "${RPP_ROOT}/.env" ] && { set -a; source "${RPP_ROOT}/.env"; set +a; }
which python

echo "RamanPreprocessing: $(git -C "${RPP_ROOT}" rev-parse --short HEAD 2>/dev/null)"
RB_ROOT="${RPP_ROOT}/../RamanBench"
echo "RamanBench:         $(git -C "${RB_ROOT}" rev-parse --short HEAD 2>/dev/null)"

export CUDA_VISIBLE_DEVICES=""   # CPU-only worker (fast + medium tier: PLS/PCR/RIDGE/KNN/PCALDA/SVM/RF/GBM/XGB)

RESULTS_DIR="${RESULTS_DIR:-${RPP_ROOT}/results/kfold/v1/data}"
# Shared scratch cache (2026-10-01), not a per-checkout home-dir cache -- same path
# RamanBenchV1's own sweep points at, so raw-dataset/derived-split caches are shared
# across sessions instead of each duplicating them. Was "${RB_ROOT}/.cache_v1" (home dir).
CACHE_DIR="${RAMAN_BENCH_CACHE:-${HOME}/.cache/raman_bench}"

mkdir -p "${RESULTS_DIR}"

# Isolate this array task's OpenML local-dataset cache (~/.cache/openml by
# default) -- same mitigation as the unbatched worker (see
# cluster/run_kfold_experiment.sbatch's comment for the full race-condition
# writeup). One cache dir per ARRAY TASK (not per individual fit) is
# sufficient here: fits within a batch run strictly sequentially, so there is
# no concurrent-write race within a task, only across different concurrent
# array tasks -- which this per-task dir already isolates.
export OPENML_CACHE_DIR
OPENML_CACHE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/openml_cache_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.XXXXXX")"
trap 'rm -rf "${OPENML_CACHE_DIR}"' EXIT

cd "${RB_ROOT}"

N_OK=0
N_FAIL=0
I=0
# Deliberately NOT `set -e` across this loop -- a single fit's non-zero exit
# must not abort the rest of the batch (see this script's header comment).
while IFS= read -r SPEC || [ -n "${SPEC}" ]; do
    [ -z "${SPEC}" ] && continue
    I=$((I + 1))
    read -r RECIPE_CONFIG DATASET TARGET_IDX MODEL REPEAT FOLD <<< "${SPEC}"

    # --num-random-configs 0: see cluster/run_kfold_experiment.sbatch's comment
    # for why this is required (ExhaustedSearchSpaceError on PCR's finite grid
    # otherwise) -- must stay IDENTICAL across every job for a given model,
    # satisfied trivially by applying it uniformly here as there.
    #
    # MAX_TRAIN_SAMPLES_DATASETS / MAX_TRAIN_SAMPLES (generalized 2026-10-04 from the
    # original mlrod-only mechanism, 2026-09-18): mlrod is ~130k rows, and its per-fold
    # AsLS baseline-correction preprocessing cost (a pure-Python per-spectrum loop, not
    # the model fit itself) made every line take hours even at an 18000s/5h time budget,
    # with every model (not just SVM) hitting TimeLimitExceeded. This subsamples any
    # dataset named in MAX_TRAIN_SAMPLES_DATASETS (space-separated, fixed random_state=0)
    # before splitting -- a real, opt-in change to what is measured for those datasets,
    # not a performance-neutral fix. Default list covers the datasets large enough
    # (order-of-magnitude comparable to mlrod's 130k rows) to pose the same risk:
    # mlrod (130061 rows), wheat_lines (53134), bacteria_identification (78500). Other
    # datasets are unaffected by default. Set MAX_TRAIN_SAMPLES_DATASETS= (empty) to
    # disable entirely and run every dataset at full size again, or override either var
    # per-submission via --export.
    MAX_TRAIN_SAMPLES_ARGS=()
    for GAP_DATASET in ${MAX_TRAIN_SAMPLES_DATASETS-mlrod wheat_lines bacteria_identification}; do
        if [ "${DATASET}" = "${GAP_DATASET}" ] && [ -n "${MAX_TRAIN_SAMPLES-30000}" ]; then
            MAX_TRAIN_SAMPLES_ARGS=(--max-train-samples "${MAX_TRAIN_SAMPLES:-30000}")
            break
        fi
    done

    # AutoGluon's saved predictor (the actual fitted model, feature transformers, etc.) is
    # never read again after this process exits -- results are cached separately via
    # run_experiment.py's own CacheFunctionPickle under RESULTS_DIR, fully decoupled from
    # this predictor directory. Left at its default (relative AutogluonModels/ag-<timestamp>
    # under cwd), it leaked forever: 35k+ untouched directories, 2.8T, filled $HOME's quota
    # to 91% (2026-09-22). Point it at a per-fit scratch dir and always remove it right after
    # this one fit, success or failure, so nothing accumulates anywhere ever again.
    FIT_SCRATCH_DIR="$(mktemp -d "${TMPDIR:-/tmp}/ag_scratch_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_${I}.XXXXXX")"

    python "${RUNNER:-${RB_ROOT}/scripts/run_experiment.py}" \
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
        --scratch-dir "${FIT_SCRATCH_DIR}" \
        "${MAX_TRAIN_SAMPLES_ARGS[@]}" \
        --use-mirror
    RC=$?
    rm -rf "${FIT_SCRATCH_DIR}"

    if [ "${RC}" -eq 0 ]; then
        N_OK=$((N_OK + 1))
        echo "[${I}/${N_LINES_IN_BATCH}] dataset=${DATASET} target=${TARGET_IDX} model=${MODEL} repeat=${REPEAT} fold=${FOLD} -> exit 0"
    else
        N_FAIL=$((N_FAIL + 1))
        echo "[${I}/${N_LINES_IN_BATCH}] dataset=${DATASET} target=${TARGET_IDX} model=${MODEL} repeat=${REPEAT} fold=${FOLD} -> FAILED exit ${RC}"
    fi
done <<< "${BATCH_SPEC}"

echo "Batch complete: ${N_OK}/${N_LINES_IN_BATCH} succeeded, ${N_FAIL} failed"
echo "Done at $(date)"

# Exit non-zero only if EVERY fit in the batch failed -- a partial-failure
# batch should still show as visibly non-clean in squeue/sacct (non-zero
# N_FAIL in the log is the primary signal either way), but a single flaky fit
# should not make sacct report the whole 50-fit task as FAILED when 49/50
# genuinely succeeded and wrote their results.pkl.
if [ "${N_OK}" -eq 0 ]; then
    exit 1
fi
exit 0
