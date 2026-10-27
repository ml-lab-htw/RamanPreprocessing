#!/bin/bash
# Submit the microgel fingerprint-region study on the HTW cluster.
# Arm A: 20 recipes on raw_global + raw_fingerprint (preprocessing × fingerprint).
# Arm B: none recipe on all provider-preprocessed variants (baseline).
# Arm C: deferred (one flag away if wanted: --arms A B C).
#
# Usage:
#   bash cluster/submit_microgel_study.sh --dry-run --jobspec-name microgel_fp_v1
#   bash cluster/submit_microgel_study.sh --jobspec-name microgel_fp_v1
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"

DRY_RUN=0
JOBSPEC_NAME=""
ARMS=(A B)
SEEDS=(0 1 2 3 4)
CHUNK_SIZE=1000
PARTITION="Debug_node"
TIME_LIMIT="1-00:00:00"
MAX_CONCURRENT=20

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) DRY_RUN=1 ;;
        --jobspec-name) JOBSPEC_NAME="$2"; shift ;;
        --arms) read -r -a ARMS <<< "$2"; shift ;;
        --seeds) read -r -a SEEDS <<< "$2"; shift ;;
        --max-concurrent) MAX_CONCURRENT="$2"; shift ;;
        --time) TIME_LIMIT="$2"; shift ;;
        *) echo "Unknown arg: $1" >&2; exit 1 ;;
    esac
    shift
done

if [[ -z "${JOBSPEC_NAME}" ]]; then
    echo "ERROR: --jobspec-name is required." >&2
    exit 1
fi
if [[ ! "${JOBSPEC_NAME}" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "ERROR: --jobspec_name may contain only letters, digits, dot, underscore, hyphen." >&2
    exit 1
fi

mkdir -p .logs cluster/jobspecs/microgel_fp
JOBSPEC="cluster/jobspecs/microgel_fp/${JOBSPEC_NAME}.txt"

# Generate configs + jobspec
python3 scripts/generate_microgel_fingerprint_study_configs.py \
    --jobspec "${JOBSPEC}" \
    --arms "${ARMS[@]}" \
    --seeds "${SEEDS[@]}"

N_SEEDS=${#SEEDS[@]}
MEM="$((N_SEEDS * 16))G"
TOTAL=$(wc -l < "${JOBSPEC}")
N_PARTS=$(( (TOTAL + CHUNK_SIZE - 1) / CHUNK_SIZE ))

echo ""
echo "Microgel fingerprint-region study: ${TOTAL} jobspec lines (each runs ${N_SEEDS} seeds in-process)"
echo "Arms: ${ARMS[*]}   Seeds: ${SEEDS[*]}"
echo "Memory/task: ${MEM}   Partition: ${PARTITION}   Max concurrent: ${MAX_CONCURRENT}%"
echo "Chunking: ${CHUNK_SIZE} tasks/array (cluster MaxArraySize=1001)"
[[ "${DRY_RUN}" == 1 ]] && echo "[dry-run] no jobs will be submitted"

if [[ "${DRY_RUN}" != 1 ]]; then
    echo ""
    echo "Current queue (checked before submission):"
    squeue -u "${USER}" | head -20
fi

# Remove old split parts for this jobspec to avoid stale chunks
find "$(dirname "${JOBSPEC}")" -maxdepth 1 -type f \
    -name "$(basename "${JOBSPEC%.txt}").part[0-9][0-9][0-9][0-9]" -delete

split -l "${CHUNK_SIZE}" -d -a 4 "${JOBSPEC}" "${JOBSPEC%.txt}.part"

PART_INDEX=0
for part in "${JOBSPEC%.txt}.part"*; do
    N=$(wc -l < "${part}")
    SLUG=$(printf '%03d' "${PART_INDEX}")
    ARRAY_SPEC="0-$((N - 1))%${MAX_CONCURRENT}"
    echo "  part $((PART_INDEX + 1))/${N_PARTS}: ${part} (${N} tasks, array=${ARRAY_SPEC})"
    if [[ "${DRY_RUN}" != 1 ]]; then
        sbatch --array="${ARRAY_SPEC}" \
            --partition="${PARTITION}" \
            --cpus-per-task=4 \
            --mem="${MEM}" \
            --time="${TIME_LIMIT}" \
            --job-name="RPPOPP_MG_${SLUG}" \
            --export=ALL,JOBSPEC="${part}",OVERWRITE=0,CPU_ONLY=1 \
            cluster/run_prep_effects.sbatch
    fi
    PART_INDEX=$((PART_INDEX + 1))
done

echo ""
echo "Monitor with: squeue -u \$USER"
