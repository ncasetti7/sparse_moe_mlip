#!/bin/bash
# Submit a training run that resubmits itself until it finishes.
# Usage: scripts/slurm/submit.sh {engaging|amd} CONFIG [extra sbatch args...]
# AMD's submit filter accepts a single partition, so a job left on the default 8-GPU partition
# is widened afterwards to every 8-GPU partition in AMD_PARTITIONS.
set -euo pipefail
CLUSTER=$1; CONFIG=$(realpath "$2"); shift 2
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
AMD_PARTITIONS=${AMD_PARTITIONS:-mi3008x,mi3508x,mi3258x}
NOTIFY=""  # loss-excursion warnings go to the same address as Slurm's mail
PARTITION=""
for arg in "$@"; do
    [[ $arg == --mail-user=* ]] && NOTIFY=${arg#--mail-user=}
    [[ $arg == -p || $arg == --partition* ]] && PARTITION=given
done
mkdir -p "$REPO/logs"
job=$(sbatch --parsable -J "smm_$(basename "$CONFIG" .yaml)" -o "$REPO/logs/%x_%j.log" \
    --export=ALL,SMM_REPO="$REPO",SMM_CLUSTER="$CLUSTER",SMM_CONFIG="$CONFIG",SMM_EXTRA="${*//,/;}",SMM_NOTIFY="$NOTIFY" \
    "$@" "$REPO/scripts/slurm/$CLUSTER.sbatch")
if [[ $CLUSTER == amd && -z $PARTITION ]]; then
    scontrol update job="$job" partition="$AMD_PARTITIONS" >&2 || echo "[smm] could not widen $job" >&2
fi
echo "$job"
