#!/bin/bash
# Submit a training run that resubmits itself until it finishes.
# Usage: scripts/slurm/submit.sh {engaging|amd} CONFIG [extra sbatch args...]
# AMD jobs go to one partition (amd.sbatch defaults to mi3008x; pass -p to choose another). AMD's
# policy forbids changing a job after submission, so jobs are never modified once queued.
set -euo pipefail
CLUSTER=$1; CONFIG=$(realpath "$2"); shift 2
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
NOTIFY=""  # loss-excursion warnings go to the same address as Slurm's mail
for arg in "$@"; do
    [[ $arg == --mail-user=* ]] && NOTIFY=${arg#--mail-user=}
done
mkdir -p "$REPO/logs"
job=$(sbatch --parsable -J "smm_$(basename "$CONFIG" .yaml)" -o "$REPO/logs/%x_%j.log" \
    --export=ALL,SMM_REPO="$REPO",SMM_CLUSTER="$CLUSTER",SMM_CONFIG="$CONFIG",SMM_EXTRA="${*//,/;}",SMM_NOTIFY="$NOTIFY" \
    "$@" "$REPO/scripts/slurm/$CLUSTER.sbatch")
echo "$job"
