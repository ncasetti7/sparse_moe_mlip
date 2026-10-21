#!/bin/bash
# Submit a training run that resubmits itself until it finishes.
# Usage: scripts/slurm/submit.sh {engaging|amd} CONFIG [extra sbatch args...]
set -euo pipefail
CLUSTER=$1; CONFIG=$(realpath "$2"); shift 2
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
mkdir -p "$REPO/logs"
sbatch --parsable -J "smm_$(basename "$CONFIG" .yaml)" -o "$REPO/logs/%x_%j.log" \
    --export=ALL,SMM_REPO="$REPO",SMM_CLUSTER="$CLUSTER",SMM_CONFIG="$CONFIG",SMM_EXTRA="${*//,/;}" \
    "$@" "$REPO/scripts/slurm/$CLUSTER.sbatch"
