#!/bin/bash
# Submit a training run that resubmits itself until it finishes.
# Usage: scripts/slurm/submit.sh CONFIG [sbatch args...]
# The job script is scripts/slurm/train.sbatch unless SMM_SBATCH names another.
set -euo pipefail
CONFIG=$(realpath "$1"); shift
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
SBATCH_FILE=$(realpath "${SMM_SBATCH:-$REPO/scripts/slurm/train.sbatch}")
mkdir -p "$REPO/logs"
job=$(sbatch --parsable -J "smm_$(basename "$CONFIG" .yaml)" -o "$REPO/logs/%x_%j.log" \
    --export=ALL,SMM_REPO="$REPO",SMM_SBATCH="$SBATCH_FILE",SMM_CONFIG="$CONFIG",SMM_EXTRA="${*//,/;}" \
    "$@" "$SBATCH_FILE")
echo "$job"
