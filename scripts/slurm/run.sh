#!/bin/bash
# Body shared by the cluster sbatch files: train until the walltime margin, then resubmit.
# Expects SMM_REPO, SMM_CLUSTER, SMM_CONFIG, SMM_EXTRA (from submit.sh) and PIXI_ENV, NPROC.
set -euo pipefail
cd "$SMM_REPO"
MARGIN_HOURS=${MARGIN_HOURS:-0.25}

# Remaining walltime of this job in hours, from squeue's D-HH:MM:SS / HH:MM:SS / MM:SS.
left=$(squeue -h -j "$SLURM_JOB_ID" -o %L)
days=0
[[ $left == *-* ]] && { days=${left%%-*}; left=${left#*-}; }
IFS=: read -r -a parts <<< "$left"
while (( ${#parts[@]} < 3 )); do parts=(0 "${parts[@]}"); done
hours=$(awk -v d="$days" -v h="${parts[0]}" -v m="${parts[1]}" -v s="${parts[2]}" -v g="$MARGIN_HOURS" \
    'BEGIN { print 24*d + h + m/60 + s/3600 - g }')

echo "[smm] $(hostname) job $SLURM_JOB_ID: $NPROC GPU(s), $hours h budget, $SMM_CONFIG"
pixi run --frozen -e "$PIXI_ENV" torchrun --standalone --nproc-per-node="$NPROC" \
    -m sparse_moe_mlip train "$SMM_CONFIG" --max-hours "$hours"

if pixi run --frozen -e "$PIXI_ENV" smm status "$SMM_CONFIG"; then
    echo "[smm] run finished"
else
    extra=${SMM_EXTRA//;/,}  # submit.sh swaps commas, which sbatch --export would split on
    # shellcheck disable=SC2086  # several sbatch arguments
    next=$(scripts/slurm/submit.sh "$SMM_CLUSTER" "$SMM_CONFIG" $extra)
    echo "[smm] resubmitted as $next"
fi
