#!/bin/bash
# AMD HPC Fund cluster (ROCm), one exclusive 8-GPU MI300X node per job (12 h limit). Submit with
#   scripts/slurm/submit.sh amd configs/d2048_element_k8.yaml
# Override the partition with e.g. -p mi3258x; charges are per node-hour times the partition
# multiplier, so use all 8 GPUs. For a single-GPU slice (mi3001x, 4 h limit), submit with
#   NPROC=1 scripts/slurm/submit.sh amd CONFIG -p mi3001x -t 4:00:00
#SBATCH -p mi3008x
#SBATCH -N 1
#SBATCH -t 12:00:00
export PIXI_ENV=rocm
export NPROC=${NPROC:-8}
export OMP_NUM_THREADS=1
exec bash "$SMM_REPO/scripts/slurm/run.sh"
