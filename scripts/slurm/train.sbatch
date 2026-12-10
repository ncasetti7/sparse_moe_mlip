#!/bin/bash
# One single-node training job. Pass the partition, GPUs, CPUs, memory, and time limit to
# submit.sh, e.g.
#   scripts/slurm/submit.sh configs/paper/dense_218m.yaml -p gpu --gpus=4 -c 32 --mem=256G -t 2-00:00:00
# PIXI_ENV selects the environment (cuda by default, rocm for AMD GPUs); NPROC defaults to the
# GPUs Slurm allocated.
#SBATCH -N 1
export PIXI_ENV=${PIXI_ENV:-cuda}
export NPROC=${NPROC:-${SLURM_GPUS_ON_NODE:-1}}
exec bash "$SMM_REPO/scripts/slurm/run.sh"
