#!/bin/bash
# MIT Engaging (NVIDIA). Submit through submit.sh, e.g.
#   scripts/slurm/submit.sh engaging configs/d512_element_k8.yaml
#   scripts/slurm/submit.sh engaging configs/d2048_element_k8.yaml --gpus=h100:2
#SBATCH -p mit_preemptable,ou_cheme_gpu
#SBATCH -N 1
#SBATCH --gpus=1
#SBATCH -c 8
#SBATCH --mem=256G
#SBATCH -t 2-00:00:00
#SBATCH --requeue
#SBATCH --mail-type=END,FAIL
export PIXI_ENV=cuda
export NPROC=${SLURM_GPUS_ON_NODE:-1}
exec bash "$SMM_REPO/scripts/slurm/run.sh"
