#!/bin/bash
# MIT Engaging (NVIDIA), one 4-GPU job on any free H100/H200/B200 node. Submit with
#   scripts/slurm/submit.sh engaging configs/d2048_dense.yaml
# Per-user caps: mit_preemptable 4 GPUs; ou_cheme_gpu 16 GPUs for the whole group.
#SBATCH -p pi_ccoley,ou_cheme_gpu,mit_preemptable
#SBATCH -N 1
#SBATCH --gpus=4
#SBATCH -c 32
#SBATCH --mem=256G
#SBATCH -t 2-00:00:00
#SBATCH --requeue
#SBATCH --mail-type=END,FAIL
export PIXI_ENV=cuda
export NPROC=${SLURM_GPUS_ON_NODE:-4}
# Rocky 8 nodes ship a libstdc++ too old for the PyPI numpy wheel; use the environment's.
export LD_LIBRARY_PATH=$SMM_REPO/.pixi/envs/$PIXI_ENV/lib:${LD_LIBRARY_PATH:-}
exec bash "$SMM_REPO/scripts/slurm/run.sh"
