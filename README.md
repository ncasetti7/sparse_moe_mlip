# Sparse MoE MLIP

[![License](https://img.shields.io/github/license/ncasetti7/sparse_moe_mlip)](https://github.com/ncasetti7/sparse_moe_mlip/blob/master/LICENSE)
[![Pixi Badge](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/prefix-dev/pixi/main/assets/badge/v0.json)](https://pixi.sh)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![GitHub Workflow Status](https://img.shields.io/github/actions/workflow/status/ncasetti7/sparse_moe_mlip/test.yml?branch=master&logo=github-actions)](https://github.com/ncasetti7/sparse_moe_mlip/actions)

Code for *Sparse Mixture of Experts for Accelerating Machine-Learned Interatomic Potentials*
(Casetti and Coley).

A graph-free transformer machine-learned interatomic potential (MLIP) whose per-atom
feed-forward layers are a sparse mixture of experts (MoE): each atom is evaluated by a single
expert per layer, so the total parameter count grows with the number of experts while the cost
per atom stays that of one expert. Atoms are routed either by chemical element (H, C, O, N,
halogens, other p-block elements, transition metals, other metals) or by a learned router
balanced without an auxiliary loss. The MoE models are built from a trained dense model by
layer-wise conversion of its feed-forward layers into experts, followed by fine-tuning.

The transformer follows the graph-free transformer of Kreiman et al. (arXiv 2510.02259): each
atom is a token, attention spans the whole molecule, molecular charge and spin enter as two
extra tokens alongside seven learned register tokens, and LLaMA 2 blocks with query-key
normalization feed direct energy and force heads.

## Installation

Environments are managed with [pixi](https://pixi.sh):

| Environment | PyTorch | Use |
|---|---|---|
| `default` | CPU | running on CPU |
| `dev` | CPU | tests, linting, type checking, converting OMol25 shards |
| `cuda` | CUDA 13.0 | NVIDIA GPUs |
| `rocm` | ROCm 7.2 | AMD GPUs |

```sh
pixi install --frozen -e dev      # or -e cuda / -e rocm on a GPU machine
pixi run --frozen test
```

## Data

Training reads a packed dataset: flat per-atom arrays (atomic numbers, positions, forces) and
per-molecule arrays (energy, charge, spin, source subset) with offsets, memory-mapped at load
time. Convert the OMol25 4M training split and the validation split from their `.aselmdb` shards
once, then draw the 20,000-molecule validation subset used during training (each source keeps
its share of the full set) and fit the reference energies:

```sh
export SMM_DATA=/path/to/packed SMM_RUNS=/path/to/runs
pixi run --frozen -e dev smm-convert /path/to/train_4M $SMM_DATA/train
pixi run --frozen -e dev smm-convert /path/to/val $SMM_DATA/val
pixi run --frozen -e dev smm subset $SMM_DATA/val $SMM_DATA/val_20k --n 20000
pixi run --frozen -e dev smm reference $SMM_DATA/train $SMM_DATA/reference.json
```

## Reproducing the paper

Each run is one YAML file in [configs/paper](configs/paper); paths use `${SMM_DATA}` and
`${SMM_RUNS}`. Every optimizer step averages 2,048 molecules, accumulated over per-GPU
micro-batches, so results do not depend on the number of GPUs as long as it divides the global
batch. Training runs on one or more GPUs of a single node:

```sh
pixi run --frozen -e cuda torchrun --standalone --nproc-per-node=4 \
    -m sparse_moe_mlip train configs/paper/dense_218m.yaml
```

1. **Dense models.** Train each of the 143M, 218M, and 1.28B models in two stages: a cosine
   schedule from random initialization (`dense_*.yaml`), then continued training from that
   stage's best checkpoint with a learning rate halved on validation plateaus
   (`dense_*_plateau.yaml`). The second stage gives the reported dense models.
2. **Conversion.** Convert the 1.28B model into each MoE model. Conversion runs on one GPU:

   ```sh
   for moe in element_k8 learned_k8 learned_k16; do
       pixi run --frozen -e cuda smm moefy configs/paper/dense_1.28b_plateau.yaml \
           $SMM_RUNS/dense_1.28b_plateau/best.pt configs/paper/moe_$moe.yaml \
           $SMM_RUNS/moefy/$moe.pt
   done
   ```

3. **Fine-tuning.** Train `moe_element_k8.yaml`, `moe_learned_k8.yaml`, and
   `moe_learned_k16.yaml`, which start from the converted checkpoints.
4. **Evaluation.** Evaluate each model's `best.pt` on the full validation split in fp32. The
   split can be divided into shards, one per GPU or job, and merged afterwards:

   ```sh
   for i in 0 1 2 3; do
       CUDA_VISIBLE_DEVICES=$i pixi run --frozen -e cuda smm eval configs/paper/moe_element_k8.yaml \
           $SMM_RUNS/moe_element_k8/best.pt $SMM_DATA/val $SMM_RUNS/eval/moe_element_k8 \
           --shard $i --shards 4 &
   done; wait
   pixi run --frozen -e cuda smm merge $SMM_RUNS/eval/moe_element_k8
   ```

   `result.json` reports force and energy mean absolute errors overall, by charge and spin
   state, and by OMol25 source.
5. **Inference time.** Time every model on the same 4,096 validation molecules at batch sizes
   from 8k to 256k tokens with TF32 matrix multiplication; the fastest batch size of each model
   is broken down into attention, routing, expert, and other operations:

   ```sh
   pixi run --frozen -e cuda smm bench $SMM_DATA/val timing.json \
       dense_218m=$SMM_RUNS/dense_218m_plateau moe_element_k8=$SMM_RUNS/moe_element_k8
   ```

## Training runs

Runs write `config.yaml`, `metrics.csv` (per epoch), `steps.csv` (every `log_every` steps),
`expert_loads.csv` (learned routing), TensorBoard logs, `last.pt`, and `best.pt` to their output
directory, and resume from `last.pt` when restarted. A non-finite or diverging loss restarts
training from the last checkpoint at half the learning rate; `smm restart RUN` requests the same
by hand for the next job, and `smm status RUN` exits with code 3 while a run is unfinished.

On a Slurm cluster, [scripts/slurm/submit.sh](scripts/slurm/submit.sh) submits a job that trains
until shortly before its walltime limit, checkpoints, and resubmits itself until the run
finishes. Cluster settings are passed through to `sbatch`:

```sh
scripts/slurm/submit.sh configs/paper/dense_218m.yaml -p gpu --gpus=4 -c 32 --mem=256G -t 2-00:00:00
```

## Credits

This package was created with [Cookiecutter](https://github.com/audreyr/cookiecutter) and the
[jevandezande/pixi-cookiecutter](https://github.com/jevandezande/pixi-cookiecutter) project
template.
