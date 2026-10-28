# Sparse MoE MLIP

[![License](https://img.shields.io/github/license/ncasetti7/sparse_moe_mlip)](https://github.com/ncasetti7/sparse_moe_mlip/blob/master/LICENSE)
[![Pixi Badge](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/prefix-dev/pixi/main/assets/badge/v0.json)](https://pixi.sh)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Markdown style: rumdl](https://img.shields.io/badge/md%20style-rumdl-000000.svg)](https://rumdl.dev)
[![ty](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ty/main/assets/badge/v0.json)](https://github.com/astral-sh/ty)
[![GitHub Workflow Status](https://img.shields.io/github/actions/workflow/status/ncasetti7/sparse_moe_mlip/test.yml?branch=master&logo=github-actions)](https://github.com/ncasetti7/sparse_moe_mlip/actions)
[![Codecov](https://img.shields.io/codecov/c/github/ncasetti7/sparse_moe_mlip/master)](https://codecov.io/gh/ncasetti7/sparse_moe_mlip/branch/master)

Graph-free transformer machine-learned interatomic potential (MLIP) whose per-atom feed-forward
layers are a sparse mixture of experts: each atom is evaluated by a single expert, so total
parameters grow with the number of experts while the cost per atom stays that of one expert.
Atoms are routed either by element (fixed groups: H, C, O, N, halogens, other p-block,
transition metals, other metals) or by a learned gate balanced without an auxiliary loss.
The default block follows the LLaMA 2 backbone of the graph-free transformer (Kreiman et al.,
arXiv 2510.02259): RMSNorm, bias-free attention, SwiGLU experts, gated-MLP energy and force
heads, and molecular charge and spin as two global tokens with continuous values. The original
design (`block: classic`, `charge_spin: embed`) stays available for comparison and old
checkpoints.

## Environments

| Environment | PyTorch | Use |
|---|---|---|
| `default` | CPU | running on CPU |
| `dev` | CPU | tests, linting, type checking, converting OMol25 shards |
| `cuda` | CUDA 13.0 | NVIDIA GPUs (MIT Engaging) |
| `rocm` | ROCm 7.2 | AMD GPUs (AMD HPC Fund cluster) |

```sh
pixi install --frozen -e dev      # or -e cuda / -e rocm on a GPU cluster
pixi run --frozen test
```

## Data

Training reads a packed dataset: flat per-atom arrays (atomic numbers, positions, forces) and
per-molecule arrays (energy, charge, spin, source subset) with offsets, memory-mapped at load
time. Convert OMol25 `.aselmdb` shards once; the source subset is OMol25's `data_id`:

```sh
pixi run --frozen -e dev smm-convert /path/to/shards /path/to/packed/train
pixi run --frozen -e dev smm-convert /path/to/val_shards /path/to/packed/val
pixi run --frozen -e dev smm subset /path/to/packed/val /path/to/packed/val_20k --n 20000
```

`smm subset` keeps each source's share of the dataset, so a small validation set used during
training reflects the full one; report final numbers on the full validation set.

## Training

Each run is one YAML file in [configs](configs). Paths may use `${SMM_DATA}` and `${SMM_RUNS}`.
Defaults follow the graph-free transformer recipe (Kreiman et al., arXiv 2510.02259), except
the force loss: the length of each atom's force-error vector (`l2mae`, as in eSEN and UMA), plus
the per-atom energy MAE. Each optimizer step averages 2048 molecules, accumulated over per-GPU
micro-batches of similar-sized molecules to reduce padding. AdamW with weight decay 1e-3,
cosine decay after 10% warmup, gradient clipping at 100. `data.val` maps names to validation
sets; the first one selects `best.pt`.

```sh
export SMM_DATA=/path/to/packed SMM_RUNS=/path/to/runs
pixi run --frozen -e cuda smm train configs/d512_element_k8.yaml                   # one GPU
pixi run --frozen -e cuda torchrun --standalone --nproc-per-node=2 \
    -m sparse_moe_mlip train configs/d2048_element_k8.yaml                 # several GPUs
pixi run --frozen -e cuda smm eval configs/d512_element_k8.yaml $SMM_RUNS/d512_element_k8/best.pt
```

`smm eval` reports force and energy errors overall, by charge/spin state, and by source subset;
`--split` picks `train` or a validation set by name.

Runs write `config.yaml`, `reference.json`, `metrics.csv`, TensorBoard logs, `last.pt` and
`best.pt` to their output directory, and resume from `last.pt` when restarted.

On a Slurm cluster, submit through [scripts/slurm/submit.sh](scripts/slurm/submit.sh). The job
trains until shortly before its walltime limit, checkpoints, and resubmits itself until the run
finishes:

```sh
scripts/slurm/submit.sh engaging configs/d512_element_k8.yaml
scripts/slurm/submit.sh amd configs/d2048_element_k8.yaml
```

## Credits

This package was created with [Cookiecutter](https://github.com/audreyr/cookiecutter) and the [jevandezande/pixi-cookiecutter](https://github.com/jevandezande/pixi-cookiecutter) project template.
