"""Run configuration loaded from YAML."""

import os
from enum import StrEnum
from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from sparse_moe_mlip.model import (
    BlockStyle,
    ChargeSpin,
    ElementGroups,
    Embedding,
    Gate,
    Init,
    ModelConfig,
    Routing,
)
from sparse_moe_mlip.model.precision import Precision


class Schedule(StrEnum):
    """Learning-rate schedules after linear warmup."""

    COSINE = "cosine"
    WSD = "wsd"
    CONSTANT = "constant"
    PLATEAU = "plateau"


class Loss(StrEnum):
    """Error measures for the training loss."""

    L2MAE = "l2mae"
    MAE = "mae"
    MSE = "mse"


class Optimizer(StrEnum):
    """Optimizers.

    `ADAMW` updates every parameter with AdamW. `MUON` updates the transformer blocks' weight
    matrices with Muon and the rest with AdamW, as in Kreiman et al.'s released code.
    """

    ADAMW = "adamw"
    MUON = "muon"


class MuonStyle(StrEnum):
    """How Muon shapes each weight matrix's update.

    `KELLER` follows Jordan et al.'s reference: each stored matrix is orthogonalized whole and
    its update scaled by sqrt(max(1, out / in)). `KREIMAN` follows the Moonlight-style kernel
    Kreiman et al.'s released code runs (motif-technologies/optimizer): fused projections (query,
    key, value; SwiGLU gate and value) are orthogonalized as the separate matrices they replace,
    each update scaled by 0.2 sqrt(max(rows, cols)) so its size matches AdamW's; their code gives
    AdamW the same learning rate, so set `lr` to `muon_lr`.
    """

    KELLER = "keller"
    KREIMAN = "kreiman"


class TargetScaling(StrEnum):
    """Loss units.

    `NONE` keeps raw errors (eV/Å and eV per atom). `STD` divides force and energy errors by
    the training set's standard deviations, as in Kreiman et al.'s released code.
    """

    NONE = "none"
    STD = "std"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelSection(_Strict):
    """Architecture hyperparameters (see `ModelConfig`)."""

    d: int = 512
    heads: int = 8
    layers: int = 6
    experts: int = 8
    ffn_mult: int = 4
    routing: Routing = Routing.ELEMENT
    element_groups: ElementGroups = ElementGroups.CHEMISTRY
    gate: Gate = Gate.SIGMOID
    balance_band: float = Field(1.0, ge=1)
    num_elements: int = 100
    charge_spin: ChargeSpin = ChargeSpin.TOKENS
    block: BlockStyle = BlockStyle.LLAMA
    direct_forces: bool = True
    ffn_matched: bool = True
    head_mult: int = Field(1, ge=1)
    bias: bool = False
    embedding: Embedding = Embedding.SUM
    registers: int = Field(0, ge=0)
    init: Init = Init.DEFAULT
    norm_fp32: bool = False
    norm_eps: float | None = None
    shared_ffn: bool = False
    readout_norm: bool = False
    qk_norm: bool = False

    def build(self) -> ModelConfig:
        """Convert to the model's configuration.

        Returns:
            Model configuration
        """
        return ModelConfig(**self.model_dump())


class DataSection(_Strict):
    """Training and validation data.

    `val` names one or more validation sets; the first selects the best checkpoint. Each
    optimizer step averages `global_batch_size` molecules, accumulated over micro-batches of
    `micro_batch_size` molecules per GPU. `bucket` is the number of micro-batches whose
    molecules are sorted by size together to reduce padding (`None` disables bucketing); each
    optimizer step then draws its micro-batches from random size groups.
    """

    train: Path
    val: dict[str, Path] = Field(min_length=1)
    reference: Path | None = None
    global_batch_size: int = 2048
    micro_batch_size: int = 64
    val_batch_size: int = 128
    bucket: int | None = 32
    rotate: bool = True
    workers: int = 4

    @property
    def primary_val(self) -> str:
        """Name of the validation set that selects the best checkpoint."""
        return next(iter(self.val))

    def accumulation(self, world: int) -> int:
        """Return the micro-batches each GPU accumulates per optimizer step.

        Args:
            world: number of GPUs

        Returns:
            Micro-batches per optimizer step

        Raises:
            ValueError: the global batch is not a whole number of micro-batches on every GPU

        Examples:
            >>> DataSection(train="t", val={"v": "v"}).accumulation(8)
            4
        """
        per_round = self.micro_batch_size * world
        if self.global_batch_size % per_round:
            raise ValueError(
                f"global_batch_size {self.global_batch_size} is not a multiple of "
                f"micro_batch_size x GPUs = {per_round}"
            )
        return self.global_batch_size // per_round


class OptimSection(_Strict):
    """Optimizer, loss, and learning-rate schedule.

    Defaults follow the graph-free transformer's recipe (Kreiman et al., arXiv 2510.02259),
    except the force loss, which is the per-atom error-vector length used by eSEN and UMA.
    As in that recipe, an instability restarts training from the last checkpoint at half the
    learning rate, at most `max_restarts` times. A step with a non-finite gradient is skipped;
    only a run of such steps or a divergence, `diverge_patience` consecutive steps above
    `diverge_factor` times the running average (`diverge_factor: None` disables this),
    restarts automatically. A smaller excursion,
    `warn_patience` steps above `warn_factor` times the average, is reported by log and email and
    left for a person to judge (`smm restart`); single outlier batches are common and do not count.
    With `optimizer: muon`, the blocks' weight matrices use `muon_lr` and `muon_weight_decay`
    and everything else uses AdamW with `lr` and `weight_decay`; the schedule scales both.
    `decay_vectors: false` exempts biases and norm gains from weight decay, as Hugging Face's
    Trainer (used by Kreiman et al.) does.
    `experts_adamw: true` (Muon only) moves the routed experts' weight matrices to AdamW with `lr`
    and `weight_decay`, keeping Muon for attention and dense FFNs: Muon's fixed-size orthogonalized
    update may amplify the noisy gradients of experts that see few tokens per step.
    `expert_lr_mult` multiplies the learning rate of every routed expert parameter (weights and
    biases of feed-forward layers with more than one expert), whichever optimizer holds it, and the
    schedule scales it with the rest: upcycled experts start as copies of a dense layer and need to
    move further than the shared weights, which a low learning rate keeps near the dense solution.
    `schedule: plateau` holds the peak after warmup and multiplies every learning rate by
    `plateau_factor` whenever the primary validation force error has not improved on its reference
    by more than the relative `plateau_threshold` for `plateau_patience` evaluations (the reference
    moves only on such an improvement, as in PyTorch's ReduceLROnPlateau). After `plateau_cuts`
    reductions the next plateau ends training; `epochs` is then only an upper limit.
    """

    optimizer: Optimizer = Optimizer.ADAMW
    lr: float = 3e-4
    weight_decay: float = 1e-3
    muon_lr: float = 0.01
    muon_weight_decay: float = 1e-4
    muon_style: MuonStyle = MuonStyle.KELLER
    decay_vectors: bool = True
    experts_adamw: bool = False
    expert_lr_mult: float = Field(1.0, gt=0)
    epochs: int = 100
    warmup_fraction: float = Field(0.1, ge=0, lt=1)
    schedule: Schedule = Schedule.COSINE
    min_lr_mult: float = 0.05
    decay_fraction: float = 0.2
    plateau_patience: int = Field(3, ge=1)
    plateau_threshold: float = Field(0.01, ge=0, lt=1)
    plateau_factor: float = Field(0.5, gt=0, lt=1)
    plateau_cuts: int = Field(6, ge=0)
    grad_clip: float = 100
    loss: Loss = Loss.L2MAE
    energy_weight: float = 1
    target_scaling: TargetScaling = TargetScaling.NONE
    diverge_factor: float | None = Field(5.0, gt=1)
    diverge_patience: int = Field(500, ge=1)
    warn_factor: float = Field(2.0, gt=1)
    warn_patience: int = Field(20, ge=1)
    max_restarts: int = 5


class RunSection(_Strict):
    """Output, precision, logging, checkpointing, and time limits.

    `log_every` optimizer steps, the training loss and force error averaged over those steps
    are appended to `steps.csv`. A new run can start from `init_from`'s weights; with
    `init_optimizer` it also takes that checkpoint's optimizer state (momenta, not learning
    rates), so a branch such as a cooldown continues the same optimization.

    `precision` sets the training forward and backward passes (bf16 or fp32; fp16 training would
    need loss scaling). `val_precision` sets the validation passes, which also drive the plateau
    schedule; by default it follows `precision`.
    """

    out_dir: Path
    seed: int = 0
    precision: Precision = Precision.BF16
    val_precision: Precision | None = None
    eval_every: int = 1
    log_every: int = 100
    checkpoint_minutes: float = 30
    max_hours: float | None = None
    init_from: Path | None = None
    init_optimizer: bool = False

    @field_validator("precision")
    @classmethod
    def _no_fp16_training(cls, value: Precision) -> Precision:
        if value == Precision.FP16:
            raise ValueError("fp16 training needs loss scaling, which is not implemented")
        return value

    @property
    def eval_precision(self) -> Precision:
        """Precision of the validation passes."""
        return self.val_precision or self.precision


class RunConfig(_Strict):
    """Complete training run configuration."""

    model: ModelSection = Field(default_factory=ModelSection)
    data: DataSection
    optim: OptimSection = Field(default_factory=OptimSection)
    run: RunSection

    @classmethod
    def from_yaml(cls, path: Path) -> Self:
        """Load and validate a YAML configuration file, expanding `$VAR` environment variables.

        Args:
            path: YAML file

        Returns:
            Validated configuration
        """
        return cls.model_validate(yaml.safe_load(os.path.expandvars(path.read_text())))

    def to_yaml(self, path: Path) -> None:
        """Write the configuration as YAML.

        Args:
            path: output file
        """
        path.write_text(yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False))
