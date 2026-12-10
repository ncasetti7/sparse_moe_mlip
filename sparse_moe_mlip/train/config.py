"""Run configuration loaded from YAML."""

import os
from enum import StrEnum
from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict, Field

from sparse_moe_mlip.model import ModelConfig, Routing


class Schedule(StrEnum):
    """Learning-rate schedules after linear warmup.

    `COSINE` decays to `min_lr_mult` times the peak over the run. `PLATEAU` holds the peak and
    multiplies every learning rate by `plateau_factor` whenever the validation force error stops
    improving, ending training after `plateau_cuts` reductions.
    """

    COSINE = "cosine"
    PLATEAU = "plateau"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelSection(_Strict):
    """Architecture hyperparameters (see `ModelConfig`)."""

    d: int = 1024
    heads: int = 8
    layers: int = 12
    experts: int = 1
    ffn_mult: int = 4
    routing: Routing = Routing.ELEMENT

    def build(self) -> ModelConfig:
        """Convert to the model's configuration.

        Returns:
            Model configuration
        """
        return ModelConfig(**self.model_dump())


class DataSection(_Strict):
    """Training and validation data.

    `val` names one or more validation sets; the first selects the best checkpoint and drives the
    plateau schedule. `reference` is the fitted energy reference (`smm reference`); if unset, it
    is fitted to the training set and saved in the run directory. Each optimizer step averages
    `global_batch_size` molecules, accumulated over micro-batches of `micro_batch_size` molecules
    per GPU. `bucket` is the number of micro-batches whose molecules are sorted by size together
    to reduce padding (`None` disables bucketing); each optimizer step then draws its
    micro-batches from random size groups.
    """

    train: Path
    val: dict[str, Path] = Field(min_length=1)
    reference: Path | None = None
    global_batch_size: int = 2048
    micro_batch_size: int = 64
    val_batch_size: int = 128
    bucket: int | None = 32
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
    """Optimizer and learning-rate schedule.

    Weight matrices inside the transformer blocks are updated with Muon (`muon_lr`,
    `muon_weight_decay`); the loss-free routers' gates and all other parameters use AdamW (`lr`,
    `weight_decay`), with biases and norm gains exempt from weight decay. The schedule scales both
    learning rates. The loss is the sum of the per-atom energy mean absolute error and the force
    L2 error, each divided by its standard deviation over the training set.

    An instability restarts training from the last checkpoint at half the learning rate, at most
    `max_restarts` times. A step with a non-finite gradient is skipped; only a run of such steps or
    a divergence, `diverge_patience` consecutive steps above `diverge_factor` times the running
    loss average, restarts automatically. A smaller excursion, `warn_patience` steps above
    `warn_factor` times the average, is logged and left for a person to judge (`smm restart`).

    With `schedule: plateau`, the learning rate is cut whenever the primary validation force error
    has not improved on its reference by more than the relative `plateau_threshold` for
    `plateau_patience` evaluations (the reference moves only on such an improvement, as in
    PyTorch's ReduceLROnPlateau). After `plateau_cuts` reductions the next plateau ends training;
    `epochs` is then only an upper limit.
    """

    lr: float = 3.125e-5
    weight_decay: float = 0.1
    muon_lr: float = 1.25e-3
    muon_weight_decay: float = 0.1
    epochs: int = 100
    warmup_fraction: float = Field(0.025, ge=0, lt=1)
    schedule: Schedule = Schedule.COSINE
    min_lr_mult: float = 0.05
    plateau_patience: int = Field(3, ge=1)
    plateau_threshold: float = Field(0.01, ge=0, lt=1)
    plateau_factor: float = Field(0.5, gt=0, lt=1)
    plateau_cuts: int = Field(6, ge=0)
    grad_clip: float = 10
    diverge_factor: float | None = Field(2.0, gt=1)
    diverge_patience: int = Field(100, ge=1)
    warn_factor: float = Field(2.0, gt=1)
    warn_patience: int = Field(20, ge=1)
    max_restarts: int = 5


class RunSection(_Strict):
    """Output, logging, checkpointing, and time limits.

    Training runs under bf16 autocast, and so do the validation passes during training. Every
    `log_every` optimizer steps, the training loss and force error averaged over those steps are
    appended to `steps.csv`. A new run can start from the weights of `init_from`: the first stage's
    best checkpoint for continued dense training, or a converted model (`smm moefy`) for MoE
    fine-tuning.
    """

    out_dir: Path
    seed: int = 0
    eval_every: int = 1
    log_every: int = 100
    checkpoint_minutes: float = 15
    max_hours: float | None = None
    init_from: Path | None = None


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
