"""Run configuration loaded from YAML."""

import os
from enum import StrEnum
from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict, Field

from sparse_moe_mlip.model import Backend, ModelConfig, Routing


class Schedule(StrEnum):
    """Learning-rate schedules after linear warmup."""

    COSINE = "cosine"
    WSD = "wsd"
    CONSTANT = "constant"


class Precision(StrEnum):
    """Numerical precision of the forward and backward passes."""

    BF16 = "bf16"
    FP32 = "fp32"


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
    num_elements: int = 100
    charge_spin: bool = True
    direct_forces: bool = True
    backend: Backend = Backend.AUTO

    def build(self) -> ModelConfig:
        """Convert to the model's configuration.

        Returns:
            Model configuration
        """
        return ModelConfig(**self.model_dump())


class DataSection(_Strict):
    """Training and validation data."""

    train: Path
    val: Path
    reference: Path | None = None
    batch_size: int = 64
    val_batch_size: int = 128
    rotate: bool = True
    workers: int = 4


class OptimSection(_Strict):
    """Optimizer and learning-rate schedule."""

    lr: float = 1e-4
    weight_decay: float = 0
    epochs: int = 100
    warmup_epochs: float = 2
    schedule: Schedule = Schedule.COSINE
    min_lr_mult: float = 0.05
    decay_fraction: float = 0.2
    grad_clip: float = 1
    energy_weight: float = 0.1


class RunSection(_Strict):
    """Output, precision, checkpointing, and time limits."""

    out_dir: Path
    seed: int = 0
    precision: Precision = Precision.BF16
    eval_every: int = 1
    checkpoint_minutes: float = 30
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
