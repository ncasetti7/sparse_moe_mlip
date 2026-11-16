"""Atomic checkpointing of model, optimizer, and progress for exact resumption."""

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn


@dataclass(slots=True)
class Progress:
    """Training progress saved with each checkpoint.

    Attributes:
        epoch: current epoch
        step_in_epoch: optimizer steps already taken in the current epoch
        step: optimizer steps taken
        best_val: best validation force MAE so far
        best_epoch: epoch of the best validation force MAE
        done: whether training has finished
        lr_scale: learning-rate factor, halved at each restart after a loss spike
        restarts: restarts after loss spikes so far
        plateau_ref: validation error that last counted as an improvement, for `schedule: plateau`
        plateau_waited: evaluations since `plateau_ref` was set
        plateau_cuts: learning-rate reductions on plateaus so far
    """

    epoch: int = 0
    step_in_epoch: int = 0
    step: int = 0
    best_val: float = float("inf")
    best_epoch: int = -1
    done: bool = False
    lr_scale: float = 1.0
    restarts: int = 0
    plateau_ref: float = float("inf")
    plateau_waited: int = 0
    plateau_cuts: int = 0


def save(path: Path, model: nn.Module, opt: torch.optim.Optimizer, progress: Progress) -> None:
    """Write a checkpoint, replacing any previous file only once the new one is complete.

    Args:
        path: checkpoint file
        model: model (unwrapped from DDP)
        opt: optimizer
        progress: training progress
    """
    tmp = path.with_suffix(".tmp")
    torch.save(
        {"model": model.state_dict(), "opt": opt.state_dict(), "progress": asdict(progress)}, tmp
    )
    tmp.replace(path)


def load(path: Path, model: nn.Module, opt: torch.optim.Optimizer | None = None) -> Progress:
    """Restore model (and optionally optimizer) state from a checkpoint.

    Args:
        path: checkpoint file
        model: model to load into
        opt: optimizer to load into, if resuming rather than fine-tuning

    Returns:
        Saved training progress
    """
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    if opt is not None:
        opt.load_state_dict(state["opt"])
    return Progress(**state["progress"])


def read_progress(path: Path) -> Progress:
    """Read only the training progress from a checkpoint.

    Args:
        path: checkpoint file

    Returns:
        Saved training progress
    """
    return Progress(**torch.load(path, map_location="cpu", weights_only=True)["progress"])
