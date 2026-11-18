"""Timing benchmarks for training steps and inference, run at production size by default."""

import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from sparse_moe_mlip.model import AtomTransformer, ModelConfig
from sparse_moe_mlip.model.precision import Precision, precision_context

PRODUCTION = ModelConfig(d=2048, heads=16, layers=12, experts=8, ffn_mult=4)
OMOL_4M = 3_960_000


@dataclass(frozen=True, slots=True)
class Timing:
    """Measured cost of one configuration.

    Attributes:
        total_params: total parameters
        active_params: parameters used per atom
        ms: milliseconds per call
        molecules: molecules per call
        peak_gb: peak GPU memory allocated during the timed calls (0 on CPU)
    """

    total_params: int
    active_params: int
    ms: float
    molecules: int
    peak_gb: float = 0.0

    @property
    def gpu_hours_per_4m_epoch(self) -> float:
        """GPU-hours for one pass over the OMol25 4M split at this per-molecule cost."""
        return self.ms / self.molecules * OMOL_4M / 3.6e6


def synthetic_batch(
    molecules: int, atoms: int, device: torch.device, seed: int = 0
) -> tuple[Tensor, Tensor, Tensor]:
    """Build a batch of random organic-like molecules of equal size.

    Args:
        molecules: molecules in the batch
        atoms: atoms per molecule
        device: device of the tensors
        seed: random seed

    Returns:
        Atomic numbers, positions, and mask

    Examples:
        >>> z, pos, mask = synthetic_batch(2, 5, torch.device("cpu"))
        >>> tuple(pos.shape), bool(mask.all())
        ((2, 5, 3), True)
    """
    g = torch.Generator().manual_seed(seed)
    elements = torch.tensor([1, 1, 6, 6, 7, 8])
    z = elements[torch.randint(len(elements), (molecules, atoms), generator=g)]
    pos = torch.randn(molecules, atoms, 3, generator=g) * atoms ** (1 / 3)
    return z.to(device), pos.to(device), torch.ones_like(z, dtype=torch.bool).to(device)


def _time(fn: Callable[[], object], reps: int, warmup: int, device: torch.device) -> float:
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    for _ in range(warmup):
        fn()
    sync()
    start = time.perf_counter()
    for _ in range(reps):
        fn()
    sync()
    return (time.perf_counter() - start) / reps * 1e3


def time_training_step(
    cfg: ModelConfig,
    batch: tuple[Tensor, Tensor, Tensor],
    *,
    precision: Precision = Precision.BF16,
    reps: int = 20,
    warmup: int = 3,
) -> Timing:
    """Time a full optimizer step: forward, loss, backward, clipping, and AdamW update.

    Args:
        cfg: model configuration
        batch: atomic numbers, positions, and mask on the target device
        precision: precision of the forward and backward passes
        reps: timed steps
        warmup: untimed steps first

    Returns:
        Cost per step
    """
    z, pos, mask = batch
    device = pos.device
    model = AtomTransformer(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    target = torch.randn_like(pos) * 0.05

    def step() -> None:
        opt.zero_grad(set_to_none=True)
        with precision_context(precision, device.type):
            energy, forces = model(z, pos, mask)
        loss = (forces.float() - target).pow(2).mean() + energy.float().pow(2).mean() * 1e-6
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        opt.step()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    ms = _time(step, reps, warmup, device)
    total, active = model.parameter_counts()
    return Timing(total, active, ms, z.shape[0], _peak_gb(device))


def _peak_gb(device: torch.device) -> float:
    return torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0


def time_inference(
    cfg: ModelConfig,
    batch: tuple[Tensor, Tensor, Tensor],
    *,
    precision: Precision = Precision.BF16,
    cast: bool = False,
    reps: int = 20,
    warmup: int = 5,
) -> Timing:
    """Time a forward pass without gradients (direct forces).

    Args:
        cfg: model configuration
        batch: atomic numbers, positions, and mask on the target device
        precision: precision of the matrix multiplications
        cast: cast the whole model, coordinates included, to the precision instead of
            autocasting, which also puts the residual stream and heads in that precision (the
            behavior of the benchmark before autocast was available here; faster but not the
            accuracy of the trained model)
        reps: timed calls
        warmup: untimed calls first

    Returns:
        Cost per call
    """
    z, pos, mask = batch
    model = AtomTransformer(replace(cfg, direct_forces=True)).to(pos.device).eval()
    if cast:
        model = model.to(precision.dtype)
        pos = pos.to(precision.dtype)

    def call() -> None:
        context = nullcontext() if cast else precision_context(precision, pos.device.type)
        with torch.no_grad(), context:
            model(z, pos, mask)

    ms = _time(call, reps, warmup, pos.device)
    total, active = model.parameter_counts()
    return Timing(total, active, ms, z.shape[0])


def dense_equivalent(cfg: ModelConfig) -> ModelConfig:
    """Return the dense model with the same total parameters as a mixture-of-experts model.

    Args:
        cfg: mixture-of-experts configuration

    Returns:
        Dense configuration whose single expert is `experts` times wider

    Examples:
        >>> dense_equivalent(ModelConfig(experts=8, ffn_mult=4)).ffn_mult
        32
    """
    return replace(cfg, experts=1, ffn_mult=cfg.ffn_mult * cfg.experts)
