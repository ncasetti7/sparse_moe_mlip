"""Process-group setup that works the same under NVIDIA (NCCL) and AMD (RCCL) builds."""

import os
from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass(frozen=True, slots=True)
class Context:
    """Where this process runs and how many processes share the job.

    Attributes:
        rank: global rank
        world: number of processes
        local_rank: rank on this node
        device: device this process uses
    """

    rank: int
    world: int
    local_rank: int
    device: torch.device

    @property
    def is_main(self) -> bool:
        """Whether this process writes logs and checkpoints."""
        return self.rank == 0


def setup() -> Context:
    """Initialize distributed training from `torchrun` variables, or a single process.

    The `nccl` backend maps to RCCL on ROCm builds of PyTorch, so no backend switch is needed.

    Returns:
        Process context
    """
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    if world > 1:
        if device.type == "cuda":
            dist.init_process_group("nccl", device_id=device)
        else:
            dist.init_process_group("gloo")
    return Context(rank=rank, world=world, local_rank=local_rank, device=device)


def all_reduce_sum(t: torch.Tensor) -> torch.Tensor:
    """Sum a tensor across processes in place (no-op for one process).

    Args:
        t: tensor to reduce

    Returns:
        Reduced tensor
    """
    if dist.is_initialized():
        dist.all_reduce(t)
    return t


def teardown() -> None:
    """Destroy the process group if one was created."""
    if dist.is_initialized():
        dist.destroy_process_group()
