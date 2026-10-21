"""Force and energy errors, overall and by charge/spin state."""

from collections.abc import Iterable
from dataclasses import dataclass, field

import torch
from torch import Tensor, nn

from sparse_moe_mlip.data.packed import Batch
from sparse_moe_mlip.train.distributed import all_reduce_sum

GROUPS = ("neutral_closed", "charged_closed", "neutral_open", "charged_open")


def charge_spin_group(charge: Tensor, spin: Tensor) -> Tensor:
    """Classify molecules as neutral or charged and closed- or open-shell.

    Args:
        charge: total charge per molecule
        spin: spin multiplicity per molecule

    Returns:
        Index into `GROUPS` per molecule

    Examples:
        >>> charge_spin_group(torch.tensor([0, 1, 0, -2]), torch.tensor([1, 1, 2, 3])).tolist()
        [0, 1, 2, 3]
    """
    return (charge != 0).long() + 2 * (spin != 1).long()


@dataclass(slots=True)
class ErrorSums:
    """Running absolute-error sums, reduced across processes before reporting.

    Attributes:
        force_abs: summed absolute force-component error per group
        force_count: force components per group
        energy_abs: summed absolute per-atom energy error per group
        energy_count: molecules per group
    """

    force_abs: Tensor = field(default_factory=lambda: torch.zeros(len(GROUPS), dtype=torch.float64))
    force_count: Tensor = field(
        default_factory=lambda: torch.zeros(len(GROUPS), dtype=torch.float64)
    )
    energy_abs: Tensor = field(
        default_factory=lambda: torch.zeros(len(GROUPS), dtype=torch.float64)
    )
    energy_count: Tensor = field(
        default_factory=lambda: torch.zeros(len(GROUPS), dtype=torch.float64)
    )

    def add(self, batch: Batch, energy: Tensor, forces: Tensor) -> None:
        """Accumulate errors for one batch.

        Args:
            batch: reference batch
            energy: predicted energies
            forces: predicted forces
        """
        group = charge_spin_group(batch.charge, batch.spin).cpu()
        m = batch.mask[..., None]
        f_err = ((forces.float() - batch.forces).abs() * m).sum((1, 2)).double().cpu()
        e_err = ((energy.float() - batch.energy).abs() / batch.natoms).double().cpu()
        ones = torch.ones_like(e_err)
        self.force_abs.index_add_(0, group, f_err)
        self.force_count.index_add_(0, group, 3 * batch.natoms.double().cpu())
        self.energy_abs.index_add_(0, group, e_err)
        self.energy_count.index_add_(0, group, ones)

    def reduce(self, device: torch.device) -> None:
        """Sum the error totals across processes.

        Args:
            device: device used for the collective
        """
        for name in ("force_abs", "force_count", "energy_abs", "energy_count"):
            setattr(self, name, all_reduce_sum(getattr(self, name).to(device)).cpu())

    def summary(self) -> dict[str, float]:
        """Report mean absolute errors in meV/Å (forces) and meV/atom (energies).

        Returns:
            Overall and per-group errors
        """
        out = {
            "force_mae": 1000 * float(self.force_abs.sum() / self.force_count.sum()),
            "energy_mae": 1000 * float(self.energy_abs.sum() / self.energy_count.sum()),
        }
        for g, name in enumerate(GROUPS):
            if self.force_count[g] > 0:
                out[f"force_mae_{name}"] = 1000 * float(self.force_abs[g] / self.force_count[g])
        return out


def evaluate(
    model: nn.Module, batches: Iterable[Batch], device: torch.device, *, bf16: bool
) -> dict[str, float]:
    """Compute validation errors over every batch on this process, reduced across processes.

    Args:
        model: model to evaluate
        batches: CPU batches assigned to this process
        device: device to run on
        bf16: run the forward pass in bf16 autocast

    Returns:
        Overall and per-group mean absolute errors
    """
    sums = ErrorSums()
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for cpu_batch in batches:
            batch = cpu_batch.to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                energy, forces = model(batch.z, batch.pos, batch.mask, batch.charge, batch.spin)
            sums.add(batch, energy, forces)
    model.train(was_training)
    sums.reduce(device)
    return sums.summary()
