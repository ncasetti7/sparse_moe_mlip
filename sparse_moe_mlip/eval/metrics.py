"""Force and energy errors, overall, by charge/spin state, and by source subset."""

from collections.abc import Iterable, Sequence

import torch
from torch import Tensor, nn

from sparse_moe_mlip.data.packed import Batch
from sparse_moe_mlip.model.precision import Precision, precision_context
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


class GroupErrors:
    """Running absolute-error sums per molecule group, reduced across processes before reporting.

    Rows of `sums` are the force-component error, force components, per-atom energy error,
    total energy error, and molecules, each per group.
    """

    def __init__(self, names: Sequence[str]) -> None:
        """Start empty sums.

        Args:
            names: group names, indexed by group code
        """
        self.names = tuple(names)
        self.sums = torch.zeros(5, len(self.names), dtype=torch.float64)

    def add(self, group: Tensor, batch: Batch, energy: Tensor, forces: Tensor) -> None:
        """Accumulate errors for one batch.

        Args:
            group: group code per molecule
            batch: reference batch
            energy: predicted energies
            forces: predicted forces
        """
        m = batch.mask[..., None]
        e_abs = (energy.float() - batch.energy).abs()
        rows = (
            ((forces.float() - batch.forces).abs() * m).sum((1, 2)),
            3 * batch.natoms,
            e_abs / batch.natoms,
            e_abs,
            torch.ones_like(e_abs),
        )
        self.sums.index_add_(1, group.cpu(), torch.stack(rows).double().cpu())

    def reduce(self, device: torch.device) -> None:
        """Sum the error totals across processes.

        Args:
            device: device used for the collective
        """
        self.sums = all_reduce_sum(self.sums.to(device)).cpu()

    def summary(self, *, energies: bool) -> dict[str, float]:
        """Report mean absolute errors in meV/Å (forces) and meV or meV/atom (energies).

        Args:
            energies: also report each group's energy errors

        Returns:
            Overall and per-group errors
        """
        f_abs, f_count, e_atom, e_total, mols = self.sums
        out = {
            "force_mae": 1000 * float(f_abs.sum() / f_count.sum()),
            "energy_mae": 1000 * float(e_atom.sum() / mols.sum()),
            "energy_total_mae": 1000 * float(e_total.sum() / mols.sum()),
        }
        for g, name in enumerate(self.names):
            if mols[g] > 0:
                out[f"force_mae_{name}"] = 1000 * float(f_abs[g] / f_count[g])
                if energies:
                    out[f"energy_mae_{name}"] = 1000 * float(e_atom[g] / mols[g])
                    out[f"energy_total_mae_{name}"] = 1000 * float(e_total[g] / mols[g])
        return out


def evaluate(
    model: nn.Module,
    batches: Iterable[Batch],
    device: torch.device,
    *,
    precision: Precision,
    sources: Sequence[str] | None = None,
) -> dict[str, float]:
    """Compute validation errors over every batch on this process, reduced across processes.

    Args:
        model: model to evaluate
        batches: CPU batches assigned to this process
        device: device to run on
        precision: precision of the forward passes
        sources: source names indexed by `Batch.source`, to also report per-source errors

    Returns:
        Overall, per-charge/spin-group, and optionally per-source mean absolute errors
    """
    by_state = GroupErrors(GROUPS)
    by_source = None if sources is None else GroupErrors(sources)
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for cpu_batch in batches:
            batch = cpu_batch.to(device)
            with precision_context(precision, device.type):
                energy, forces = model(batch.z, batch.pos, batch.mask, batch.charge, batch.spin)
            by_state.add(charge_spin_group(batch.charge, batch.spin), batch, energy, forces)
            if by_source is not None:
                by_source.add(batch.source, batch, energy, forces)
    model.train(was_training)
    by_state.reduce(device)
    out = by_state.summary(energies=False)
    if by_source is not None:
        by_source.reduce(device)
        out |= by_source.summary(energies=True)
    return out
