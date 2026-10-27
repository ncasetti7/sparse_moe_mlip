"""Tests for validation metrics."""

import torch
from pytest import approx

from sparse_moe_mlip.data.packed import Batch
from sparse_moe_mlip.eval.metrics import GroupErrors


def _batch() -> Batch:
    mask = torch.tensor([[True, True], [True, False]])
    return Batch(
        z=mask.long(),
        pos=torch.zeros(2, 2, 3),
        mask=mask,
        forces=torch.zeros(2, 2, 3),
        energy=torch.zeros(2),
        charge=torch.zeros(2, dtype=torch.long),
        spin=torch.ones(2, dtype=torch.long),
        natoms=torch.tensor([2.0, 1.0]),
        source=torch.tensor([1, 0]),
    )


def test_group_errors_split_by_source_and_skip_padding() -> None:
    """Errors are averaged per group, per force component, and ignore padded atoms."""
    batch = _batch()
    forces = torch.zeros(2, 2, 3)
    forces[0] = 0.002
    forces[1, 0] = 0.004
    forces[1, 1] = 100.0
    errors = GroupErrors(["electrolytes", "biomolecules"])
    errors.add(batch.source, batch, torch.tensor([0.002, 0.003]), forces)
    out = errors.summary(energies=True)
    assert out["force_mae_biomolecules"] == approx(2)
    assert out["force_mae_electrolytes"] == approx(4)
    assert out["force_mae"] == approx((2 * 6 + 4 * 3) / 9)
    assert out["energy_mae_biomolecules"] == approx(1)
    assert out["energy_total_mae_electrolytes"] == approx(3)
