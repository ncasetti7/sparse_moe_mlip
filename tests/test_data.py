"""Tests for the packed dataset, batching, and reference energies."""

from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from pytest import approx

from sparse_moe_mlip.data.packed import (
    PackedDataset,
    Structure,
    epoch_batches,
    stratified_subset,
    write_packed,
)
from sparse_moe_mlip.data.reference import fit_reference

RNG = np.random.default_rng(0)
ELEMENT_ENERGY = {1: -13.6, 6: -1030.0, 8: -2040.0}


def _molecule(n: int, charge: int = 0, spin: int = 1) -> Structure:
    numbers = RNG.choice(list(ELEMENT_ENERGY), size=n).astype(np.uint8)
    energy = sum(ELEMENT_ENERGY[int(z)] for z in numbers) + 0.5 * charge - 0.2 * (spin - 1)
    return Structure(
        numbers=numbers,
        positions=RNG.normal(size=(n, 3)).astype(np.float32),
        forces=RNG.normal(size=(n, 3)).astype(np.float32),
        energy=energy,
        charge=charge,
        spin=spin,
    )


MOLECULES = [_molecule(n, q, s) for n, q, s in [(3, 0, 1), (5, 1, 2), (2, -1, 2), (4, 0, 3)]]


def test_round_trip_preserves_molecules(tmp_path: Path) -> None:
    """Writing then reading a packed dataset returns the same molecules."""
    write_packed(tmp_path / "ds", MOLECULES)
    ds = PackedDataset(tmp_path / "ds")
    assert len(ds) == len(MOLECULES)
    for original, read in zip(MOLECULES, (ds[i] for i in range(len(ds))), strict=True):
        assert_array_equal(read.numbers, original.numbers)
        assert_allclose(read.positions, original.positions)
        assert_allclose(read.forces, original.forces)
        assert read.energy == approx(original.energy)
        assert (read.charge, read.spin) == (original.charge, original.spin)


def test_batch_pads_to_largest_molecule(tmp_path: Path) -> None:
    """Batches pad to the largest molecule and mask out padding atoms."""
    write_packed(tmp_path / "ds", MOLECULES)
    batch = PackedDataset(tmp_path / "ds").batch([0, 1, 2])
    assert batch.z.shape == (3, 5)
    assert batch.mask.sum(1).tolist() == [3, 5, 2]
    assert batch.forces[2, 2:].abs().sum().item() == 0
    assert batch.charge.tolist() == [0, 1, -1]


def test_ranks_draw_disjoint_equal_batches() -> None:
    """Distributed ranks get the same number of batches and never share a molecule."""
    per_rank = [list(epoch_batches(103, 4, epoch=3, rank=r, world=3)) for r in range(3)]
    assert len({len(b) for b in per_rank}) == 1
    seen = np.concatenate([np.concatenate(b) for b in per_rank])
    assert len(seen) == len(set(seen.tolist()))


def test_shuffle_changes_between_epochs() -> None:
    """Each epoch uses a different molecule order."""
    first = np.concatenate(list(epoch_batches(50, 5, epoch=0)))
    second = np.concatenate(list(epoch_batches(50, 5, epoch=1)))
    assert not np.array_equal(first, second)


def test_reference_recovers_element_charge_and_spin_terms(tmp_path: Path) -> None:
    """Least-squares reference recovers the energies used to generate the molecules."""
    sizes_charges_spins = [
        (int(RNG.integers(2, 8)), int(RNG.integers(-2, 3)), 1) for _ in range(80)
    ]
    sizes_charges_spins += [
        (int(RNG.integers(2, 8)), 0, int(RNG.integers(1, 4))) for _ in range(40)
    ]
    write_packed(tmp_path / "ds", [_molecule(n, q, s) for n, q, s in sizes_charges_spins])
    ds = PackedDataset(tmp_path / "ds")
    ref = fit_reference(ds, num_elements=10)
    assert ref.element[6] == approx(-1030.0, abs=1e-6)
    assert ref.charge == approx(0.5, abs=1e-6)
    assert ref.unpaired == approx(-0.2, abs=1e-6)
    assert_allclose(ref.baseline(ds), np.asarray(ds.field("energy")), atol=1e-6)


def test_size_buckets_reduce_padding() -> None:
    """Size bucketing cuts the padded atoms per batch while still covering the same molecules."""
    sizes = RNG.integers(5, 300, size=4000)
    plain = list(epoch_batches(4000, 64, epoch=0))
    bucketed = list(epoch_batches(4000, 64, epoch=0, sizes=sizes))
    padded = [sum(len(b) * sizes[b].max() for b in batches) for batches in (plain, bucketed)]
    assert padded[1] < 0.6 * padded[0]
    assert sorted(np.concatenate(plain).tolist()) == sorted(np.concatenate(bucketed).tolist())


def test_stratified_subset_keeps_source_shares(tmp_path: Path) -> None:
    """A stratified subset keeps each source's share and round-trips the source labels."""
    sources = ["biomolecules"] * 60 + ["electrolytes"] * 30 + ["metal_complexes"] * 10
    mols = [_molecule(3) for _ in sources]
    labeled = [
        Structure(m.numbers, m.positions, m.forces, m.energy, m.charge, m.spin, src)
        for m, src in zip(mols, sources, strict=True)
    ]
    write_packed(tmp_path / "ds", labeled)
    ds = PackedDataset(tmp_path / "ds")
    picked = [ds[int(i)].source for i in stratified_subset(ds, 20)]
    assert [picked.count(s) for s in ("biomolecules", "electrolytes", "metal_complexes")] == [
        12,
        6,
        2,
    ]


def test_optimizer_steps_mix_size_groups_across_ranks() -> None:
    """Each optimizer step spans the size range and gives every rank a similar number of atoms."""
    sizes = RNG.integers(5, 300, size=40_000)
    world, accum, batch = 8, 4, 16
    ranks = [
        np.stack(
            list(
                epoch_batches(40_000, batch, epoch=0, rank=r, world=world, sizes=sizes, accum=accum)
            )
        )
        for r in range(world)
    ]
    steps = np.stack(ranks, 1).reshape(-1, accum, world, batch).transpose(0, 2, 1, 3)
    means = sizes[steps].mean(-1)
    assert means.reshape(len(steps), -1).std(1).mean() > 0.8 * means.std()
    rank_atoms = sizes[steps].sum((-1, -2))
    assert (rank_atoms.max(1) / rank_atoms.min(1)).mean() < 1.15
    assert len(np.unique(steps)) == steps.size


def test_one_gpu_batches_ignore_accumulation() -> None:
    """On one GPU, accumulation does not change which molecules share a batch or their order."""
    sizes = RNG.integers(5, 300, size=4096)
    plain = list(epoch_batches(4096, 64, epoch=2, sizes=sizes))
    accumulated = list(epoch_batches(4096, 64, epoch=2, sizes=sizes, accum=4))
    assert_array_equal(np.stack(plain), np.stack(accumulated))
