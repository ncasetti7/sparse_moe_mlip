"""Tests for converting ASE-LMDB shards to the packed format."""

from pathlib import Path

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.db import connect
from numpy.testing import assert_allclose, assert_array_equal
from pytest import approx, fixture

from sparse_moe_mlip.data.convert import convert_selection, convert_shards
from sparse_moe_mlip.data.packed import PackedDataset

RNG = np.random.default_rng(0)


def _write_shard(path: Path, sizes: list[int], first_energy: float) -> None:
    with connect(str(path)) as db:
        for k, n in enumerate(sizes):
            atoms = Atoms(numbers=[6] + [1] * (n - 1), positions=RNG.normal(size=(n, 3)))
            atoms.calc = SinglePointCalculator(
                atoms, energy=first_energy + k, forces=RNG.normal(size=(n, 3))
            )
            data = {
                "charge": k - 1,
                "spin": 1 + k % 2,
                "data_id": ["biomolecules", "metal_complexes"][k % 2],
            }
            db.write(atoms, data=data)


@fixture
def shards(tmp_path: Path) -> list[Path]:
    """Write two small shards whose energies count up from 0 and from 100."""
    paths = [tmp_path / "a.aselmdb", tmp_path / "b.aselmdb"]
    _write_shard(paths[0], [3, 4, 2], 0)
    _write_shard(paths[1], [5, 3], 100)
    return paths


def test_convert_keeps_shard_order_and_labels(shards: list[Path], tmp_path: Path) -> None:
    """Converting whole shards keeps their order, energies, charges, spins, and sources."""
    n = convert_shards(shards, tmp_path / "packed")
    ds = PackedDataset(tmp_path / "packed")
    assert n == len(ds) == 5
    assert [ds[i].energy for i in range(5)] == approx([0, 1, 2, 100, 101])
    assert [ds[i].charge for i in range(5)] == [-1, 0, 1, -1, 0]
    assert [ds[i].spin for i in range(5)] == [1, 2, 1, 1, 2]
    bio, metal = "biomolecules", "metal_complexes"
    assert [ds[i].source for i in range(5)] == [bio, metal, bio, bio, metal]
    assert_array_equal(ds.natoms, [3, 4, 2, 5, 3])


def test_selection_follows_global_index_order(shards: list[Path], tmp_path: Path) -> None:
    """A selection across shards is written in the selection's order, not the shards' order."""
    convert_shards(shards, tmp_path / "all")
    convert_selection(shards, np.array([4, 0, 2]), tmp_path / "picked")
    full, picked = PackedDataset(tmp_path / "all"), PackedDataset(tmp_path / "picked")
    for out, src in zip(range(3), [4, 0, 2], strict=True):
        assert picked[out].energy == approx(full[src].energy)
        assert_allclose(picked[out].forces, full[src].forces)
