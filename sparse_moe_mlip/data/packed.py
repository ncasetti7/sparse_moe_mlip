"""Packed on-disk molecular dataset: flat per-atom arrays plus per-molecule offsets."""

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import numpy as np
import torch
from torch import Tensor

# Per-atom and per-molecule arrays, their dtypes, and trailing shapes.
ATOM_FIELDS = {
    "numbers": ("uint8", ()),
    "positions": ("float32", (3,)),
    "forces": ("float32", (3,)),
}
MOL_FIELDS = {"energy": ("float64", ()), "charge": ("int8", ()), "spin": ("int8", ())}
META_FILE = "meta.json"


@dataclass(frozen=True, slots=True)
class Structure:
    """One labeled molecule.

    Attributes:
        numbers: atomic numbers, shape (atoms,)
        positions: Cartesian coordinates in Å, shape (atoms, 3)
        forces: reference forces in eV/Å, shape (atoms, 3)
        energy: reference total energy in eV
        charge: total charge
        spin: spin multiplicity
    """

    numbers: np.ndarray
    positions: np.ndarray
    forces: np.ndarray
    energy: float
    charge: int
    spin: int


@dataclass(frozen=True, slots=True)
class Batch:
    """Padded batch of molecules on one device.

    Attributes:
        z: atomic numbers, 0 for padding, shape (batch, atoms)
        pos: coordinates, shape (batch, atoms, 3)
        mask: True for real atoms, shape (batch, atoms)
        forces: reference forces, shape (batch, atoms, 3)
        energy: reference energies, shape (batch,)
        charge: total charges, shape (batch,)
        spin: spin multiplicities, shape (batch,)
        natoms: atoms per molecule, shape (batch,)
    """

    z: Tensor
    pos: Tensor
    mask: Tensor
    forces: Tensor
    energy: Tensor
    charge: Tensor
    spin: Tensor
    natoms: Tensor

    def to(self, device: torch.device | str) -> Self:
        """Move every tensor to `device`.

        Args:
            device: target device

        Returns:
            Batch on `device`
        """
        return type(self)(*(getattr(self, f).to(device, non_blocking=True) for f in self.__slots__))


class PackedWriter:
    """Append molecules to a packed dataset directory without holding it in memory."""

    def __init__(self, path: Path) -> None:
        """Open per-field binary files for writing.

        Args:
            path: dataset directory to create
        """
        self.path = path
        path.mkdir(parents=True, exist_ok=False)
        self._files = {
            name: (path / f"{name}.bin").open("wb") for name in (*ATOM_FIELDS, *MOL_FIELDS)
        }
        self._natoms: list[int] = []

    def add(self, s: Structure) -> None:
        """Append one molecule.

        Args:
            s: molecule to append
        """
        for name, (dtype, _) in ATOM_FIELDS.items():
            self._files[name].write(np.ascontiguousarray(getattr(s, name), dtype=dtype).tobytes())
        for name, (dtype, _) in MOL_FIELDS.items():
            self._files[name].write(np.asarray(getattr(s, name), dtype=dtype).tobytes())
        self._natoms.append(len(s.numbers))

    @property
    def count(self) -> int:
        """Molecules written so far."""
        return len(self._natoms)

    def close(self) -> None:
        """Flush all fields and write offsets and metadata."""
        for f in self._files.values():
            f.close()
        offsets = np.concatenate([[0], np.cumsum(self._natoms, dtype=np.int64)])
        np.save(self.path / "offsets.npy", offsets)
        meta = {"molecules": len(self._natoms), "atoms": int(offsets[-1])}
        (self.path / META_FILE).write_text(json.dumps(meta, indent=1))

    def __enter__(self) -> Self:
        """Enter the writing context.

        Returns:
            Writer
        """
        return self

    def __exit__(self, *exc: object) -> None:
        """Close the writer."""
        self.close()


def write_packed(path: Path, structures: Iterable[Structure]) -> int:
    """Write molecules to a new packed dataset directory.

    Args:
        path: dataset directory to create
        structures: molecules to write

    Returns:
        Number of molecules written
    """
    with PackedWriter(path) as writer:
        for s in structures:
            writer.add(s)
        return writer.count


class PackedDataset:
    """Memory-mapped packed dataset."""

    def __init__(self, path: Path) -> None:
        """Map every field of a packed dataset directory.

        Args:
            path: dataset directory
        """
        meta = json.loads((path / META_FILE).read_text())
        self.path = path
        self.offsets = np.load(path / "offsets.npy")
        n_atoms, n_mols = meta["atoms"], meta["molecules"]
        self._arrays = {
            name: np.memmap(path / f"{name}.bin", dtype=dtype, mode="r", shape=(n, *trail))
            for fields, n in ((ATOM_FIELDS, n_atoms), (MOL_FIELDS, n_mols))
            for name, (dtype, trail) in fields.items()
        }

    def __len__(self) -> int:
        """Return the number of molecules."""
        return len(self.offsets) - 1

    def field(self, name: str) -> np.ndarray:
        """Return one memory-mapped field.

        Args:
            name: field name, one of the per-atom or per-molecule fields

        Returns:
            Memory-mapped array, per atom or per molecule
        """
        return self._arrays[name]

    @property
    def natoms(self) -> np.ndarray:
        """Atoms per molecule."""
        return np.diff(self.offsets)

    def __getitem__(self, i: int) -> Structure:
        """Return one molecule.

        Args:
            i: molecule index

        Returns:
            Molecule
        """
        lo, hi = self.offsets[i], self.offsets[i + 1]
        a = self._arrays
        return Structure(
            numbers=np.asarray(a["numbers"][lo:hi]),
            positions=np.asarray(a["positions"][lo:hi]),
            forces=np.asarray(a["forces"][lo:hi]),
            energy=float(a["energy"][i]),
            charge=int(a["charge"][i]),
            spin=int(a["spin"][i]),
        )

    def batch(self, indices: Iterable[int], energy_offset: np.ndarray | None = None) -> Batch:
        """Collate molecules into a padded CPU batch.

        Args:
            indices: molecule indices
            energy_offset: per-molecule reference energy to subtract, indexed like the dataset

        Returns:
            Padded batch
        """
        idx = np.fromiter(indices, dtype=np.int64)
        natoms = self.natoms[idx]
        b, n = len(idx), int(natoms.max())
        z = np.zeros((b, n), dtype=np.int64)
        pos = np.zeros((b, n, 3), dtype=np.float32)
        frc = np.zeros((b, n, 3), dtype=np.float32)
        for row, i in enumerate(idx):
            lo, hi = self.offsets[i], self.offsets[i + 1]
            z[row, : hi - lo] = self._arrays["numbers"][lo:hi]
            pos[row, : hi - lo] = self._arrays["positions"][lo:hi]
            frc[row, : hi - lo] = self._arrays["forces"][lo:hi]
        energy = np.asarray(self._arrays["energy"][idx], dtype=np.float64)
        if energy_offset is not None:
            energy = energy - energy_offset[idx]
        zt = torch.from_numpy(z)
        return Batch(
            z=zt,
            pos=torch.from_numpy(pos),
            mask=zt > 0,
            forces=torch.from_numpy(frc),
            energy=torch.from_numpy(energy).float(),
            charge=torch.from_numpy(np.asarray(self._arrays["charge"][idx], dtype=np.int64)),
            spin=torch.from_numpy(np.asarray(self._arrays["spin"][idx], dtype=np.int64)),
            natoms=torch.from_numpy(natoms.astype(np.float32)),
        )


def epoch_batches(
    n: int, batch_size: int, *, epoch: int, seed: int = 0, rank: int = 0, world: int = 1
) -> Iterator[np.ndarray]:
    """Yield shuffled molecule-index batches for one epoch, split across ranks.

    Every rank draws the same permutation and takes an equal number of whole batches, so
    distributed ranks never wait on each other at the end of an epoch.

    Args:
        n: number of molecules
        batch_size: molecules per batch on each rank
        epoch: epoch number (changes the shuffle)
        seed: base random seed
        rank: this process's rank
        world: number of processes

    Yields:
        Molecule indices for one batch

    Examples:
        >>> [b.tolist() for b in epoch_batches(5, 2, epoch=0, world=1)]
        [[2, 4], [3, 0]]
    """
    perm = np.random.default_rng((seed, epoch)).permutation(n)
    per_step = batch_size * world
    usable = (n // per_step) * per_step
    mine = perm[:usable].reshape(-1, world, batch_size)[:, rank]
    yield from mine
