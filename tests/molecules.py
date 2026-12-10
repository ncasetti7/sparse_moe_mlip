"""Synthetic molecules with known energies and forces for training and evaluation tests."""

import numpy as np

from sparse_moe_mlip.data.packed import Structure


def spring_molecule(rng: np.random.Generator, n: int, charge: int = 0, spin: int = 1) -> Structure:
    """Build a molecule whose forces come from unit springs between consecutive atoms."""
    pos = np.cumsum(rng.normal(scale=0.6, size=(n, 3)), axis=0).astype(np.float32)
    bond = pos[1:] - pos[:-1]
    length = np.linalg.norm(bond, axis=1, keepdims=True)
    pull = (length - 1) * bond / length
    forces = np.zeros_like(pos)
    forces[:-1] += pull
    forces[1:] -= pull
    return Structure(
        numbers=rng.choice([1, 6, 8], size=n).astype(np.uint8),
        positions=pos,
        forces=forces.astype(np.float32),
        energy=float(0.5 * ((length - 1) ** 2).sum()),
        charge=charge,
        spin=spin,
    )


def harmonic_molecule(rng: np.random.Generator, n: int) -> Structure:
    """Build a molecule whose atoms are tied to its center by unit springs.

    The forces are minus the centered coordinates, which the model sees directly, so a tiny
    model learns them within a few epochs even from randomly rotated structures.
    """
    pos = rng.normal(size=(n, 3)).astype(np.float32)
    rel = pos - pos.mean(0)
    return Structure(
        numbers=rng.choice([1, 6, 8], size=n).astype(np.uint8),
        positions=pos,
        forces=(-rel).astype(np.float32),
        energy=float(0.5 * (rel**2).sum()),
        charge=0,
        spin=1,
    )
