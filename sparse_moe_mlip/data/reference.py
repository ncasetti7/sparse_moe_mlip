"""Charge- and spin-aware per-element reference energies."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Self

import numpy as np

from sparse_moe_mlip.data.packed import PackedDataset

BASELINE_CHUNK = 1_000_000


@dataclass(frozen=True, slots=True)
class EnergyReference:
    """Linear baseline E ≈ Σᵢ ε(Zᵢ) + a·q + b·q² + c·(2S), subtracted before training.

    The per-element terms remove the large atomic energies; the charge and spin terms remove
    the baseline shift between charge and spin states, which per-element terms cannot.

    Attributes:
        element: reference energy per atomic number in eV, indexed by Z
        charge: coefficient of the total charge
        charge_sq: coefficient of the squared total charge
        unpaired: coefficient of the number of unpaired electrons (multiplicity - 1)
    """

    element: list[float]
    charge: float
    charge_sq: float
    unpaired: float

    def baseline(self, ds: PackedDataset) -> np.ndarray:
        """Compute the reference energy of every molecule in a dataset.

        Args:
            ds: packed dataset

        Returns:
            Reference energy per molecule in eV
        """
        eps = np.asarray(self.element)
        numbers = ds.field("numbers")
        out = np.empty(len(ds))
        for start in range(0, len(ds), BASELINE_CHUNK):
            stop = min(start + BASELINE_CHUNK, len(ds))
            lo, hi = ds.offsets[start], ds.offsets[stop]
            per_atom = eps[np.asarray(numbers[lo:hi], dtype=np.int64)]
            out[start:stop] = np.add.reduceat(per_atom, ds.offsets[start:stop] - lo)
        q = np.asarray(ds.field("charge"), dtype=np.float64)
        unpaired = np.asarray(ds.field("spin"), dtype=np.float64) - 1
        return out + self.charge * q + self.charge_sq * q**2 + self.unpaired * unpaired

    def save(self, path: Path) -> None:
        """Write the reference as JSON.

        Args:
            path: output file
        """
        path.write_text(json.dumps(asdict(self), indent=1))

    @classmethod
    def load(cls, path: Path) -> Self:
        """Read a reference written by `save`.

        Args:
            path: JSON file

        Returns:
            Energy reference
        """
        return cls(**json.loads(path.read_text()))


def fit_reference(
    ds: PackedDataset, num_elements: int = 100, sample: int = 200_000
) -> EnergyReference:
    """Fit the reference by least squares on a random subset of molecules.

    Args:
        ds: packed training dataset
        num_elements: size of the atomic-number vocabulary
        sample: number of molecules used in the fit

    Returns:
        Fitted energy reference
    """
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(ds), size=min(sample, len(ds)), replace=False))
    design = np.zeros((len(idx), num_elements + 3))
    numbers = ds.field("numbers")
    for row, i in enumerate(idx):
        design[row, :num_elements] = np.bincount(
            numbers[ds.offsets[i] : ds.offsets[i + 1]], minlength=num_elements
        )[:num_elements]
    q = np.asarray(ds.field("charge")[idx], dtype=np.float64)
    design[:, num_elements] = q
    design[:, num_elements + 1] = q**2
    design[:, num_elements + 2] = np.asarray(ds.field("spin")[idx], dtype=np.float64) - 1
    target = np.asarray(ds.field("energy")[idx], dtype=np.float64)
    coef, *_ = np.linalg.lstsq(design, target, rcond=None)
    return EnergyReference(
        element=coef[:num_elements].tolist(),
        charge=float(coef[num_elements]),
        charge_sq=float(coef[num_elements + 1]),
        unpaired=float(coef[num_elements + 2]),
    )
