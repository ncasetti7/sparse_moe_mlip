"""Tests for the training schedule, loss, and loop."""

from pathlib import Path

import numpy as np
import torch
from pytest import approx, fixture

from sparse_moe_mlip.data.packed import Structure, write_packed
from sparse_moe_mlip.train.config import RunConfig, Schedule
from sparse_moe_mlip.train.distributed import Context
from sparse_moe_mlip.train.schedule import lr_multiplier
from sparse_moe_mlip.train.trainer import Trainer, random_rotations

CPU = Context(rank=0, world=1, local_rank=0, device=torch.device("cpu"))


def _spring_molecule(rng: np.random.Generator, n: int) -> Structure:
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
        charge=0,
        spin=1,
    )


@fixture(scope="module")
def data(tmp_path_factory) -> Path:
    """Write a small spring-potential dataset."""
    root = tmp_path_factory.mktemp("data")
    rng = np.random.default_rng(0)
    write_packed(
        root / "train", [_spring_molecule(rng, int(rng.integers(3, 7))) for _ in range(96)]
    )
    write_packed(root / "val", [_spring_molecule(rng, int(rng.integers(3, 7))) for _ in range(32)])
    return root


def _config(data: Path, out: Path, epochs: int, schedule: Schedule = Schedule.COSINE) -> RunConfig:
    return RunConfig.model_validate(
        {
            "model": {"d": 32, "heads": 2, "layers": 2, "experts": 4, "charge_spin": False},
            "data": {
                "train": data / "train",
                "val": data / "val",
                "batch_size": 16,
                "rotate": False,
                "workers": 0,
            },
            "optim": {"lr": 3e-3, "epochs": epochs, "warmup_epochs": 0.5, "schedule": schedule},
            "run": {"out_dir": out, "precision": "fp32"},
        }
    )


def test_cosine_schedule_reaches_minimum_at_end() -> None:
    """Cosine decay ends at the minimum multiplier and peaks right after warmup."""
    assert lr_multiplier(10, 110, 10, Schedule.COSINE) == approx(1)
    assert lr_multiplier(110, 110, 10, Schedule.COSINE, min_mult=0.1) == approx(0.1)


def test_wsd_schedule_decays_only_in_final_fraction() -> None:
    """Warmup-stable-decay holds the peak until the final decay fraction."""
    assert lr_multiplier(79, 100, 0, Schedule.WSD, decay_fraction=0.2) == approx(1)
    assert lr_multiplier(90, 100, 0, Schedule.WSD, min_mult=0, decay_fraction=0.2) == approx(0.5)


def test_rotations_preserve_lengths() -> None:
    """Random rotations are orthogonal, so they preserve vector lengths."""
    r = random_rotations(8, torch.device("cpu"))
    assert torch.allclose(r @ r.transpose(1, 2), torch.eye(3).expand(8, 3, 3), atol=1e-5)


def test_training_reduces_validation_energy_error(data: Path, tmp_path: Path) -> None:
    """A few epochs on spring-potential molecules lower the validation energy error."""
    torch.manual_seed(0)
    trainer = Trainer(_config(data, tmp_path / "run", epochs=6), CPU)
    first = trainer.fit()
    rows = (tmp_path / "run" / "metrics.csv").read_text().splitlines()
    header = rows[0].split(",")
    col = header.index("val_energy_mae")
    errors = [float(r.split(",")[col]) for r in rows[1:]]
    assert first.done
    assert errors[-1] < 0.7 * errors[0]


def test_resumed_run_matches_uninterrupted_run(data: Path, tmp_path: Path) -> None:
    """Stopping after one epoch and resuming gives the same weights as training straight through.

    Uses a constant schedule so the shorter first run sees the same learning rates.
    """
    straight = Trainer(_config(data, tmp_path / "a", 2, Schedule.CONSTANT), CPU)
    straight.fit()
    Trainer(_config(data, tmp_path / "b", 1, Schedule.CONSTANT), CPU).fit()
    resumed = Trainer(_config(data, tmp_path / "b", 2, Schedule.CONSTANT), CPU)
    resumed.progress.done = False
    resumed.fit()
    for (name, a), b in zip(
        straight.model.state_dict().items(), resumed.model.state_dict().values(), strict=True
    ):
        assert torch.allclose(a, b, atol=1e-6), name
