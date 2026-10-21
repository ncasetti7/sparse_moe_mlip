"""Training loop: bf16 autocast, multi-GPU data parallelism, and walltime-safe resumption."""

import csv
import math
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter

from sparse_moe_mlip.data.packed import Batch, PackedDataset, epoch_batches
from sparse_moe_mlip.data.reference import EnergyReference, fit_reference
from sparse_moe_mlip.eval.metrics import evaluate
from sparse_moe_mlip.model import AtomTransformer
from sparse_moe_mlip.train import checkpoint
from sparse_moe_mlip.train.checkpoint import Progress
from sparse_moe_mlip.train.config import Precision, RunConfig
from sparse_moe_mlip.train.distributed import Context, all_reduce_sum, setup, teardown
from sparse_moe_mlip.train.schedule import lr_multiplier

LAST = "last.pt"
BEST = "best.pt"
# Batches between walltime checks; every rank must stop at the same batch.
SYNC_EVERY = 50


class _IndexedBatches(Dataset[Batch]):
    """Collate precomputed index batches, so worker processes build batches in parallel."""

    def __init__(
        self, ds: PackedDataset, index_batches: list[np.ndarray], offset: np.ndarray
    ) -> None:
        self.ds, self.index_batches, self.offset = ds, index_batches, offset

    def __len__(self) -> int:
        return len(self.index_batches)

    def __getitem__(self, index: int) -> Batch:
        return self.ds.batch(self.index_batches[index], self.offset)


def _loader(
    ds: PackedDataset, index_batches: list[np.ndarray], offset: np.ndarray, workers: int
) -> DataLoader[Batch]:
    return DataLoader(
        _IndexedBatches(ds, index_batches, offset),
        batch_size=None,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=False,
    )


def random_rotations(n: int, device: torch.device) -> Tensor:
    """Draw uniformly random proper rotation matrices.

    Args:
        n: number of rotations
        device: device of the result

    Returns:
        Rotation matrices, shape (n, 3, 3)

    Examples:
        >>> r = random_rotations(4, torch.device("cpu"))
        >>> torch.allclose(torch.linalg.det(r), torch.ones(4), atol=1e-5)
        True
    """
    q, r = torch.linalg.qr(torch.randn(n, 3, 3, device=device))
    q = q * torch.sign(torch.diagonal(r, dim1=-2, dim2=-1))[:, None, :]
    q[torch.linalg.det(q) < 0, :, 0] *= -1
    return q


def loss_terms(
    batch: Batch, energy: Tensor, forces: Tensor, energy_weight: float
) -> tuple[Tensor, Tensor]:
    """Compute the training loss and the batch force MAE.

    Forces use the per-atom squared error; energies use the squared error of the energy per
    atom, so large molecules do not dominate the energy term.

    Args:
        batch: reference batch
        energy: predicted energies
        forces: predicted forces
        energy_weight: weight of the energy term

    Returns:
        Loss and force mean absolute error (eV/Å)
    """
    m = batch.mask[..., None]
    diff = (forces.float() - batch.forces) * m
    force_loss = diff.pow(2).sum() / batch.mask.sum()
    energy_loss = ((energy.float() - batch.energy) / batch.natoms).pow(2).mean()
    force_mae = diff.abs().sum() / (3 * batch.mask.sum())
    return force_loss + energy_weight * energy_loss, force_mae.detach()


class Trainer:
    """Train one configuration, resuming from the run directory when interrupted."""

    def __init__(self, cfg: RunConfig, ctx: Context) -> None:
        """Build data, model, and optimizer, and restore any saved progress.

        Args:
            cfg: run configuration
            ctx: process context
        """
        self.cfg, self.ctx = cfg, ctx
        self.out = cfg.run.out_dir
        if ctx.is_main:
            self.out.mkdir(parents=True, exist_ok=True)
            cfg.to_yaml(self.out / "config.yaml")
        torch.manual_seed(cfg.run.seed + ctx.rank)
        self.train_ds = PackedDataset(cfg.data.train)
        self.val_ds = PackedDataset(cfg.data.val)
        ref = self._reference()
        self.train_offset, self.val_offset = ref.baseline(self.train_ds), ref.baseline(self.val_ds)

        self.model = AtomTransformer(cfg.model.build()).to(ctx.device)
        self.opt = torch.optim.AdamW(
            self.model.parameters(), lr=cfg.optim.lr, weight_decay=cfg.optim.weight_decay
        )
        self.progress = self._restore()
        self.net: nn.Module = (
            DistributedDataParallel(self.model, device_ids=[ctx.local_rank])
            if ctx.world > 1 and ctx.device.type == "cuda"
            else self.model
        )
        self.batches_per_epoch = len(self.train_ds) // (cfg.data.batch_size * ctx.world)
        self.total_steps = cfg.optim.epochs * self.batches_per_epoch
        self.warmup_steps = math.ceil(cfg.optim.warmup_epochs * self.batches_per_epoch)
        self.bf16 = cfg.run.precision is Precision.BF16
        self.tb = SummaryWriter(self.out / "tensorboard") if ctx.is_main else None

    def _reference(self) -> EnergyReference:
        path = self.cfg.data.reference or self.out / "reference.json"
        if not path.exists():
            if self.ctx.is_main:
                fit_reference(self.train_ds, self.cfg.model.num_elements).save(path)
            if self.ctx.world > 1:
                torch.distributed.barrier()
        return EnergyReference.load(path)

    def _restore(self) -> Progress:
        last = self.out / LAST
        if last.exists():
            return checkpoint.load(last, self.model, self.opt)
        if self.cfg.run.init_from is not None:
            state = torch.load(self.cfg.run.init_from, map_location="cpu", weights_only=True)
            missing, unexpected = self.model.load_state_dict(state["model"], strict=False)
            if self.ctx.is_main:
                print(f"initialized from {self.cfg.run.init_from}")
                print(f"  missing: {missing}\n  unexpected: {unexpected}")
        return Progress()

    def _save(self, name: str) -> None:
        if self.ctx.is_main:
            checkpoint.save(self.out / name, self.model, self.opt, self.progress)

    def _val_batches(self) -> Iterator[Batch]:
        n, bs = len(self.val_ds), self.cfg.data.val_batch_size
        mine = np.array_split(np.arange(n), self.ctx.world)[self.ctx.rank]
        index_batches = [mine[i : i + bs] for i in range(0, len(mine), bs)]
        yield from _loader(self.val_ds, index_batches, self.val_offset, self.cfg.data.workers)

    def _log(self, row: dict[str, float]) -> None:
        if not self.ctx.is_main:
            return
        path = self.out / "metrics.csv"
        new = not path.exists()
        with path.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if new:
                writer.writeheader()
            writer.writerow(row)
        if self.tb is not None:
            for k, v in row.items():
                if k != "epoch":
                    self.tb.add_scalar(k, v, int(row["epoch"]))
        print(" ".join(f"{k}={v:.5g}" for k, v in row.items()), flush=True)

    def _train_step(self, batch: Batch) -> tuple[Tensor, Tensor]:
        cfg = self.cfg
        mult = lr_multiplier(
            self.progress.step,
            self.total_steps,
            self.warmup_steps,
            cfg.optim.schedule,
            min_mult=cfg.optim.min_lr_mult,
            decay_fraction=cfg.optim.decay_fraction,
        )
        for g in self.opt.param_groups:
            g["lr"] = cfg.optim.lr * mult
        if cfg.data.rotate:
            rot = random_rotations(batch.z.shape[0], self.ctx.device)
            batch = Batch(
                z=batch.z,
                pos=batch.pos @ rot.transpose(1, 2),
                mask=batch.mask,
                forces=batch.forces @ rot.transpose(1, 2),
                energy=batch.energy,
                charge=batch.charge,
                spin=batch.spin,
                natoms=batch.natoms,
            )
        self.opt.zero_grad(set_to_none=True)
        with torch.autocast(self.ctx.device.type, dtype=torch.bfloat16, enabled=self.bf16):
            energy, forces = self.net(batch.z, batch.pos, batch.mask, batch.charge, batch.spin)
        loss, force_mae = loss_terms(batch, energy, forces, cfg.optim.energy_weight)
        loss.backward()
        if cfg.optim.grad_clip > 0:
            nn.utils.clip_grad_norm_(self.model.parameters(), cfg.optim.grad_clip)
        self.opt.step()
        self.progress.step += 1
        return loss.detach(), force_mae

    def fit(self) -> Progress:
        """Train until the configured epochs or the walltime limit, whichever comes first.

        Returns:
            Progress at exit; `done` is False when stopped early for the walltime limit
        """
        cfg, ctx, p = self.cfg, self.ctx, self.progress
        start = last_save = time.monotonic()
        limit = None if cfg.run.max_hours is None else cfg.run.max_hours * 3600
        self.net.train()
        while p.epoch < cfg.optim.epochs and not p.done:
            index_batches = list(
                epoch_batches(
                    len(self.train_ds),
                    cfg.data.batch_size,
                    epoch=p.epoch,
                    seed=cfg.run.seed,
                    rank=ctx.rank,
                    world=ctx.world,
                )
            )[p.batch_in_epoch :]
            sums = torch.zeros(3, dtype=torch.float64, device=ctx.device)
            for cpu_batch in _loader(
                self.train_ds, index_batches, self.train_offset, cfg.data.workers
            ):
                loss, mae = self._train_step(cpu_batch.to(ctx.device))
                sums[0] += loss
                sums[1] += mae
                sums[2] += 1
                p.batch_in_epoch += 1
                now = time.monotonic()
                if now - last_save > 60 * cfg.run.checkpoint_minutes:
                    self._save(LAST)
                    last_save = now
                if limit is not None and p.batch_in_epoch % SYNC_EVERY == 0:
                    over = torch.tensor([float(now - start > limit)], device=ctx.device)
                    if all_reduce_sum(over).item() > 0:
                        self._save(LAST)
                        return p
            p.epoch += 1
            p.batch_in_epoch = 0
            all_reduce_sum(sums)
            row = {
                "epoch": float(p.epoch),
                "step": float(p.step),
                "lr": self.opt.param_groups[0]["lr"],
                "train_loss": float(sums[0] / sums[2]),
                "train_force_mae": 1000 * float(sums[1] / sums[2]),
            }
            if p.epoch % cfg.run.eval_every == 0 or p.epoch == cfg.optim.epochs:
                val = evaluate(self.model, self._val_batches(), ctx.device, bf16=self.bf16)
                row |= {f"val_{k}": v for k, v in val.items()}
                if val["force_mae"] < p.best_val:
                    p.best_val, p.best_epoch = val["force_mae"], p.epoch
                    self._save(BEST)
                row |= {"best_val_force_mae": p.best_val, "best_epoch": float(p.best_epoch)}
            self._log(row)
            self._save(LAST)
        p.done = True
        self._save(LAST)
        return p


def train(config: Path, max_hours: float | None = None) -> Progress:
    """Run training for a YAML configuration, as one process of a possibly distributed job.

    Args:
        config: YAML configuration file
        max_hours: walltime budget overriding the configuration's `run.max_hours`

    Returns:
        Progress at exit
    """
    cfg = RunConfig.from_yaml(config)
    if max_hours is not None:
        cfg = cfg.model_copy(update={"run": cfg.run.model_copy(update={"max_hours": max_hours})})
    ctx = setup()
    try:
        return Trainer(cfg, ctx).fit()
    finally:
        teardown()
