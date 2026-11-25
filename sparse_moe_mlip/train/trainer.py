"""Training loop: bf16 autocast, multi-GPU data parallelism, and walltime-safe resumption."""

import csv
import math
import os
import subprocess
import time
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter

from sparse_moe_mlip.data.packed import Batch, PackedDataset, epoch_batches
from sparse_moe_mlip.data.reference import EnergyReference, fit_reference
from sparse_moe_mlip.eval.metrics import evaluate
from sparse_moe_mlip.model import AtomTransformer
from sparse_moe_mlip.model.moe import ExpertFFN
from sparse_moe_mlip.train import checkpoint
from sparse_moe_mlip.train.checkpoint import Progress
from sparse_moe_mlip.train.config import (
    Loss,
    MuonStyle,
    Optimizer,
    OptimSection,
    Precision,
    RunConfig,
    Schedule,
    TargetScaling,
)
from sparse_moe_mlip.train.distributed import Context, all_reduce_sum, setup, teardown
from sparse_moe_mlip.train.muon import MuonAdamW
from sparse_moe_mlip.train.schedule import lr_multiplier, plateau_update

LAST = "last.pt"
BEST = "best.pt"
# Flag file left by `smm restart`: the next job rewinds to LAST at half the learning rate.
RESTART = "restart"
# Optimizer steps between walltime checks; every rank must stop at the same step.
SYNC_EVERY = 50
# Decay of the running loss average, and steps after a (re)start before it can flag a spike.
# The average follows only steps below the warning level, so an excursion cannot raise its bar.
SPIKE_DECAY = 0.99
SPIKE_GRACE = 200
# Consecutive steps with a non-finite gradient that are skipped before restarting.
SKIP_PATIENCE = 10
# Molecules sampled to estimate target standard deviations for `target_scaling: std`.
TARGET_SAMPLE = 20_000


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
    batch: Batch,
    energy: Tensor,
    forces: Tensor,
    *,
    loss: Loss,
    energy_weight: float,
    atoms: float,
    molecules: float,
    force_scale: float = 1,
    energy_scale: float = 1,
) -> tuple[Tensor, Tensor]:
    """Compute one micro-batch's share of an optimizer step's loss.

    Forces use the length of each atom's error vector (L2MAE), the error per force component
    (MAE), or the squared error per atom (MSE); energies use the absolute (L2MAE, MAE) or squared
    (MSE) error of the energy per atom, so large molecules do not dominate the energy term.
    Error sums are divided by the atoms and molecules of the whole optimizer step, across every
    micro-batch and GPU, so the shares add up to the step's loss no matter how unevenly size
    bucketing splits atoms between micro-batches.

    Args:
        batch: reference batch
        energy: predicted energies
        forces: predicted forces
        loss: error measure
        energy_weight: weight of the energy term
        atoms: atoms in the optimizer step
        molecules: molecules in the optimizer step
        force_scale: divisor of the force term
        energy_scale: divisor of the energy term

    Returns:
        Loss share and summed absolute force-component error

    Raises:
        ValueError: loss is not recognized
    """
    diff = (forces.float() - batch.forces) * batch.mask[..., None]
    e_diff = (energy.float() - batch.energy) / batch.natoms
    match loss:
        case Loss.L2MAE:
            force_term = diff[batch.mask].norm(dim=-1).sum() / atoms
            energy_term = e_diff.abs().sum() / molecules
        case Loss.MAE:
            force_term = diff.abs().sum() / (3 * atoms)
            energy_term = e_diff.abs().sum() / molecules
        case Loss.MSE:
            force_term = diff.pow(2).sum() / atoms
            energy_term = e_diff.pow(2).sum() / molecules
        case _:
            raise ValueError(f"Unknown loss: {loss}")
    total = force_term / force_scale + energy_weight * energy_term / energy_scale
    return total, diff.abs().sum().detach()


def target_scales(ds: PackedDataset, offset: np.ndarray, seed: int = 0) -> tuple[float, float]:
    """Estimate the standard deviations of force components and of referenced energies.

    A fixed random sample of molecules keeps every rank and every resumed job in agreement.

    Args:
        ds: training set
        offset: per-molecule reference energies
        seed: sampling seed

    Returns:
        Force-component and energy standard deviations
    """
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(ds), size=min(TARGET_SAMPLE, len(ds)), replace=False))
    forces = np.concatenate([ds[int(i)].forces.reshape(-1) for i in idx])
    energy = np.asarray(ds.field("energy"))[idx] - offset[idx]
    return float(forces.std()), float(energy.std())


def _is_vector(name: str, p: Tensor) -> bool:
    """Report whether a parameter is a bias or norm gain, which Hugging Face exempts from decay."""
    return p.ndim < 2 or name.rsplit(".", 1)[-1] in {"bias", "b1", "b2"}


def build_optimizer(model: nn.Module, o: OptimSection) -> torch.optim.Optimizer:
    """Create the configured optimizer; every parameter group records its `base_lr`.

    Args:
        model: model to optimize
        o: optimizer settings

    Returns:
        AdamW over every parameter, or Muon over the blocks' weight matrices plus AdamW
    """
    kreiman = o.muon_style == MuonStyle.KREIMAN
    gated = {f"{n}.W1" for n, m in model.named_modules() if isinstance(m, ExpertFFN) and m.gated}
    # DeepSeek-style routers train their gate with AdamW; Muon's orthogonalized updates move every
    # expert's score at the same rate whatever its signal.
    router = {
        f"{n}.gate.weight"
        for n, m in model.named_modules()
        if isinstance(m, ExpertFFN) and m.balances_per_step
    }
    experts = (
        {
            f"{n}.{w}"
            for n, m in model.named_modules()
            if isinstance(m, ExpertFFN) and m.num_experts > 1
            for w in ("W1", "W2")
        }
        if o.experts_adamw
        else set()
    )
    muon_groups: dict[tuple[bool, int], list[Tensor]] = {}
    rest, exempt = [], []
    for name, p in model.named_parameters():
        if not o.decay_vectors and _is_vector(name, p):
            exempt.append(p)
        elif (
            o.optimizer == Optimizer.ADAMW
            or not name.startswith("blocks.")
            or p.ndim < 2
            or name in router
            or name in experts
        ):
            rest.append(p)
        else:
            split = 1
            if kreiman and name.endswith("qkv.weight"):
                split = 3
            elif kreiman and name in gated:
                split = 2
            muon_groups.setdefault((p.ndim > 2, split), []).append(p)
    adamw = [
        {"params": rest, "lr": o.lr, "weight_decay": o.weight_decay},
        {"params": exempt, "lr": o.lr, "weight_decay": 0.0},
    ]
    routed = {
        id(getattr(m, w))
        for m in model.modules()
        if isinstance(m, ExpertFFN) and m.num_experts > 1
        for w in ("W1", "W2", "b1", "b2")
        if getattr(m, w) is not None
    }
    if o.optimizer == Optimizer.ADAMW:
        groups = [{**g, "base_lr": g["lr"]} for g in _boost(adamw, routed, o.expert_lr_mult)]
        return torch.optim.AdamW(groups, lr=o.lr, weight_decay=o.weight_decay)
    muon = {"lr": o.muon_lr, "weight_decay": o.muon_weight_decay, "muon": True}
    groups = [
        *adamw,
        *(
            {"params": ps, **muon, "in_out": in_out, "split": split, "moonlight": kreiman}
            for (in_out, split), ps in sorted(muon_groups.items())
        ),
    ]
    return MuonAdamW(_boost(groups, routed, o.expert_lr_mult))


def _boost(groups: list[dict[str, Any]], ids: set[int], mult: float) -> list[dict[str, Any]]:
    """Move the parameters in `ids` to copies of their groups with `mult` times the learning rate.

    Args:
        groups: parameter groups, each with `params` and `lr`
        ids: `id()` of the parameters to boost
        mult: learning-rate multiplier (1 leaves the groups as they are)

    Returns:
        Non-empty parameter groups
    """
    if mult == 1:
        return [g for g in groups if g["params"]]
    out = []
    for g in groups:
        out.append({**g, "params": [p for p in g["params"] if id(p) not in ids]})
        out.append({**g, "params": [p for p in g["params"] if id(p) in ids], "lr": g["lr"] * mult})
    return [g for g in out if g["params"]]


def _drop_rows_after(path: Path, column: str, last: float) -> None:
    """Remove log rows past the restored checkpoint, so a resumed run does not repeat them."""
    if not path.exists():
        return
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    keep = [row for row in rows if float(row[column]) <= last]
    if len(keep) == len(rows):
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(keep)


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
        self.train_natoms = self.train_ds.natoms
        self.val_sets = {name: PackedDataset(path) for name, path in cfg.data.val.items()}
        ref = self._reference()
        self.train_offset = ref.baseline(self.train_ds)
        self.val_offsets = {name: ref.baseline(ds) for name, ds in self.val_sets.items()}

        self.model = AtomTransformer(cfg.model.build()).to(ctx.device)
        self.opt = build_optimizer(self.model, cfg.optim)
        self.force_scale, self.energy_scale = (
            target_scales(self.train_ds, self.train_offset)
            if cfg.optim.target_scaling == TargetScaling.STD
            else (1.0, 1.0)
        )
        if ctx.is_main and cfg.optim.target_scaling == TargetScaling.STD:
            print(f"target scales: force {self.force_scale:.4g}, energy {self.energy_scale:.4g}")
        self.progress = self._restore()
        if ctx.is_main:
            _drop_rows_after(self.out / "steps.csv", "step", self.progress.step)
            _drop_rows_after(self.out / "expert_loads.csv", "step", self.progress.step)
            _drop_rows_after(self.out / "metrics.csv", "epoch", self.progress.epoch)
        self.net: nn.Module = (
            DistributedDataParallel(self.model, device_ids=[ctx.local_rank])
            if ctx.world > 1 and ctx.device.type == "cuda"
            else self.model
        )
        self.accum = cfg.data.accumulation(ctx.world)
        self.steps_per_epoch = len(self.train_ds) // cfg.data.global_batch_size
        self.total_steps = cfg.optim.epochs * self.steps_per_epoch
        self.warmup_steps = math.ceil(cfg.optim.warmup_fraction * self.total_steps)
        self.bf16 = cfg.run.precision == Precision.BF16
        torch.set_float32_matmul_precision("high")
        self.grad_norms = torch.zeros(2, device=ctx.device)
        self.expert_loads: Tensor | None = (
            None  # tokens per (balanced layer, expert) since last log
        )
        self.tb = SummaryWriter(self.out / "tensorboard") if ctx.is_main else None
        self.loss_avg: float | None = None
        self.steps_since_start = 0
        self.steps_above = 0
        self.steps_diverged = 0
        self.steps_skipped = 0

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
            progress = checkpoint.load(last, self.model, self.opt)
            flag = self.out / RESTART
            if flag.exists():
                if self.ctx.world > 1:
                    torch.distributed.barrier()
                if self.ctx.is_main:
                    flag.unlink()
                    print(f"manual restart from step {progress.step}", flush=True)
                progress.lr_scale /= 2
                progress.restarts += 1
            return progress
        if self.cfg.run.init_from is not None:
            state = torch.load(self.cfg.run.init_from, map_location="cpu", weights_only=True)
            missing, unexpected = self.model.load_state_dict(state["model"], strict=False)
            if self.cfg.run.init_optimizer:
                fresh = [
                    {k: v for k, v in g.items() if k != "params"} for g in self.opt.param_groups
                ]
                self.opt.load_state_dict(state["opt"])
                for group, hyper in zip(self.opt.param_groups, fresh, strict=True):
                    group.update(hyper)
            if self.ctx.is_main:
                print(f"initialized from {self.cfg.run.init_from}")
                print(f"  missing: {missing}\n  unexpected: {unexpected}")
        return Progress()

    def _save(self, name: str) -> None:
        if self.ctx.is_main:
            checkpoint.save(self.out / name, self.model, self.opt, self.progress)

    def _unstable(self, stats: Tensor) -> bool:
        """Report whether this step's loss over all GPUs calls for a restart; warn on excursions."""
        o = self.cfg.optim
        loss = all_reduce_sum(stats[:1].clone()).item()
        if not math.isfinite(loss):
            return True
        self.steps_since_start += 1
        if self.loss_avg is None:
            self.loss_avg = loss
            return False
        ratio = loss / self.loss_avg
        if self.steps_since_start > SPIKE_GRACE and ratio > o.warn_factor:
            self.steps_above += 1
            diverged = o.diverge_factor is not None and ratio > o.diverge_factor
            self.steps_diverged = self.steps_diverged + 1 if diverged else 0
            if self.steps_above == o.warn_patience:
                self._notify(
                    f"loss excursion at step {self.progress.step}",
                    f"Loss {ratio:.1f}x its running average for {o.warn_patience} steps at "
                    f"learning rate {self.opt.param_groups[0]['lr']:.3g}; training continues and "
                    f"checkpoints wait until it settles. To rewind instead: cancel the job, run "
                    f"`smm restart {self.cfg.run.out_dir}`, and resubmit.",
                )
            return self.steps_diverged >= o.diverge_patience
        self.steps_above = self.steps_diverged = 0
        self.loss_avg = SPIKE_DECAY * self.loss_avg + (1 - SPIKE_DECAY) * loss
        return False

    def _notify(self, subject: str, body: str) -> None:
        """Print a message and email it to `SMM_NOTIFY`, if set; mail failures are ignored."""
        if not self.ctx.is_main:
            return
        print(f"{subject}: {body}", flush=True)
        if address := os.environ.get("SMM_NOTIFY"):
            job = os.environ.get("SLURM_JOB_NAME", self.out.name)
            try:
                subprocess.run(
                    ["mail", "-s", f"[{job}] {subject}", address],
                    input=body,
                    text=True,
                    timeout=60,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired):
                pass

    def _restart(self) -> None:
        """Reload the last checkpoint and halve the learning rate from there on.

        Raises:
            RuntimeError: training has already restarted `max_restarts` times
        """
        old = self.progress
        if old.restarts >= self.cfg.optim.max_restarts:
            raise RuntimeError(f"unstable again after {old.restarts} restarts")
        self.progress = checkpoint.load(self.out / LAST, self.model, self.opt)
        self.progress.lr_scale = old.lr_scale / 2
        self.progress.restarts = old.restarts + 1
        self.loss_avg, self.steps_since_start = None, 0
        self.steps_above = self.steps_diverged = self.steps_skipped = 0
        self.expert_loads = None
        if self.ctx.is_main:
            _drop_rows_after(self.out / "steps.csv", "step", self.progress.step)
            _drop_rows_after(self.out / "expert_loads.csv", "step", self.progress.step)
            _drop_rows_after(self.out / "metrics.csv", "epoch", self.progress.epoch)
        self._notify(
            f"restart at step {old.step}",
            f"Loss non-finite or diverged; restarted from step {self.progress.step} at "
            f"learning-rate scale {self.progress.lr_scale:g}.",
        )
        self._save(LAST)

    def _plateau(self, val: float) -> None:
        """Cut the learning rate on a validation plateau, or end training after the last cut."""
        o, p = self.cfg.optim, self.progress
        p.plateau_ref, p.plateau_waited, plateau = plateau_update(
            val,
            p.plateau_ref,
            p.plateau_waited,
            patience=o.plateau_patience,
            threshold=o.plateau_threshold,
        )
        if not plateau:
            return
        if p.plateau_cuts >= o.plateau_cuts:
            p.done = True
            message = f"Plateau after {p.plateau_cuts} learning-rate cuts; training ends."
        else:
            p.plateau_cuts += 1
            p.lr_scale *= o.plateau_factor
            message = (
                f"Plateau at epoch {p.epoch}; learning-rate scale {p.lr_scale:g} "
                f"(cut {p.plateau_cuts} of {o.plateau_cuts})."
            )
        self._notify(f"plateau at epoch {p.epoch}", message)

    def _epoch_plan(self, epoch: int) -> tuple[list[np.ndarray], Tensor]:
        """Return this rank's micro-batches for an epoch and the atoms in each optimizer step."""
        data = self.cfg.data
        index_batches = list(
            epoch_batches(
                len(self.train_ds),
                data.micro_batch_size,
                epoch=epoch,
                seed=self.cfg.run.seed,
                rank=self.ctx.rank,
                world=self.ctx.world,
                sizes=None if data.bucket is None else self.train_natoms,
                bucket=data.bucket or 1,
                accum=self.accum,
            )
        )[: self.steps_per_epoch * self.accum]
        local = torch.tensor([float(self.train_natoms[b].sum()) for b in index_batches])
        step_atoms = local.double().reshape(-1, self.accum).sum(1)
        return index_batches, all_reduce_sum(step_atoms.to(self.ctx.device)).cpu()

    def _val_batches(self, name: str) -> Iterator[Batch]:
        ds, bs = self.val_sets[name], self.cfg.data.val_batch_size
        mine = np.array_split(np.arange(len(ds)), self.ctx.world)[self.ctx.rank]
        index_batches = [mine[i : i + bs] for i in range(0, len(mine), bs)]
        yield from _loader(ds, index_batches, self.val_offsets[name], self.cfg.data.workers)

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

    def _log_steps(self, window: Tensor, steps: int) -> None:
        """Append training metrics averaged over the last `steps` optimizer steps.

        `grad_norm` is the mean pre-clipping gradient norm over those steps, `grad_norm_max` the
        largest, and `param_norm` the norm of all parameters at the logging step.
        """
        loss, force_abs, comps = all_reduce_sum(window.clone()).tolist()
        if not self.ctx.is_main:
            return
        p = self.progress
        grad_sum, grad_max = self.grad_norms.tolist()
        params = torch.stack([q.detach().float().norm() for q in self.model.parameters()])
        row = {
            "step": p.step,
            "epoch": p.epoch + p.step_in_epoch / self.steps_per_epoch,
            "lr": self.opt.param_groups[0]["lr"],
            "train_loss": loss / steps,
            "train_force_mae": 1000 * force_abs / comps,
            "grad_norm": grad_sum / steps,
            "grad_norm_max": grad_max,
            "param_norm": float(params.norm()),
        }
        if self.ctx.device.type == "cuda":
            row["peak_gb"] = torch.cuda.max_memory_allocated(self.ctx.device) / 1e9
        path = self.out / "steps.csv"
        new = not path.exists()
        with path.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if new:
                writer.writeheader()
            writer.writerow(row)
        if self.tb is not None:
            for k in ("lr", "train_loss", "train_force_mae", "grad_norm", "param_norm"):
                self.tb.add_scalar(f"steps/{k}", row[k], p.step)

    def _rotate(self, batch: Batch) -> Batch:
        rot = random_rotations(batch.z.shape[0], self.ctx.device).transpose(1, 2)
        return replace(batch, pos=batch.pos @ rot, forces=batch.forces @ rot)

    def _train_step(self, micro: Iterator[Batch], atoms: float) -> Tensor | None:
        """Take one optimizer step over `accum` micro-batches.

        A step whose gradient is not finite is skipped, leaving the weights untouched.

        Returns:
            This rank's loss share, summed absolute force error, and force components, or None
            for a skipped step
        """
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
            g["lr"] = g.get("base_lr", cfg.optim.lr) * mult * self.progress.lr_scale
        self.opt.zero_grad(set_to_none=True)
        stats = torch.zeros(3, dtype=torch.float64, device=self.ctx.device)
        autocast = partial(torch.autocast, self.ctx.device.type, dtype=torch.bfloat16)
        # The outer context keeps autocast's bf16 weight copies for the whole step, so each weight
        # is cast once instead of once per micro-batch; everything but the forward pass (rotation,
        # loss, backward) runs with autocast off, as it would outside the context.
        with autocast(enabled=self.bf16):
            for i in range(self.accum):
                batch = next(micro).to(self.ctx.device)
                if cfg.data.rotate:
                    with autocast(enabled=False):
                        batch = self._rotate(batch)
                defer_sync = i < self.accum - 1 and isinstance(self.net, DistributedDataParallel)
                with self.net.no_sync() if defer_sync else nullcontext():
                    with autocast(enabled=self.bf16):
                        energy, forces = self.net(
                            batch.z, batch.pos, batch.mask, batch.charge, batch.spin
                        )
                    with autocast(enabled=False):
                        loss, force_abs = loss_terms(
                            batch,
                            energy,
                            forces,
                            loss=cfg.optim.loss,
                            energy_weight=cfg.optim.energy_weight,
                            atoms=atoms,
                            molecules=cfg.data.global_batch_size,
                            force_scale=self.force_scale,
                            energy_scale=self.energy_scale,
                        )
                        (loss * self.ctx.world).backward()
                stats += torch.stack([loss.detach(), force_abs, 3 * batch.mask.sum()]).double()
        self._balance_experts()
        clip = cfg.optim.grad_clip if cfg.optim.grad_clip > 0 else math.inf
        norm = nn.utils.clip_grad_norm_(self.model.parameters(), clip).float()
        self.progress.step += 1
        if not torch.isfinite(norm).item():
            self.steps_skipped += 1
            if self.ctx.is_main:
                print(f"skipped step {self.progress.step}: non-finite gradient", flush=True)
            return None
        self.steps_skipped = 0
        self.grad_norms[0] += norm
        self.grad_norms[1] = torch.maximum(self.grad_norms[1], norm)
        self.opt.step()
        return stats

    def _balance_experts(self) -> None:
        """Apply one loss-free bias update per optimizer step from loads summed over all GPUs."""
        layers = [
            m for m in self.model.modules() if isinstance(m, ExpertFFN) and m.balances_per_step
        ]
        if not layers:
            return
        loads = torch.stack([m.pending_load() for m in layers]).to(self.ctx.device)
        if self.ctx.world > 1:
            dist.all_reduce(loads)
        for m, load in zip(layers, loads, strict=True):
            m.update_bias(load)
        self.expert_loads = loads if self.expert_loads is None else self.expert_loads + loads

    def _log_expert_loads(self) -> None:
        """Append each balanced layer's share of tokens per expert since the last log row.

        One row per layer in expert_loads.csv (step, layer, e0..e{K-1}, max_over_mean,
        min_over_mean); the two ratios also go to TensorBoard. Loads are summed over every GPU
        and micro-batch, as the bias update sees them. Logging only: nothing feeds back.
        """
        loads, self.expert_loads = self.expert_loads, None
        if loads is None or not self.ctx.is_main:
            return
        loads = loads.double().cpu()
        share = loads / loads.sum(1, keepdim=True).clamp(min=1)
        ratio = share * loads.shape[1]
        path = self.out / "expert_loads.csv"
        new = not path.exists()
        step = self.progress.step
        with path.open("a", newline="") as f:
            writer = csv.writer(f)
            if new:
                experts = [f"e{k}" for k in range(loads.shape[1])]
                writer.writerow(["step", "layer", *experts, "max_over_mean", "min_over_mean"])
            for layer, (sh, r) in enumerate(zip(share.tolist(), ratio, strict=True)):
                hi, lo = float(r.max()), float(r.min())
                writer.writerow([step, layer, *(f"{x:.5f}" for x in sh), f"{hi:.4f}", f"{lo:.4f}"])
                if self.tb is not None:
                    self.tb.add_scalar(f"loads/max_over_mean_l{layer}", hi, step)
                    self.tb.add_scalar(f"loads/min_over_mean_l{layer}", lo, step)

    def fit(self) -> Progress:
        """Train until the configured epochs or the walltime limit, whichever comes first.

        Returns:
            Progress at exit; `done` is False when stopped early for the walltime limit
        """
        cfg, ctx, p = self.cfg, self.ctx, self.progress
        start = last_save = time.monotonic()
        limit = None if cfg.run.max_hours is None else cfg.run.max_hours * 3600
        self.net.train()
        if not (self.out / LAST).exists():
            self._save(LAST)
        while p.epoch < cfg.optim.epochs and not p.done:
            index_batches, step_atoms = self._epoch_plan(p.epoch)
            micro = iter(
                _loader(
                    self.train_ds,
                    index_batches[p.step_in_epoch * self.accum :],
                    self.train_offset,
                    cfg.data.workers,
                )
            )
            sums = torch.zeros(3, dtype=torch.float64, device=ctx.device)
            window = torch.zeros_like(sums)
            self.grad_norms.zero_()
            steps = window_steps = 0
            restarted = False
            for atoms in step_atoms[p.step_in_epoch :].tolist():
                stats = self._train_step(micro, atoms)
                if stats is None and self.steps_skipped < SKIP_PATIENCE:
                    p.step_in_epoch += 1
                    continue
                if stats is None or self._unstable(stats):
                    self._restart()
                    restarted = True
                    break
                sums += stats
                window += stats
                steps += 1
                window_steps += 1
                p.step_in_epoch += 1
                if p.step % cfg.run.log_every == 0:
                    self._log_steps(window, window_steps)
                    self._log_expert_loads()
                    window.zero_()
                    self.grad_norms.zero_()
                    window_steps = 0
                now = time.monotonic()
                calm = self.steps_above == 0
                if calm and now - last_save > 60 * cfg.run.checkpoint_minutes:
                    self._save(LAST)
                    last_save = now
                if limit is not None and p.step_in_epoch % SYNC_EVERY == 0:
                    over = torch.tensor([float(now - start > limit)], device=ctx.device)
                    if all_reduce_sum(over).item() > 0:
                        self._save(LAST)
                        return p
            if restarted:
                p = self.progress
                continue
            p.epoch += 1
            p.step_in_epoch = 0
            all_reduce_sum(sums)
            row = {
                "epoch": float(p.epoch),
                "step": float(p.step),
                "lr": self.opt.param_groups[0]["lr"],
                "train_loss": float(sums[0]) / max(1, steps),
                "train_force_mae": 1000 * float(sums[1] / sums[2]),
            }
            if p.epoch % cfg.run.eval_every == 0 or p.epoch == cfg.optim.epochs:
                for name in cfg.data.val:
                    val = evaluate(
                        self.model,
                        self._val_batches(name),
                        ctx.device,
                        precision=cfg.run.eval_precision,
                    )
                    row |= {f"{name}_{k}": v for k, v in val.items()}
                    if name == cfg.data.primary_val and val["force_mae"] < p.best_val:
                        p.best_val, p.best_epoch = val["force_mae"], p.epoch
                        self._save(BEST)
                    if name == cfg.data.primary_val and cfg.optim.schedule == Schedule.PLATEAU:
                        self._plateau(val["force_mae"])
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
