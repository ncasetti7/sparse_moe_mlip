"""Tests for the training schedule, loss, and loop."""

import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from pytest import approx, fixture, mark

from sparse_moe_mlip.data.packed import Batch, PackedDataset, Structure, write_packed
from sparse_moe_mlip.model import AtomTransformer, ModelConfig
from sparse_moe_mlip.model.moe import ExpertFFN, Gate, Routing
from sparse_moe_mlip.train import trainer as trainer_module
from sparse_moe_mlip.train.config import Loss, OptimSection, RunConfig, Schedule
from sparse_moe_mlip.train.distributed import Context
from sparse_moe_mlip.train.muon import MuonAdamW
from sparse_moe_mlip.train.schedule import lr_multiplier, plateau_update
from sparse_moe_mlip.train.trainer import (
    LAST,
    RESTART,
    Trainer,
    build_optimizer,
    loss_terms,
    random_rotations,
    target_scales,
)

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


def _config(
    data: Path,
    out: Path,
    epochs: int,
    schedule: Schedule = Schedule.COSINE,
    *,
    global_batch: int = 16,
    micro_batch: int = 16,
    warmup: float = 0.1,
    **optim: float | str,
) -> RunConfig:
    return RunConfig.model_validate(
        {
            "model": {"d": 32, "heads": 2, "layers": 2, "experts": 4, "charge_spin": "none"},
            "data": {
                "train": data / "train",
                "val": {"val": data / "val"},
                "global_batch_size": global_batch,
                "micro_batch_size": micro_batch,
                "bucket": None,
                "rotate": False,
                "workers": 0,
            },
            "optim": {
                "lr": 3e-3,
                "epochs": epochs,
                "warmup_fraction": warmup,
                "schedule": schedule,
                **optim,
            },
            "run": {"out_dir": out, "precision": "fp32", "log_every": 4},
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


def test_plateau_reference_moves_only_on_real_improvement() -> None:
    """Small gains do not reset the wait; they count only once they add up past the threshold."""
    state, plateaus = (float("inf"), 0), []
    for val in [1.0, 0.997, 0.994, 0.991, 0.98, 0.98, 0.98]:
        ref, waited, plateau = plateau_update(val, *state, patience=3, threshold=0.01)
        state = (ref, waited)
        plateaus.append(plateau)
    assert plateaus == [False, False, False, True, False, False, False]
    assert state == (0.98, 2)


def test_plateau_schedule_cuts_learning_rate_then_stops(
    data: Path, tmp_path: Path, monkeypatch
) -> None:
    """Each validation plateau scales every learning rate down; the one after the last cut stops.

    Training then ends before `epochs`.
    """
    errors = iter([1.0, 1.0, 0.5, 0.5, 0.5])
    monkeypatch.setattr(
        trainer_module, "evaluate", lambda *a, **k: {"force_mae": next(errors), "energy_mae": 1.0}
    )
    cfg = _config(
        data,
        tmp_path / "run",
        20,
        Schedule.PLATEAU,
        warmup=0.0,
        plateau_patience=1,
        plateau_cuts=2,
    )
    trainer = Trainer(cfg, CPU)
    progress = trainer.fit()
    assert (progress.done, progress.epoch, progress.plateau_cuts) == (True, 5, 2)
    assert progress.lr_scale == approx(0.25)
    assert trainer.opt.param_groups[0]["lr"] == approx(0.25 * 3e-3)
    lrs = [float(r["lr"]) for r in csv.DictReader((tmp_path / "run" / "metrics.csv").open())]
    assert lrs == approx([3e-3, 3e-3, 1.5e-3, 1.5e-3, 0.75e-3])
    resumed = Trainer(cfg, CPU).progress
    assert (resumed.plateau_ref, resumed.plateau_cuts, resumed.done) == (0.5, 2, True)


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
    step_rows = (tmp_path / "run" / "steps.csv").read_text().splitlines()
    assert len(step_rows) == 1 + first.step // trainer.cfg.run.log_every


@mark.parametrize("optimizer", ["adamw", "muon"])
def test_resumed_run_matches_uninterrupted_run(data: Path, tmp_path: Path, optimizer: str) -> None:
    """Stopping after one epoch and resuming gives the same weights as training straight through.

    Uses a constant schedule without warmup so the shorter first run sees the same learning
    rates.
    """

    def cfg(out: str, epochs: int) -> RunConfig:
        return _config(
            data, tmp_path / out, epochs, Schedule.CONSTANT, warmup=0, optimizer=optimizer
        )

    straight = Trainer(cfg("a", 2), CPU)
    straight.fit()
    Trainer(cfg("b", 1), CPU).fit()
    resumed = Trainer(cfg("b", 2), CPU)
    resumed.progress.done = False
    resumed.fit()
    for (name, a), b in zip(
        straight.model.state_dict().items(), resumed.model.state_dict().values(), strict=True
    ):
        assert torch.allclose(a, b, atol=1e-6), name


def test_resumed_run_drops_log_rows_after_checkpoint(data: Path, tmp_path: Path) -> None:
    """Rows logged after the last checkpoint are dropped on resume instead of repeated."""
    out = tmp_path / "run"
    Trainer(_config(data, out, 1), CPU).fit()
    lines = (out / "steps.csv").read_text().splitlines()
    (out / "steps.csv").write_text(
        "\n".join([*lines, lines[-1].replace(lines[-1].split(",")[0], "999", 1)]) + "\n"
    )
    Trainer(_config(data, out, 1), CPU)
    steps = [row.split(",")[0] for row in (out / "steps.csv").read_text().splitlines()[1:]]
    assert len(steps) == len(set(steps)) == len(lines) - 1
    assert "999" not in steps


def test_branch_takes_optimizer_state_but_configured_learning_rates(
    data: Path, tmp_path: Path
) -> None:
    """A branch with `init_optimizer` restores the momenta while its own config sets the rates."""
    Trainer(_config(data, tmp_path / "a", 1, optimizer="muon"), CPU).fit()
    cfg = _config(data, tmp_path / "b", 1, optimizer="muon", lr=1e-3, muon_lr=2e-3)
    run = cfg.run.model_copy(update={"init_from": tmp_path / "a" / LAST, "init_optimizer": True})
    branch = Trainer(cfg.model_copy(update={"run": run}), CPU)
    saved = torch.load(tmp_path / "a" / LAST, weights_only=True)["opt"]["state"]
    state = branch.opt.state_dict()["state"]
    assert branch.progress.step == 0
    torch.testing.assert_close(state, saved, rtol=0, atol=0)
    assert {g["base_lr"] for g in branch.opt.param_groups} == {1e-3, 2e-3}


def test_accumulated_step_matches_one_large_batch(data: Path, tmp_path: Path) -> None:
    """Accumulating two micro-batches gives the same step loss and gradients as one batch.

    Gradients rather than weights are compared: Adam turns float noise in gradients that are
    exactly zero (attention key biases) into full-size updates.
    """
    grads = []
    for name, micro in (("whole", 32), ("split", 16)):
        torch.manual_seed(0)
        trainer = Trainer(
            _config(data, tmp_path / name, 1, global_batch=32, micro_batch=micro), CPU
        )
        index_batches, step_atoms = trainer._epoch_plan(0)
        batches = iter([trainer.train_ds.batch(b, trainer.train_offset) for b in index_batches])
        stats = trainer._train_step(batches, float(step_atoms[0]))
        assert stats is not None
        grads.append(
            (stats, [p.grad.clone() for p in trainer.model.parameters() if p.grad is not None])
        )
    (stats_a, grads_a), (stats_b, grads_b) = grads
    assert torch.allclose(stats_a, stats_b)
    for a, b in zip(grads_a, grads_b, strict=True):
        assert torch.allclose(a, b, atol=1e-6)


def test_loss_shares_add_up_to_step_loss() -> None:
    """Per-micro-batch loss shares sum to the loss of the combined batch."""
    rng = np.random.default_rng(1)
    with TemporaryDirectory() as tmp:
        mols = [_spring_molecule(rng, n) for n in (3, 8, 4, 6)]
        write_packed(Path(tmp) / "ds", mols)
        ds = PackedDataset(Path(tmp) / "ds")
        parts = [ds.batch([0, 1]), ds.batch([2, 3])]
        whole = ds.batch(range(4))
        atoms = float(ds.natoms.sum())

        def share(b: Batch) -> float:
            pred_e = torch.zeros_like(b.energy)
            pred_f = torch.zeros_like(b.forces)
            loss, _ = loss_terms(
                b, pred_e, pred_f, loss=Loss.MAE, energy_weight=1, atoms=atoms, molecules=4
            )
            return float(loss)

        assert sum(share(b) for b in parts) == approx(share(whole))


def test_l2mae_uses_error_vector_length() -> None:
    """The L2MAE force term averages each real atom's error-vector length."""
    rng = np.random.default_rng(2)
    with TemporaryDirectory() as tmp:
        write_packed(Path(tmp) / "ds", [_spring_molecule(rng, n) for n in (2, 3)])
        batch = PackedDataset(Path(tmp) / "ds").batch([0, 1])
    pred = batch.forces.clone()
    pred[0, 0] += torch.tensor([3.0, 4.0, 0.0])
    pred[1, 2] += torch.tensor([0.0, 0.0, 2.0])
    loss, _ = loss_terms(
        batch, batch.energy, pred, loss=Loss.L2MAE, energy_weight=1, atoms=5, molecules=2
    )
    assert float(loss) == approx((5 + 2) / 5)


def test_non_finite_loss_restarts_from_checkpoint_at_half_learning_rate(
    data: Path, tmp_path: Path, monkeypatch
) -> None:
    """A non-finite step loss reloads the last checkpoint and halves the learning rate."""
    trainer = Trainer(_config(data, tmp_path / "run", epochs=2), CPU)
    step = Trainer._train_step
    calls = []

    def spiking_step(self: Trainer, micro, atoms: float) -> torch.Tensor:
        stats = step(self, micro, atoms)
        assert stats is not None
        calls.append(self.progress.step)
        return stats * float("nan") if len(calls) == 3 else stats

    monkeypatch.setattr(Trainer, "_train_step", spiking_step)
    progress = trainer.fit()
    assert progress.done
    assert progress.restarts == 1
    assert progress.lr_scale == approx(0.5)
    assert trainer.opt.param_groups[0]["lr"] <= 0.5 * 3e-3


def test_single_outlier_step_does_not_restart(data: Path, tmp_path: Path, monkeypatch) -> None:
    """One step far above the running average is an outlier batch, not an instability."""
    monkeypatch.setattr("sparse_moe_mlip.train.trainer.SPIKE_GRACE", 0)
    trainer = Trainer(_config(data, tmp_path / "run", epochs=2), CPU)
    step = Trainer._train_step
    calls = []

    def outlier_step(self: Trainer, micro, atoms: float) -> torch.Tensor:
        stats = step(self, micro, atoms)
        assert stats is not None
        calls.append(self.progress.step)
        return stats * 100 if len(calls) == 4 else stats

    monkeypatch.setattr(Trainer, "_train_step", outlier_step)
    progress = trainer.fit()
    assert progress.done
    assert progress.restarts == 0


def test_restart_replays_training_exactly(data: Path, tmp_path: Path, monkeypatch) -> None:
    """With the learning-rate cut undone, a spike restart ends at the uninterrupted weights."""
    straight = Trainer(_config(data, tmp_path / "a", 2, Schedule.CONSTANT, warmup=0), CPU)
    straight.fit()
    restart, step = Trainer._restart, Trainer._train_step
    calls = []

    def keep_lr(self: Trainer) -> None:
        restart(self)
        self.progress.lr_scale = 1.0

    def spiking_step(self: Trainer, micro, atoms: float) -> torch.Tensor:
        stats = step(self, micro, atoms)
        assert stats is not None
        calls.append(self.progress.step)
        return stats * float("nan") if len(calls) == 9 else stats

    monkeypatch.setattr(Trainer, "_restart", keep_lr)
    monkeypatch.setattr(Trainer, "_train_step", spiking_step)
    replayed = Trainer(_config(data, tmp_path / "b", 2, Schedule.CONSTANT, warmup=0), CPU)
    assert replayed.fit().restarts == 1
    assert (tmp_path / "a" / "steps.csv").read_text() == (tmp_path / "b" / "steps.csv").read_text()
    for (name, a), b in zip(
        straight.model.state_dict().items(), replayed.model.state_dict().values(), strict=True
    ):
        assert torch.allclose(a, b, atol=1e-6), name


def _scaled_steps(monkeypatch, factor: float, first: int, count: int) -> list[str]:
    """Scale the loss of `count` steps from the `first`-th call; return notified subjects."""
    monkeypatch.setattr("sparse_moe_mlip.train.trainer.SPIKE_GRACE", 0)
    step, calls, notes = Trainer._train_step, [], []

    def scaled_step(self: Trainer, micro, atoms: float) -> torch.Tensor:
        stats = step(self, micro, atoms)
        assert stats is not None
        calls.append(self.progress.step)
        return stats * factor if first <= len(calls) < first + count else stats

    monkeypatch.setattr(Trainer, "_train_step", scaled_step)
    monkeypatch.setattr(Trainer, "_notify", lambda self, subject, body: notes.append(subject))
    return notes


def test_loss_excursion_warns_without_restarting(data: Path, tmp_path: Path, monkeypatch) -> None:
    """A sustained excursion below the divergence level is reported once and trained through."""
    notes = _scaled_steps(monkeypatch, 3, first=5, count=6)
    cfg = _config(data, tmp_path / "run", 8, warn_patience=3, diverge_patience=4)
    progress = Trainer(cfg, CPU).fit()
    assert progress.done
    assert progress.restarts == 0
    assert progress.lr_scale == 1
    assert len(notes) == 1
    assert notes[0].startswith("loss excursion")


def test_divergence_restarts(data: Path, tmp_path: Path, monkeypatch) -> None:
    """`diverge_patience` steps above the divergence level restart at half the learning rate."""
    notes = _scaled_steps(monkeypatch, 100, first=5, count=4)
    cfg = _config(data, tmp_path / "run", 8, warn_patience=2, diverge_patience=4)
    progress = Trainer(cfg, CPU).fit()
    assert progress.done
    assert progress.restarts == 1
    assert progress.lr_scale == approx(0.5)
    assert notes[-1].startswith("restart")


def test_non_finite_gradient_skips_the_step(data: Path, tmp_path: Path, monkeypatch) -> None:
    """A step with a NaN loss leaves the weights finite and trains on without a restart."""
    terms, calls = trainer_module.loss_terms, []

    def nan_once(*args, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        loss, force_abs = terms(*args, **kwargs)
        calls.append(1)
        return (loss * math.nan if len(calls) == 3 else loss), force_abs

    monkeypatch.setattr(trainer_module, "loss_terms", nan_once)
    trainer = Trainer(_config(data, tmp_path / "run", 2), CPU)
    progress = trainer.fit()
    assert progress.done
    assert progress.restarts == 0
    assert all(torch.isfinite(p).all() for p in trainer.model.parameters())


def test_manual_restart_flag_halves_learning_rate_once(data: Path, tmp_path: Path) -> None:
    """`smm restart` leaves a flag that the next job applies to the last checkpoint and clears."""
    cfg = _config(data, tmp_path / "run", 1)
    Trainer(cfg, CPU).fit()
    (tmp_path / "run" / RESTART).touch()
    resumed = Trainer(cfg, CPU).progress
    assert (resumed.lr_scale, resumed.restarts) == (0.5, 1)
    assert not (tmp_path / "run" / RESTART).exists()
    assert (tmp_path / "run" / LAST).exists()


def test_logged_loss_averages_steps_in_window(data: Path, tmp_path: Path, monkeypatch) -> None:
    """Rows after an epoch boundary average only the steps they cover (6 steps, log every 4)."""
    step = Trainer._train_step

    def unit_step(self: Trainer, micro, atoms: float) -> torch.Tensor:
        stats = step(self, micro, atoms)
        assert stats is not None
        return torch.stack([torch.ones_like(stats[0]), stats[1], stats[2]])

    monkeypatch.setattr(Trainer, "_train_step", unit_step)
    Trainer(_config(data, tmp_path / "run", 3), CPU).fit()
    with (tmp_path / "run" / "steps.csv").open() as f:
        losses = [float(row["train_loss"]) for row in csv.DictReader(f)]
    assert losses == approx([1.0] * len(losses))


def test_muon_takes_block_matrices_and_adamw_the_rest() -> None:
    """Muon gets attention and expert matrices; embeddings, norms, and heads stay on AdamW."""
    model = AtomTransformer(ModelConfig(d=16, heads=2, layers=1, experts=2))
    opt = build_optimizer(model, OptimSection(optimizer="muon"))
    names = {id(p): n for n, p in model.named_parameters()}
    groups = {
        (g["muon"], g["in_out"]): {names[id(p)] for p in g["params"]} for g in opt.param_groups
    }
    assert "blocks.0.qkv.weight" in groups[True, False]
    assert {"blocks.0.ffn.W1", "blocks.0.global_ffn.W2"} <= groups[True, True]
    assert {"embed.weight", "blocks.0.n1.weight", "energy_head.hidden.weight"} <= groups[
        False, False
    ]
    assert opt.param_groups[0]["base_lr"] == OptimSection().lr


def test_sigmoid_router_gate_trains_with_adamw() -> None:
    """The DeepSeek-style gate goes to AdamW; the original softmax gate stays on Muon."""
    for gate, on_muon in ((Gate.SIGMOID, False), (Gate.SOFTMAX, True)):
        model = AtomTransformer(
            ModelConfig(d=16, heads=2, layers=1, experts=2, routing=Routing.LOSS_FREE, gate=gate)
        )
        opt = build_optimizer(model, OptimSection(optimizer="muon"))
        names = {id(p): n for n, p in model.named_parameters()}
        muon = {names[id(p)] for g in opt.param_groups if g.get("muon") for p in g["params"]}
        assert ("blocks.0.ffn.gate.weight" in muon) is on_muon
        assert "blocks.0.ffn.W1" in muon


def test_experts_adamw_moves_only_routed_experts() -> None:
    """`experts_adamw` moves routed expert matrices to AdamW; attention and dense FFNs keep Muon."""
    model = AtomTransformer(ModelConfig(d=16, heads=2, layers=1, experts=2))
    for flag in (False, True):
        opt = build_optimizer(model, OptimSection(optimizer="muon", experts_adamw=flag))
        names = {id(p): n for n, p in model.named_parameters()}
        muon = {names[id(p)] for g in opt.param_groups if g.get("muon") for p in g["params"]}
        routed = {"blocks.0.ffn.W1", "blocks.0.ffn.W2"} & muon
        assert routed == (set() if flag else {"blocks.0.ffn.W1", "blocks.0.ffn.W2"})
        assert {"blocks.0.qkv.weight", "blocks.0.o.weight", "blocks.0.global_ffn.W1"} <= muon
    dense = AtomTransformer(ModelConfig(d=16, heads=2, layers=1, experts=1))
    opt = build_optimizer(dense, OptimSection(optimizer="muon", experts_adamw=True))
    names = {id(p): n for n, p in dense.named_parameters()}
    muon = {names[id(p)] for g in opt.param_groups if g.get("muon") for p in g["params"]}
    assert "blocks.0.ffn.W1" in muon


def _param_lrs(model: torch.nn.Module, o: OptimSection) -> dict[str, float]:
    opt = build_optimizer(model, o)
    names = {id(p): n for n, p in model.named_parameters()}
    for g in opt.param_groups:
        assert g["base_lr"] == g["lr"]
    return {names[id(p)]: g["lr"] for g in opt.param_groups for p in g["params"]}


@mark.parametrize("optimizer", ["adamw", "muon"])
def test_expert_lr_mult_boosts_only_routed_experts(optimizer: str) -> None:
    """`expert_lr_mult` scales routed expert weights and biases; everything else keeps its rate."""
    model = AtomTransformer(ModelConfig(d=16, heads=2, layers=1, experts=2, bias=True))
    o = OptimSection(optimizer=optimizer, lr=1e-4, muon_lr=1e-2, decay_vectors=False)
    base = _param_lrs(model, o)
    boosted = _param_lrs(model, o.model_copy(update={"expert_lr_mult": 8.0}))
    assert set(base) == set(boosted)
    routed = {f"blocks.0.ffn.{w}" for w in ("W1", "W2", "b1", "b2")}
    for name, lr in boosted.items():
        assert lr == approx(base[name] * (8.0 if name in routed else 1.0)), name


def test_expert_lr_mult_leaves_dense_models_alone() -> None:
    """A dense model has no routed experts, so the multiplier changes no learning rate."""
    model = AtomTransformer(ModelConfig(d=16, heads=2, layers=1, experts=1, bias=True))
    o = OptimSection(optimizer="muon")
    assert _param_lrs(model, o.model_copy(update={"expert_lr_mult": 8.0})) == _param_lrs(model, o)


def test_vector_decay_exemption_matches_huggingface() -> None:
    """With `decay_vectors: false`, biases and norm gains skip decay; weight matrices keep it."""
    model = AtomTransformer(ModelConfig(d=16, heads=2, layers=1, experts=2, bias=True))
    for optimizer in ("adamw", "muon"):
        opt = build_optimizer(model, OptimSection(optimizer=optimizer, decay_vectors=False))
        names = {id(p): n for n, p in model.named_parameters()}
        exempt = {
            names[id(p)] for g in opt.param_groups if g["weight_decay"] == 0 for p in g["params"]
        }
        assert {"blocks.0.n1.weight", "blocks.0.qkv.bias", "blocks.0.ffn.b1"} <= exempt
        assert not exempt & {"embed.weight", "blocks.0.qkv.weight", "blocks.0.ffn.W1"}


def test_steps_log_gradient_and_parameter_norms(data: Path, tmp_path: Path) -> None:
    """Every step row carries positive gradient and parameter norms, the mean below the max."""
    Trainer(_config(data, tmp_path / "run", 1), CPU).fit()
    with (tmp_path / "run" / "steps.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert rows
    for row in rows:
        assert 0 < float(row["grad_norm"]) <= float(row["grad_norm_max"])
        assert float(row["param_norm"]) > 0


def _motif_muon_step(w: torch.Tensor, buf: torch.Tensor, g: torch.Tensor, lr: float) -> None:
    """One step of motif-technologies/optimizer's Muon on a single matrix (its `base` path)."""
    buf.mul_(0.95).add_(g)
    x = g.add(buf, alpha=0.95)
    tall = x.size(0) > x.size(1)
    x = (x.T if tall else x) / ((x.T if tall else x).norm() + 1e-7)
    x = x.bfloat16()
    for _ in range(5):
        a = x @ x.T
        x = torch.addmm(x, torch.addmm(a, a, a, alpha=2.0315, beta=-4.7750), x, beta=3.4445)
    u = (x.T if tall else x).float()
    w.mul_(1 - lr * 1e-4)
    w.add_(u, alpha=-lr * 0.2 * max(w.shape) ** 0.5)


def test_kreiman_muon_matches_motif_kernel_on_separate_projections() -> None:
    """Fused query/key/value under `muon_style: kreiman` moves like the kernel's three matrices."""
    torch.manual_seed(0)
    d = 8
    model = AtomTransformer(ModelConfig(d=d, heads=2, layers=1, experts=1))
    o = OptimSection(optimizer="muon", muon_style="kreiman", lr=0.01, muon_lr=0.01)
    opt = build_optimizer(model, o)
    qkv = dict(model.named_parameters())["blocks.0.qkv.weight"]
    ref = [w.detach().clone() for w in qkv.detach().chunk(3)]
    bufs = [torch.zeros_like(w) for w in ref]
    for _ in range(3):
        grad = torch.randn_like(qkv)
        for p in model.parameters():
            p.grad = torch.zeros_like(p)
        qkv.grad = grad.clone()
        opt.step()
        for w, buf, g in zip(ref, bufs, grad.chunk(3), strict=True):
            _motif_muon_step(w, buf, g, 0.01)
    assert torch.allclose(qkv.detach(), torch.cat(ref), atol=2e-3, rtol=0)


def test_kreiman_muon_splits_fused_projections() -> None:
    """Query/key/value split in three and gated first layers in two; others stay whole."""
    model = AtomTransformer(ModelConfig(d=16, heads=2, layers=1, experts=2))
    opt = build_optimizer(model, OptimSection(optimizer="muon", muon_style="kreiman"))
    names = {id(p): n for n, p in model.named_parameters()}
    split = {names[id(p)]: g["split"] for g in opt.param_groups if g["muon"] for p in g["params"]}
    assert split["blocks.0.qkv.weight"] == 3
    assert split["blocks.0.ffn.W1"] == split["blocks.0.global_ffn.W1"] == 2
    assert split["blocks.0.ffn.W2"] == split["blocks.0.o.weight"] == 1
    assert all(g["moonlight"] for g in opt.param_groups if g["muon"])


def test_auxiliary_adamw_matches_torch() -> None:
    """MuonAdamW's AdamW groups take the same steps as `torch.optim.AdamW`."""
    torch.manual_seed(0)
    a, b = torch.randn(5, requires_grad=True), torch.zeros(5, requires_grad=True)
    with torch.no_grad():
        b.copy_(a)
    ours = MuonAdamW([{"params": [a], "lr": 1e-2, "weight_decay": 0.1}])
    ref = torch.optim.AdamW([b], lr=1e-2, weight_decay=0.1)
    for _ in range(3):
        g = torch.randn(5)
        for p, opt in ((a, ours), (b, ref)):
            p.grad = g.clone()
            opt.step()
    assert torch.allclose(a, b, atol=1e-6)


def test_stacked_muon_update_matches_linear_layout() -> None:
    """An (in, out) expert stack moves exactly like the same matrices stored as (out, in)."""
    torch.manual_seed(0)
    stack = torch.randn(2, 4, 6, requires_grad=True)
    linears = [m.detach().mT.clone().requires_grad_(True) for m in stack]
    grad = torch.randn(2, 4, 6)
    muon = {"lr": 0.1, "weight_decay": 0.0, "muon": True}
    stacked = MuonAdamW([{"params": [stack], "in_out": True, **muon}])
    flat = MuonAdamW([{"params": linears, **muon}])
    stack.grad = grad.clone()
    for m, g in zip(linears, grad, strict=True):
        m.grad = g.mT.clone()
    stacked.step()
    flat.step()
    for m, s in zip(linears, stack, strict=True):
        assert torch.allclose(m.mT, s, atol=1e-6)


def test_target_scaling_divides_each_loss_term(data: Path) -> None:
    """Scaled losses divide the force and energy terms by the training-set deviations."""
    ds = PackedDataset(data / "train")
    force_std, energy_std = target_scales(ds, np.zeros(len(ds)))
    assert force_std > 0
    assert energy_std > 0
    batch = ds.batch(range(4))
    pred_e, pred_f = batch.energy + 1, batch.forces + 1
    atoms = float(batch.mask.sum())
    raw, _ = loss_terms(
        batch, pred_e, pred_f, loss=Loss.L2MAE, energy_weight=1, atoms=atoms, molecules=4
    )
    scaled, _ = loss_terms(
        batch,
        pred_e,
        pred_f,
        loss=Loss.L2MAE,
        energy_weight=1,
        atoms=atoms,
        molecules=4,
        force_scale=2,
        energy_scale=4,
    )
    force = float((pred_f - batch.forces)[batch.mask].norm(dim=-1).mean())
    energy = float((1 / batch.natoms).mean())
    assert float(raw) == approx(force + energy)
    assert float(scaled) == approx(force / 2 + energy / 4)


def test_muon_recipe_reduces_validation_error(data: Path, tmp_path: Path) -> None:
    """Muon with scaled targets trains: validation force error falls below its first epoch's."""
    cfg = _config(data, tmp_path / "run", 6, optimizer="muon", target_scaling="std")
    Trainer(cfg, CPU).fit()
    with (tmp_path / "run" / "metrics.csv").open() as f:
        errors = [float(row["val_force_mae"]) for row in csv.DictReader(f)]
    assert errors[-1] < errors[0]


def _muon_worker(rank: int, init: str, out: str) -> None:
    torch.distributed.init_process_group("gloo", init_method=init, rank=rank, world_size=2)
    torch.manual_seed(0)
    params = [torch.randn(3, 4, 6), torch.randn(5, 4), torch.randn(7, 3)]
    grads = [torch.randn_like(p) for p in params]
    opt = MuonAdamW([{"params": params, "lr": 0.1, "weight_decay": 0.01, "muon": True}])
    for p, g in zip(params, grads, strict=True):
        p.grad = g
    opt.step()
    torch.save(params, f"{out}.{rank}")
    torch.distributed.destroy_process_group()


def _balance_worker(rank: int, init: str, out: str) -> None:
    torch.distributed.init_process_group("gloo", init_method=init, rank=rank, world_size=2)
    torch.manual_seed(0)
    layer = ExpertFFN(8, 16, 4, routing=Routing.LOSS_FREE)
    with torch.no_grad():
        layer.gate.bias.copy_(
            torch.tensor([5.0, 0, 0, 0]) if rank == 0 else torch.tensor([0, 5.0, 0, 0])
        )
        layer.gate.weight.zero_()
    layer.train()
    layer.assign(torch.randn(64, 8), torch.ones(64, dtype=torch.long))
    layer.update_bias()
    torch.save(layer.ebias, f"{out}.{rank}")
    torch.distributed.destroy_process_group()


def test_sigmoid_router_balances_on_loads_from_every_rank(tmp_path: Path) -> None:
    """The bias update sums loads over ranks, so every rank applies the same update."""
    out = str(tmp_path / "bias")
    torch.multiprocessing.spawn(
        _balance_worker, args=(f"file://{tmp_path / 'init'}", out), nprocs=2, join=True
    )
    b0, b1 = torch.load(f"{out}.0"), torch.load(f"{out}.1")
    assert torch.equal(b0, b1)
    # rank 0 sends its 64 tokens to expert 0 and rank 1 to expert 1: on the summed load both are
    # overloaded (a rank seeing only its own load would raise the other's bias).
    assert (b0[:2] < 0).all()
    assert (b0[2:] > 0).all()


def test_distributed_muon_matches_single_process(tmp_path: Path) -> None:
    """Splitting orthogonalization across two ranks gives every rank the single-process step."""
    out = str(tmp_path / "params")
    torch.multiprocessing.spawn(
        _muon_worker, args=(f"file://{tmp_path / 'init'}", out), nprocs=2, join=True
    )
    torch.manual_seed(0)
    params = [torch.randn(3, 4, 6), torch.randn(5, 4), torch.randn(7, 3)]
    grads = [torch.randn_like(p) for p in params]
    opt = MuonAdamW([{"params": params, "lr": 0.1, "weight_decay": 0.01, "muon": True}])
    for p, g in zip(params, grads, strict=True):
        p.grad = g
    opt.step()
    for rank in range(2):
        for a, b in zip(torch.load(f"{out}.{rank}"), params, strict=True):
            assert torch.equal(a, b)


def _loss_free(cfg: RunConfig, band: float = 1.0) -> RunConfig:
    model = cfg.model.model_copy(update={"routing": Routing.LOSS_FREE, "balance_band": band})
    return cfg.model_copy(update={"model": model})


def test_expert_loads_logged_per_layer_and_sum_to_one(data: Path, tmp_path: Path) -> None:
    """Loss-free runs write one row per layer per log step; expert shares sum to one."""
    cfg = _loss_free(_config(data, tmp_path / "run", 1))
    Trainer(cfg, CPU).fit()
    with (tmp_path / "run" / "expert_loads.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (tmp_path / "run" / "steps.csv").open() as f:
        steps = [row["step"] for row in csv.DictReader(f)]
    assert [row["step"] for row in rows] == [s for s in steps for _ in range(cfg.model.layers)]
    for row in rows:
        shares = [float(row[f"e{k}"]) for k in range(cfg.model.experts)]
        assert sum(shares) == approx(1, abs=1e-4)
        assert float(row["max_over_mean"]) == approx(max(shares) * cfg.model.experts, abs=1e-3)


def test_expert_load_logging_leaves_training_unchanged(
    data: Path, tmp_path: Path, monkeypatch
) -> None:
    """Disabling the load log gives a bitwise-identical steps.csv: it is logging only."""
    cfg = _loss_free(_config(data, tmp_path / "a", 1))
    Trainer(cfg, CPU).fit()
    monkeypatch.setattr(Trainer, "_log_expert_loads", lambda self: None)
    Trainer(
        cfg.model_copy(update={"run": cfg.run.model_copy(update={"out_dir": tmp_path / "b"})}), CPU
    ).fit()
    assert (tmp_path / "a" / "steps.csv").read_text() == (tmp_path / "b" / "steps.csv").read_text()
    assert not (tmp_path / "b" / "expert_loads.csv").exists()


def test_element_routing_writes_no_expert_loads(data: Path, tmp_path: Path) -> None:
    """Element routing has no balanced layers, so no load log is written."""
    Trainer(_config(data, tmp_path / "run", 1), CPU).fit()
    assert not (tmp_path / "run" / "expert_loads.csv").exists()
