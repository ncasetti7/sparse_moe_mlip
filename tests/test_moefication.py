"""Tests for converting a dense model into a mixture of experts."""

import json
from pathlib import Path

import numpy as np
import torch
from pytest import fixture, mark, raises

from sparse_moe_mlip.data.packed import PackedDataset, Structure, write_packed
from sparse_moe_mlip.model import AtomTransformer, Routing
from sparse_moe_mlip.model.moe import ExpertFFN
from sparse_moe_mlip.moefication import kmeans, moefy
from sparse_moe_mlip.train.config import RunConfig
from tests.molecules import spring_molecule

D = 48


def _config(path: Path, data: Path, **model: int | str) -> Path:
    RunConfig.model_validate(
        {
            "model": {"d": D, "heads": 2, "layers": 2, **model},
            "data": {"train": data, "val": {"val": data}},
            "run": {"out_dir": path.parent / path.stem},
        }
    ).to_yaml(path)
    return path


@fixture(scope="module")
def dense(tmp_path_factory) -> tuple[Path, Path, Path]:
    """Write a dataset of H, C, N, O molecules and a dense model with a strong feed-forward layer.

    The expert weights are scaled up from their 0.02 initialization so the feed-forward layers
    move the predictions and a poor conversion would show.

    Returns:
        Root directory, dense config, and dense checkpoint
    """
    root = tmp_path_factory.mktemp("moefy")
    rng = np.random.default_rng(0)
    mols = []
    for _ in range(48):
        m = spring_molecule(rng, int(rng.integers(3, 8)))
        numbers = rng.choice([1, 6, 7, 8], size=len(m.numbers)).astype(np.uint8)
        mols.append(Structure(numbers, m.positions, m.forces, m.energy, m.charge, m.spin))
    write_packed(root / "train", mols)
    config = _config(root / "dense.yaml", root / "train", experts=1, ffn_mult=2)
    torch.manual_seed(0)
    model = AtomTransformer(RunConfig.from_yaml(config).model.build())
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, ExpertFFN):
                m.W1.mul_(15)
                m.W2.mul_(15)
    torch.save({"model": model.state_dict()}, root / "dense.pt")
    return root, config, root / "dense.pt"


def _predict(config: Path, weights: Path, root: Path) -> tuple[torch.Tensor, torch.Tensor]:
    model = AtomTransformer(RunConfig.from_yaml(config).model.build())
    model.load_state_dict(torch.load(weights, weights_only=True)["model"], strict=True)
    batch = PackedDataset(root / "train").batch(range(48))
    with torch.no_grad():
        return model.eval()(batch.z, batch.pos, batch.mask, batch.charge, batch.spin)


@mark.parametrize(("routing", "experts"), [(Routing.ELEMENT, 4), (Routing.LOSS_FREE, 3)])
def test_moefy_writes_a_loadable_moe_checkpoint(
    dense: tuple[Path, Path, Path], routing: Routing, experts: int
) -> None:
    """The converted checkpoint loads strictly into the MoE model and tracks the dense model.

    Element-routed experts as wide as the dense layer can copy it, so their predictions stay
    close to the dense model's, much closer than with the feed-forward layers removed.
    """
    root, dense_config, dense_weights = dense
    name = f"{routing}_{experts}"
    moe_config = _config(
        root / f"{name}.yaml", root / "train", experts=experts, ffn_mult=2, routing=routing
    )
    out = moefy(
        dense_config, dense_weights, moe_config, root / name / "moe.pt", molecules=40, cap=300
    )
    stats = json.loads(out.with_suffix(".json").read_text())
    assert [s["layer"] for s in stats] == [0, 1]
    assert all(len(s["experts"]) == experts for s in stats)
    energy, forces = _predict(moe_config, out, root)
    assert torch.isfinite(energy).all()
    assert torch.isfinite(forces).all()
    state = torch.load(out, weights_only=True)["model"]
    if routing == Routing.LOSS_FREE:
        assert state["blocks.0.ffn.gate.weight"].abs().sum() > 0
        assert (state["blocks.0.ffn.ebias"] == 0).all()
        return
    want_e, want_f = _predict(dense_config, dense_weights, root)
    stripped = {
        k: v.zero_() if ".ffn." in k else v
        for k, v in torch.load(dense_weights, weights_only=True)["model"].items()
    }
    torch.save({"model": stripped}, root / "stripped.pt")
    base_e, base_f = _predict(dense_config, root / "stripped.pt", root)
    error = (forces - want_f).norm() / want_f.norm()
    assert error < 0.2
    assert error < 0.25 * (base_f - want_f).norm() / want_f.norm()
    assert (energy - want_e).norm() < 0.25 * (base_e - want_e).norm()


def test_element_routing_needs_enough_groups(dense: tuple[Path, Path, Path]) -> None:
    """Element routing reaches at most the eight element groups."""
    root, dense_config, dense_weights = dense
    moe_config = _config(root / "too_many.yaml", root / "train", experts=9, ffn_mult=1)
    with raises(ValueError, match="8 of 9"):
        moefy(dense_config, dense_weights, moe_config, root / "too_many.pt", molecules=8, cap=50)


def test_kmeans_separates_clusters() -> None:
    """k-means finds well-separated clusters."""
    torch.manual_seed(0)
    centers = torch.tensor([[0.0, 0], [10, 0], [0, 10]])
    x = torch.cat([c + torch.randn(30, 2) for c in centers])
    labels = kmeans(x, 3, seed=0)
    for k in range(3):
        assert len(set(labels[30 * k : 30 * (k + 1)].tolist())) == 1
    assert len(set(labels.tolist())) == 3
