"""Tests for sharded evaluation of a checkpoint on a full validation set."""

import json
from pathlib import Path

import numpy as np
import torch
from pytest import MonkeyPatch, approx, fixture, raises

from sparse_moe_mlip.data.packed import PackedDataset, Structure, write_packed
from sparse_moe_mlip.data.reference import EnergyReference, fit_reference
from sparse_moe_mlip.eval import full
from sparse_moe_mlip.eval.full import RESULT, evaluate_shard, merge_shards, shard_path
from sparse_moe_mlip.eval.metrics import evaluate
from sparse_moe_mlip.model import AtomTransformer
from sparse_moe_mlip.model.precision import Precision
from sparse_moe_mlip.train.config import RunConfig
from tests.molecules import spring_molecule

SOURCES = ("biomolecules", "electrolytes")


@fixture
def run(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Write a tiny validation set, a run config with its reference, and random weights.

    Returns:
        Config, checkpoint, and validation set
    """
    rng = np.random.default_rng(0)
    mols = []
    for i in range(13):
        m = spring_molecule(rng, int(rng.integers(2, 6)), charge=i % 3 - 1, spin=1 + i % 2)
        mols.append(
            Structure(m.numbers, m.positions, m.forces, m.energy, m.charge, m.spin, SOURCES[i % 2])
        )
    write_packed(tmp_path / "val", mols)
    fit_reference(PackedDataset(tmp_path / "val")).save(tmp_path / "reference.json")
    cfg = RunConfig.model_validate(
        {
            "model": {"d": 48, "heads": 2, "layers": 1, "experts": 2, "ffn_mult": 2},
            "data": {
                "train": tmp_path / "val",
                "val": {"val": tmp_path / "val"},
                "reference": tmp_path / "reference.json",
                "val_batch_size": 4,
            },
            "run": {"out_dir": tmp_path / "run"},
        }
    )
    cfg.to_yaml(tmp_path / "config.yaml")
    torch.manual_seed(0)
    torch.save({"model": AtomTransformer(cfg.model.build()).state_dict()}, tmp_path / "w.pt")
    return tmp_path / "config.yaml", tmp_path / "w.pt", tmp_path / "val"


def test_merged_shards_match_one_shard(
    run: tuple[Path, Path, Path], tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """Two shards of interleaved blocks merge to the single-shard errors, per group and source."""
    monkeypatch.setattr(full, "BLOCK", 3)
    evaluate_shard(*run, tmp_path / "one")
    one = merge_shards(tmp_path / "one")
    for shard in range(2):
        evaluate_shard(*run, tmp_path / "two", shard=shard, shards=2, batch_size=2)
    rows = [json.loads(shard_path(tmp_path / "two", s, 2).read_text()) for s in range(2)]
    assert [r["molecules"] for r in rows] == [7, 6]
    two = merge_shards(tmp_path / "two")
    assert json.loads((tmp_path / "two" / RESULT).read_text()) == two
    assert two["molecules"] == one["molecules"] == 13
    assert two["precision"] == "fp32"
    by_source = two.pop("by_source")
    assert isinstance(by_source, dict)
    assert set(by_source) >= {f"force_mae_{s}" for s in SOURCES}
    assert by_source == approx(one.pop("by_source"))
    assert {k: v for k, v in two.items() if k != "weights"} == approx(
        {k: v for k, v in one.items() if k != "weights"}
    )


def test_shard_errors_match_in_training_evaluation(
    run: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    """The merged force and energy errors equal those of the validation pass used in training."""
    config, weights, val = run
    result = merge_shards(evaluate_shard(config, weights, val, tmp_path / "out").parent)
    cfg = RunConfig.from_yaml(config)
    model = AtomTransformer(cfg.model.build())
    model.load_state_dict(torch.load(weights, weights_only=True)["model"])
    ds = PackedDataset(val)
    offset = EnergyReference.load(tmp_path / "reference.json").baseline(ds)
    batches = [ds.batch(range(i, min(i + 4, len(ds))), offset) for i in range(0, len(ds), 4)]
    want = evaluate(model, batches, torch.device("cpu"), precision=Precision.FP32)
    for key in ("force_mae", "energy_mae", "force_mae_charged_open"):
        assert result[key] == approx(want[key], rel=1e-5)


def test_existing_shard_is_skipped(run: tuple[Path, Path, Path], tmp_path: Path) -> None:
    """A shard whose file exists is not recomputed, so interrupted jobs can be rerun."""
    out = evaluate_shard(*run, tmp_path / "out", shard=1, shards=2)
    out.write_text('{"sentinel": true}')
    assert evaluate_shard(*run, tmp_path / "out", shard=1, shards=2) == out
    assert json.loads(out.read_text()) == {"sentinel": True}


def test_merge_needs_every_shard(run: tuple[Path, Path, Path], tmp_path: Path) -> None:
    """Merging refuses to report errors from an incomplete set of shards."""
    with raises(FileNotFoundError):
        merge_shards(tmp_path / "out")
    evaluate_shard(*run, tmp_path / "out", shard=0, shards=2)
    with raises(FileNotFoundError, match="1 of 2"):
        merge_shards(tmp_path / "out")
