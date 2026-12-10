"""Tests for the inference-latency benchmark."""

from pathlib import Path

import numpy as np
import torch
from pytest import mark

from sparse_moe_mlip.bench.latency import benchmark, pack
from sparse_moe_mlip.data.packed import write_packed
from sparse_moe_mlip.model.transformer import GLOBAL_TOKENS
from sparse_moe_mlip.train.config import RunConfig
from tests.molecules import spring_molecule


def test_pack_covers_every_molecule_within_budget() -> None:
    """Batches hold each molecule once, sorted by size, and stay within the token budget."""
    natoms = np.random.default_rng(0).integers(1, 60, size=200)
    budget = 256
    batches = pack(natoms, budget)
    flat = [i for b in batches for i in b]
    assert sorted(flat) == list(range(len(natoms)))
    assert np.all(np.diff(natoms[flat]) >= 0)
    for b in batches:
        assert len(b) * (natoms[b].max() + GLOBAL_TOKENS) <= budget


def test_pack_keeps_an_oversized_molecule_alone() -> None:
    """A molecule above the budget still gets a batch of its own."""
    assert pack(np.array([3, 500, 2]), 64) == [[2, 0], [1]]
    assert pack(np.array([], dtype=int), 64) == []


@mark.skipif(not torch.cuda.is_available(), reason="the benchmark times CUDA kernels")
def test_benchmark_reports_every_budget(tmp_path: Path) -> None:
    """A tiny untrained model is timed at each budget, with a breakdown at the fastest."""
    rng = np.random.default_rng(0)
    write_packed(
        tmp_path / "val", [spring_molecule(rng, int(rng.integers(3, 9))) for _ in range(32)]
    )
    run = tmp_path / "run"
    run.mkdir()
    RunConfig.model_validate(
        {
            "model": {"d": 48, "heads": 2, "layers": 2, "experts": 4, "ffn_mult": 2},
            "data": {"train": tmp_path / "val", "val": {"val": tmp_path / "val"}},
            "run": {"out_dir": run},
        }
    ).to_yaml(run / "config.yaml")
    result = benchmark(tmp_path / "val", {"tiny": run}, molecules=16, budgets=(64, 256), repeats=1)
    timed = result["models"]["tiny"]
    assert not timed["trained"]
    assert [r["budget"] for r in timed["timings"]] == [64, 256]
    best = [r for r in timed["timings"] if r.get("best")]
    assert len(best) == 1
    assert set(best[0]["breakdown_us_per_atom"]) == {"attention", "routing", "experts", "other"}
