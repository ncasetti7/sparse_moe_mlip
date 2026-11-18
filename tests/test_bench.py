"""Tests for the benchmark helpers."""

import torch
from pytest import approx, mark

from sparse_moe_mlip.bench.timing import dense_equivalent, synthetic_batch, time_inference
from sparse_moe_mlip.model import AtomTransformer, BlockStyle, ModelConfig
from sparse_moe_mlip.model.precision import Precision


@mark.parametrize("block", list(BlockStyle))
def test_dense_equivalent_matches_total_parameters(block: BlockStyle) -> None:
    """The dense comparison model has the same total parameters as the mixture of experts.

    They differ only by per-expert biases or SwiGLU width rounding, a negligible fraction.
    """
    moe = ModelConfig(d=128, heads=2, layers=2, experts=8, ffn_mult=4, block=block)
    moe_total, moe_active = AtomTransformer(moe).parameter_counts()
    dense_total, dense_active = AtomTransformer(dense_equivalent(moe)).parameter_counts()
    assert dense_total == approx(moe_total, rel=1e-2)
    assert dense_active == dense_total
    assert moe_active < moe_total / 4


@mark.parametrize("precision", list(Precision))
def test_inference_timing_runs_at_every_precision(precision: Precision) -> None:
    """The inference benchmark runs the deployed (autocast) path at every precision."""
    cfg = ModelConfig(d=32, heads=2, layers=1, experts=2, ffn_mult=2)
    batch = synthetic_batch(2, 8, torch.device("cpu"))
    assert time_inference(cfg, batch, precision=precision, reps=1, warmup=0).ms > 0
