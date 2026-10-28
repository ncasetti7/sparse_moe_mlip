"""Tests for the benchmark helpers."""

from pytest import approx, mark

from sparse_moe_mlip.bench.timing import dense_equivalent
from sparse_moe_mlip.model import AtomTransformer, BlockStyle, ModelConfig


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
