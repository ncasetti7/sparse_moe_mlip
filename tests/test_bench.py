"""Tests for the benchmark helpers."""

from pytest import approx

from sparse_moe_mlip.bench.timing import dense_equivalent
from sparse_moe_mlip.model import AtomTransformer, ModelConfig


def test_dense_equivalent_matches_total_parameters() -> None:
    """The dense comparison model has the same total parameters as the mixture of experts.

    They differ only by the per-expert output biases, a negligible fraction.
    """
    moe = ModelConfig(d=64, heads=2, layers=2, experts=8, ffn_mult=4)
    moe_total, moe_active = AtomTransformer(moe).parameter_counts()
    dense_total, dense_active = AtomTransformer(dense_equivalent(moe)).parameter_counts()
    assert dense_total == approx(moe_total, rel=1e-2)
    assert dense_active == dense_total
    assert moe_active < moe_total / 4
