"""Tests for forward-pass precision."""

import torch
from pytest import mark

from sparse_moe_mlip.model import AtomTransformer, ModelConfig
from sparse_moe_mlip.model.precision import Precision, precision_context

TINY = ModelConfig(d=48, heads=4, layers=2, experts=2, ffn_mult=2)
Z = torch.tensor([[8, 1, 1, 6, 1, 1, 1, 7]])
MASK = torch.ones_like(Z, dtype=torch.bool)
POS = torch.randn(1, 8, 3, generator=torch.Generator().manual_seed(0)) * 2


def _forces(model: AtomTransformer, precision: Precision) -> torch.Tensor:
    with torch.no_grad(), precision_context(precision, "cpu"):
        return model(Z, POS, MASK)[1]


@mark.parametrize("precision", list(Precision))
def test_outputs_stay_fp32(precision: Precision) -> None:
    """Energies and forces come out in fp32 at every precision."""
    model = AtomTransformer(TINY).eval()
    with torch.no_grad(), precision_context(precision, "cpu"):
        energy, forces = model(Z, POS, MASK)
    assert energy.dtype == forces.dtype == torch.float32


def test_bf16_rounds_and_fp32_does_not() -> None:
    """bf16 autocast changes the forces; the fp32 context reproduces a plain fp32 pass."""
    torch.manual_seed(0)
    model = AtomTransformer(TINY).eval()
    with torch.no_grad():
        plain = model(Z, POS, MASK)[1]
    assert torch.equal(_forces(model, Precision.FP32), plain)
    assert (_forces(model, Precision.BF16) - plain).abs().max() > 0


def test_fp32_context_restores_matmul_precision() -> None:
    """The fp32 context switches off TF32 only while it is active, and tf32 switches it on."""
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("medium")
    try:
        with precision_context(Precision.FP32, "cpu"):
            assert torch.get_float32_matmul_precision() == "highest"
        with precision_context(Precision.TF32, "cpu"):
            assert torch.get_float32_matmul_precision() == "high"
        assert torch.get_float32_matmul_precision() == "medium"
    finally:
        torch.set_float32_matmul_precision(previous)


def test_fp16_is_not_a_precision() -> None:
    """Only bf16, tf32, and fp32 are offered."""
    assert [str(p) for p in Precision] == ["bf16", "tf32", "fp32"]
