"""Tests for forward-pass precision."""

from pathlib import Path

import torch
from pydantic import ValidationError
from pytest import mark, raises

from sparse_moe_mlip.model import AtomTransformer, ModelConfig
from sparse_moe_mlip.model.precision import Precision, precision_context
from sparse_moe_mlip.train.config import RunSection

TINY = ModelConfig(d=64, heads=4, layers=2, experts=2, ffn_mult=2)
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


def test_fp16_forces_are_closer_to_fp32_than_bf16() -> None:
    """fp16 keeps three more significant bits than bf16, so its forces deviate less from fp32."""
    torch.manual_seed(0)
    model = AtomTransformer(TINY).eval()
    exact = _forces(model, Precision.FP32)
    fp16 = (_forces(model, Precision.FP16) - exact).abs().max()
    bf16 = (_forces(model, Precision.BF16) - exact).abs().max()
    assert 0 < fp16 < bf16


def test_fp32_context_restores_matmul_precision() -> None:
    """The fp32 context switches off TF32 only while it is active."""
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        with precision_context(Precision.FP32, "cpu"):
            assert torch.get_float32_matmul_precision() == "highest"
        assert torch.get_float32_matmul_precision() == "high"
    finally:
        torch.set_float32_matmul_precision(previous)


def test_validation_precision_defaults_to_training_precision() -> None:
    """Validation follows the training precision unless set on its own."""
    assert RunSection(out_dir=Path("x"), precision="fp32").eval_precision == Precision.FP32
    run = RunSection(out_dir=Path("x"), val_precision="fp16")
    assert (run.precision, run.eval_precision) == (Precision.BF16, Precision.FP16)


def test_fp16_training_is_rejected() -> None:
    """fp16 training would need loss scaling, so the config refuses it."""
    with raises(ValidationError):
        RunSection(out_dir=Path("x"), precision="fp16")
