"""Numerical precision of the network's matrix multiplications."""

from collections.abc import Generator
from contextlib import contextmanager
from enum import StrEnum

import torch

_MATMUL = {"tf32": "high", "fp32": "highest"}


class Precision(StrEnum):
    """Precision of the matrix multiplications inside the transformer blocks.

    `bf16` runs the blocks under autocast (training and the validation passes during training);
    the coordinate and charge/spin maps, the normalizations, the residual stream, and the output
    heads stay fp32. `tf32` disables autocast and lets float32 matrix multiplications use TF32
    (inference timing and molecular dynamics). `fp32` disables both (final evaluation): the
    predicted forces are sensitive to rounding in the early blocks, so bf16 inflates the force
    error.
    """

    BF16 = "bf16"
    TF32 = "tf32"
    FP32 = "fp32"


@contextmanager
def precision_context(precision: Precision, device_type: str) -> Generator[None]:
    """Run the enclosed forward passes at `precision`.

    Args:
        precision: precision of the matrix multiplications
        device_type: torch device type, e.g. `cuda`

    Yields:
        None

    Examples:
        >>> with precision_context(Precision.FP32, "cpu"):
        ...     torch.get_float32_matmul_precision()
        'highest'
    """
    if precision == Precision.BF16:
        with torch.autocast(device_type, dtype=torch.bfloat16):
            yield
        return
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(_MATMUL[precision])
    try:
        with torch.autocast(device_type, enabled=False):
            yield
    finally:
        torch.set_float32_matmul_precision(previous)
