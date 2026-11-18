"""Numerical precision of the network's matrix multiplications."""

from collections.abc import Generator
from contextlib import contextmanager
from enum import StrEnum

import torch


class Precision(StrEnum):
    """Precision of the matrix multiplications inside the transformer blocks.

    `bf16` and `fp16` run the blocks under autocast; the coordinate and charge/spin maps, the
    normalizations, the residual stream, and the output heads stay fp32 either way. bf16 keeps
    8 significant bits and fp16 11, and the predicted forces are sensitive to rounding in the
    early blocks: a d1024 model's force error on OMol25 is 19% higher under bf16 than in fp32 and
    1% higher under fp16. `fp32` disables autocast; `precision_context` also disables TF32.
    """

    BF16 = "bf16"
    FP16 = "fp16"
    FP32 = "fp32"

    @property
    def dtype(self) -> torch.dtype:
        """Floating-point type of the matrix multiplications.

        Examples:
            >>> Precision("fp16").dtype
            torch.float16
        """
        match self:
            case Precision.BF16:
                return torch.bfloat16
            case Precision.FP16:
                return torch.float16
            case _:
                return torch.float32


@contextmanager
def precision_context(precision: Precision, device_type: str) -> Generator[None]:
    """Run the enclosed forward passes at `precision`.

    For `fp32`, autocast is disabled and float32 matrix multiplications use full precision
    (no TF32) until the context exits.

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
    if precision != Precision.FP32:
        with torch.autocast(device_type, dtype=precision.dtype):
            yield
        return
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        with torch.autocast(device_type, enabled=False):
            yield
    finally:
        torch.set_float32_matmul_precision(previous)
