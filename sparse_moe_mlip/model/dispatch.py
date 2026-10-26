"""Expert dispatch: evaluate only the routed feed-forward expert for each token."""

from enum import StrEnum

import torch
from torch import Tensor
from torch.nn.functional import silu


class Backend(StrEnum):
    """Ways to evaluate experts on their routed tokens."""

    AUTO = "auto"
    GROUPED = "grouped"
    LOOP = "loop"


def grouped_supported(x: Tensor) -> bool:
    """Report whether grouped matrix multiply should be used for `x`.

    Only NVIDIA Hopper inference in bf16 benefits. With gradients enabled the per-expert loop is
    faster (PyTorch 2.14 on H100), and ROCm builds fall back to one matrix multiply per expert
    with a host synchronization, which is no better than `Backend.LOOP`.

    Args:
        x: token activations

    Returns:
        Whether `Backend.GROUPED` should be used

    Examples:
        >>> grouped_supported(torch.zeros(2, 3))
        False
    """
    return (
        x.is_cuda
        and not torch.is_grad_enabled()
        and torch.version.hip is None
        and hasattr(torch, "_grouped_mm")
        and x.dtype == torch.bfloat16
        and torch.cuda.get_device_capability(x.device)[0] == 9
    )


def resolve_backend(backend: Backend, x: Tensor) -> Backend:
    """Replace `Backend.AUTO` with the fastest backend available for `x`.

    Args:
        backend: requested backend
        x: token activations

    Returns:
        Concrete backend

    Examples:
        >>> resolve_backend(Backend.AUTO, torch.zeros(2, 3))
        <Backend.LOOP: 'loop'>
    """
    if backend == Backend.AUTO:
        return Backend.GROUPED if grouped_supported(x) else Backend.LOOP
    return backend


def expert_ffn(
    x: Tensor,
    assign: Tensor,
    *,
    w1: Tensor,
    b1: Tensor,
    w2: Tensor,
    b2: Tensor,
    backend: Backend = Backend.AUTO,
) -> Tensor:
    """Apply each token's assigned two-layer SiLU expert.

    Args:
        x: token activations, shape (tokens, d)
        assign: expert index for each token, shape (tokens,)
        w1: first-layer weights, shape (experts, d, d_ff)
        b1: first-layer biases, shape (experts, d_ff)
        w2: second-layer weights, shape (experts, d_ff, d)
        b2: second-layer biases, shape (experts, d)
        backend: how to evaluate the experts

    Returns:
        Expert outputs in the original token order, shape (tokens, d)

    Raises:
        ValueError: backend is not recognized

    Examples:
        >>> w1, w2 = torch.ones(2, 1, 1), torch.ones(2, 1, 1)
        >>> b1, b2 = torch.zeros(2, 1), torch.tensor([[0.0], [10.0]])
        >>> out = expert_ffn(torch.ones(2, 1), torch.tensor([1, 0]), w1=w1, b1=b1, w2=w2, b2=b2)
        >>> [round(v, 3) for v in out.flatten().tolist()]
        [10.731, 0.731]
    """
    num_experts = w1.shape[0]
    order = assign.argsort()
    counts = torch.bincount(assign, minlength=num_experts)
    xs = x[order]
    match resolve_backend(backend, x):
        case Backend.GROUPED:
            offs = counts.cumsum(0).to(torch.int32)
            group = torch.repeat_interleave(
                torch.arange(num_experts, device=x.device), counts, output_size=x.shape[0]
            )
            hidden = silu(torch._grouped_mm(xs, w1.to(xs.dtype), offs=offs) + b1[group])
            ys = torch._grouped_mm(hidden.to(xs.dtype), w2.to(xs.dtype), offs=offs) + b2[group]
        case Backend.LOOP:
            ys = xs.new_empty(x.shape[0], w2.shape[2])
            start = 0
            for k, n in enumerate(counts.tolist()):
                if n:
                    rows = slice(start, start + n)
                    ys[rows] = silu(xs[rows] @ w1[k] + b1[k]) @ w2[k] + b2[k]
                start += n
        case _:
            raise ValueError(f"Unknown backend: {backend}")
    out = torch.empty_like(ys)
    out[order] = ys
    return out
