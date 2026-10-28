"""Expert dispatch: evaluate only the routed feed-forward expert for each token."""

import torch
from torch import Tensor
from torch.nn.functional import silu


def expert_ffn(
    x: Tensor,
    assign: Tensor,
    *,
    w1: Tensor,
    w2: Tensor,
    b1: Tensor | None = None,
    b2: Tensor | None = None,
    gated: bool = False,
) -> Tensor:
    """Apply each token's assigned two-layer expert, SiLU or SwiGLU.

    Tokens are sorted by expert and each expert runs one matrix multiply on its contiguous rows.
    This matched or beat PyTorch's grouped matrix multiply on H100 (training and inference) and
    is the only fast option on ROCm.

    Args:
        x: token activations, shape (tokens, d)
        assign: expert index for each token, shape (tokens,)
        w1: first-layer weights, shape (experts, d, d_ff), or (experts, d, 2 * d_ff) when gated
        w2: second-layer weights, shape (experts, d_ff, d)
        b1: first-layer biases, shape (experts, d_ff), if any
        b2: second-layer biases, shape (experts, d), if any
        gated: SwiGLU, whose first layer holds the gate and value halves, instead of SiLU

    Returns:
        Expert outputs in the original token order, shape (tokens, d)

    Examples:
        >>> w1, w2 = torch.ones(2, 1, 1), torch.ones(2, 1, 1)
        >>> b1, b2 = torch.zeros(2, 1), torch.tensor([[0.0], [10.0]])
        >>> out = expert_ffn(torch.ones(2, 1), torch.tensor([1, 0]), w1=w1, b1=b1, w2=w2, b2=b2)
        >>> [round(v, 3) for v in out.flatten().tolist()]
        [10.731, 0.731]
        >>> w1 = torch.ones(1, 1, 2)
        >>> out = expert_ffn(torch.ones(1, 1), torch.tensor([0]), w1=w1, w2=w2[:1], gated=True)
        >>> round(out.item(), 3)
        0.731
    """
    order = assign.argsort()
    counts = torch.bincount(assign, minlength=w1.shape[0])
    xs = x[order]
    ys = xs.new_empty(x.shape[0], w2.shape[2])
    start = 0
    for k, n in enumerate(counts.tolist()):
        if n:
            rows = slice(start, start + n)
            h = xs[rows] @ w1[k]
            if b1 is not None:
                h = h + b1[k]
            if gated:
                gate, value = h.chunk(2, dim=-1)
                h = silu(gate) * value
            else:
                h = silu(h)
            y = h @ w2[k]
            ys[rows] = y if b2 is None else y + b2[k]
        start += n
    out = torch.empty_like(ys)
    out[order] = ys
    return out
