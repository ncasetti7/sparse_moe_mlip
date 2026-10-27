"""Expert dispatch: evaluate only the routed feed-forward expert for each token."""

import torch
from torch import Tensor
from torch.nn.functional import silu


def expert_ffn(
    x: Tensor,
    assign: Tensor,
    *,
    w1: Tensor,
    b1: Tensor,
    w2: Tensor,
    b2: Tensor,
) -> Tensor:
    """Apply each token's assigned two-layer SiLU expert.

    Tokens are sorted by expert and each expert runs one matrix multiply on its contiguous rows.
    This matched or beat PyTorch's grouped matrix multiply on H100 (training and inference) and
    is the only fast option on ROCm.

    Args:
        x: token activations, shape (tokens, d)
        assign: expert index for each token, shape (tokens,)
        w1: first-layer weights, shape (experts, d, d_ff)
        b1: first-layer biases, shape (experts, d_ff)
        w2: second-layer weights, shape (experts, d_ff, d)
        b2: second-layer biases, shape (experts, d)

    Returns:
        Expert outputs in the original token order, shape (tokens, d)

    Examples:
        >>> w1, w2 = torch.ones(2, 1, 1), torch.ones(2, 1, 1)
        >>> b1, b2 = torch.zeros(2, 1), torch.tensor([[0.0], [10.0]])
        >>> out = expert_ffn(torch.ones(2, 1), torch.tensor([1, 0]), w1=w1, b1=b1, w2=w2, b2=b2)
        >>> [round(v, 3) for v in out.flatten().tolist()]
        [10.731, 0.731]
    """
    order = assign.argsort()
    counts = torch.bincount(assign, minlength=w1.shape[0])
    xs = x[order]
    ys = xs.new_empty(x.shape[0], w2.shape[2])
    start = 0
    for k, n in enumerate(counts.tolist()):
        if n:
            rows = slice(start, start + n)
            ys[rows] = silu(xs[rows] @ w1[k] + b1[k]) @ w2[k] + b2[k]
        start += n
    out = torch.empty_like(ys)
    out[order] = ys
    return out
