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
    is the only fast option on ROCm. Weights and tokens are split once and the outputs joined
    once, so the backward pass assembles each full gradient a single time; indexing one expert or
    one row range at a time would build a full-size zero gradient per expert.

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
    counts = torch.bincount(assign, minlength=w1.shape[0]).tolist()
    w1s, w2s = w1.unbind(0), w2.unbind(0)
    b1s = b1.unbind(0) if b1 is not None else None
    b2s = b2.unbind(0) if b2 is not None else None
    outs = []
    for k, xk in enumerate(x[order].split(counts)):
        if not counts[k]:
            continue
        h = xk @ w1s[k]
        if b1s is not None:
            h = h + b1s[k]
        if gated:
            gate, value = h.chunk(2, dim=-1)
            h = silu(gate) * value
        else:
            h = silu(h)
        y = h @ w2s[k]
        outs.append(y if b2s is None else y + b2s[k])
    return torch.cat(outs)[order.argsort()]
