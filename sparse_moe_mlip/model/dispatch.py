"""Expert dispatch: evaluate only the routed feed-forward expert for each token."""

import torch
from torch import Tensor
from torch.nn.functional import silu


def expert_ffn(
    x: Tensor, assign: Tensor, *, w1: Tensor, w2: Tensor, b1: Tensor, b2: Tensor
) -> Tensor:
    """Apply each token's assigned SwiGLU expert.

    Tokens are sorted by expert and each expert runs one matrix multiply on its contiguous rows.
    This matched or beat PyTorch's grouped matrix multiply on H100 (training and inference) and
    is the only fast option on ROCm. Weights and tokens are split once and the outputs joined
    once, so the backward pass assembles each full gradient a single time; indexing one expert or
    one row range at a time would build a full-size zero gradient per expert.

    Args:
        x: token activations, shape (tokens, d)
        assign: expert index for each token, shape (tokens,)
        w1: first-layer weights holding the gate and value halves, shape (experts, d, 2 * d_ff)
        w2: second-layer weights, shape (experts, d_ff, d)
        b1: first-layer biases, shape (experts, 2 * d_ff)
        b2: second-layer biases, shape (experts, d)

    Returns:
        Expert outputs in the original token order, shape (tokens, d)

    Examples:
        >>> w1, w2 = torch.ones(2, 1, 2), torch.ones(2, 1, 1)
        >>> b1, b2 = torch.zeros(2, 2), torch.tensor([[0.0], [10.0]])
        >>> out = expert_ffn(torch.ones(2, 1), torch.tensor([1, 0]), w1=w1, b1=b1, w2=w2, b2=b2)
        >>> [round(v, 3) for v in out.flatten().tolist()]
        [10.731, 0.731]
    """
    order = assign.argsort()
    counts = torch.bincount(assign, minlength=w1.shape[0]).tolist()
    w1s, w2s, b1s, b2s = w1.unbind(0), w2.unbind(0), b1.unbind(0), b2.unbind(0)
    outs = []
    for k, xk in enumerate(x[order].split(counts)):
        if not counts[k]:
            continue
        gate, value = (xk @ w1s[k] + b1s[k]).chunk(2, dim=-1)
        outs.append((silu(gate) * value) @ w2s[k] + b2s[k])
    return torch.cat(outs)[order.argsort()]
