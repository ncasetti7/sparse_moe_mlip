"""Per-atom feed-forward mixture of experts with element or loss-free routing."""

from enum import StrEnum

import torch
from torch import Tensor, nn
from torch.nn.functional import softmax

from sparse_moe_mlip.model.dispatch import Backend, expert_ffn

# Most common OMol25 elements, assigned to experts round-robin; all others use expert 0.
COMMON_ELEMENTS = (1, 6, 7, 8, 9, 16, 15, 17, 5, 35)


class Routing(StrEnum):
    """Ways to choose an expert for each atom."""

    ELEMENT = "element"
    LOSS_FREE = "loss_free"


def element_to_expert(num_elements: int, num_experts: int) -> Tensor:
    """Build the fixed element-to-expert lookup table.

    Args:
        num_elements: size of the atomic-number vocabulary
        num_experts: number of experts

    Returns:
        Expert index for each atomic number, shape (num_elements,)

    Examples:
        >>> table = element_to_expert(10, 4)
        >>> [table[z].item() for z in (1, 6, 7, 8, 9, 2)]
        [0, 1, 2, 3, 0, 0]
    """
    table = torch.zeros(num_elements, dtype=torch.long)
    for rank, z in enumerate(COMMON_ELEMENTS):
        if z < num_elements:
            table[z] = rank % num_experts
    return table


class ExpertFFN(nn.Module):
    """Feed-forward layer split into experts, each atom evaluated by exactly one.

    With one expert this is an ordinary dense feed-forward layer. Loss-free routing scores
    experts with a linear gate and adds a balancing bias before choosing the top expert; the
    bias is nudged toward equal loads during training and frozen at inference, and the output
    is scaled by the unbiased gate probability so the gate receives gradient.
    """

    z2e: Tensor
    ebias: Tensor
    load_ema: Tensor

    def __init__(
        self,
        d: int,
        d_ff: int,
        num_experts: int,
        *,
        routing: Routing = Routing.ELEMENT,
        num_elements: int = 100,
        bias_rate: float = 1e-3,
        load_decay: float = 0.98,
        backend: Backend = Backend.AUTO,
    ) -> None:
        """Initialize expert weights and the router.

        Args:
            d: model width
            d_ff: hidden width of each expert
            num_experts: number of experts
            routing: expert assignment scheme
            num_elements: size of the atomic-number vocabulary
            bias_rate: step size of the loss-free balancing bias
            load_decay: decay of the running expert-load average
            backend: expert evaluation backend
        """
        super().__init__()
        self.num_experts = num_experts
        self.routing = Routing(routing)
        self.bias_rate = bias_rate
        self.load_decay = load_decay
        self.backend = Backend(backend)
        self.W1 = nn.Parameter(torch.randn(num_experts, d, d_ff) * d**-0.5)
        self.b1 = nn.Parameter(torch.zeros(num_experts, d_ff))
        self.W2 = nn.Parameter(torch.randn(num_experts, d_ff, d) * d_ff**-0.5)
        self.b2 = nn.Parameter(torch.zeros(num_experts, d))
        self.register_buffer("z2e", element_to_expert(num_elements, num_experts))
        if self.routing == Routing.LOSS_FREE:
            self.gate = nn.Linear(d, num_experts)
            self.register_buffer("ebias", torch.zeros(num_experts))
            self.register_buffer("load_ema", torch.full((num_experts,), 1 / num_experts))

    def assign(self, x: Tensor, z: Tensor) -> tuple[Tensor, Tensor | None]:
        """Choose an expert for each token.

        Args:
            x: token activations, shape (tokens, d)
            z: atomic number of each token, shape (tokens,)

        Returns:
            Expert index per token and, for loss-free routing, the gate probability of the
            chosen expert (otherwise None)
        """
        if self.routing == Routing.ELEMENT or self.num_experts == 1:
            return self.z2e[z], None
        scores = self.gate(x)
        chosen = (scores + self.ebias).argmax(dim=-1)
        if self.training:
            self._update_bias(chosen)
        prob = softmax(scores.float(), dim=-1).gather(1, chosen[:, None])
        return chosen, prob

    @torch.no_grad()
    def _update_bias(self, chosen: Tensor) -> None:
        frac = torch.bincount(chosen, minlength=self.num_experts).float() / chosen.numel()
        self.load_ema.mul_(self.load_decay).add_((1 - self.load_decay) * frac)
        self.ebias += self.bias_rate * torch.sign(1 / self.num_experts - self.load_ema)
        self.ebias -= self.ebias.mean()

    def forward(self, x: Tensor, z: Tensor) -> Tensor:  # ty: ignore[invalid-mutable-override]
        """Apply each token's routed expert.

        Args:
            x: token activations, shape (tokens, d)
            z: atomic number of each token, shape (tokens,)

        Returns:
            Expert outputs, shape (tokens, d)
        """
        chosen, prob = self.assign(x, z)
        out = expert_ffn(
            x, chosen, w1=self.W1, b1=self.b1, w2=self.W2, b2=self.b2, backend=self.backend
        )
        return out if prob is None else out * prob.to(out.dtype)
