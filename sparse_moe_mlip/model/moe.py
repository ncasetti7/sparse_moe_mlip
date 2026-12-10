"""Per-atom feed-forward mixture of experts with element or loss-free routing."""

from enum import StrEnum

import torch
import torch.distributed as dist
from torch import Tensor, nn

from sparse_moe_mlip.model.dispatch import expert_ffn

HALOGENS = (9, 17, 35, 53, 85)
P_BLOCK = (2, 5, 10, 14, 15, 16, 18, 32, 33, 34, 36, 51, 52, 54, 86)
TRANSITION = (*range(21, 31), *range(39, 49), *range(57, 81), *range(89, 100))
OTHER_METALS = (3, 4, 11, 12, 13, 19, 20, 31, 37, 38, 49, 50, 55, 56, 81, 82, 83, 84, 87, 88)
# H, C, O, N, then halogens, other p-block nonmetals and metalloids (with noble gases),
# transition metals with lanthanides and actinides, and alkali, alkaline-earth, and other metals.
ELEMENT_GROUPS = ((1,), (6,), (8,), (7,), HALOGENS, P_BLOCK, TRANSITION, OTHER_METALS)
# Step size of the loss-free balancing bias.
BIAS_RATE = 1e-3


class Routing(StrEnum):
    """Ways to choose an expert for each atom."""

    ELEMENT = "element"
    LOSS_FREE = "loss_free"


def element_to_expert(num_elements: int, num_experts: int) -> Tensor:
    """Build the fixed element-to-expert lookup table.

    H, C, O, and N get their own experts and every other element is grouped by its place in the
    periodic table (`ELEMENT_GROUPS`). Group `g` uses expert `g % num_experts`, so with more
    experts than groups the extra experts are unused. Atomic number 0 (the charge, spin, and
    register tokens) uses expert 0.

    Args:
        num_elements: size of the atomic-number vocabulary
        num_experts: number of experts

    Returns:
        Expert index for each atomic number, shape (num_elements,)

    Examples:
        >>> table = element_to_expert(100, 8)
        >>> [table[z].item() for z in (1, 6, 8, 7, 17, 16, 26, 11)]
        [0, 1, 2, 3, 4, 5, 6, 7]
    """
    table = torch.zeros(num_elements, dtype=torch.long)
    for g, members in enumerate(ELEMENT_GROUPS):
        for z in members:
            if z < num_elements:
                table[z] = g % num_experts
    return table


class ExpertFFN(nn.Module):
    """SwiGLU feed-forward layer split into experts, each atom evaluated by exactly one.

    With one expert this is an ordinary dense feed-forward layer. Element routing looks each
    atom's expert up by atomic number. Loss-free routing follows DeepSeek-V3's auxiliary-loss-free
    router (Wang et al., arXiv 2408.15664): a linear gate gives per-expert sigmoid affinities, a
    balancing bias is added before choosing the top expert, and the expert's output is multiplied
    by its unbiased affinity so the gate receives gradient. The bias is updated once per optimizer
    step from the expert loads summed over every micro-batch and GPU, and frozen at inference.
    """

    z2e: Tensor
    ebias: Tensor

    def __init__(
        self,
        d: int,
        d_ff: int,
        num_experts: int,
        *,
        routing: Routing = Routing.ELEMENT,
        num_elements: int = 100,
    ) -> None:
        """Initialize expert weights and the router.

        Args:
            d: model width
            d_ff: hidden width of each expert
            num_experts: number of experts
            routing: expert assignment scheme
            num_elements: size of the atomic-number vocabulary
        """
        super().__init__()
        self.num_experts = num_experts
        self.routing = Routing(routing)
        self.W1 = nn.Parameter(torch.randn(num_experts, d, 2 * d_ff) * d**-0.5)
        self.W2 = nn.Parameter(torch.randn(num_experts, d_ff, d) * d_ff**-0.5)
        self.b1 = nn.Parameter(torch.zeros(num_experts, 2 * d_ff))
        self.b2 = nn.Parameter(torch.zeros(num_experts, d))
        self.register_buffer("z2e", element_to_expert(num_elements, num_experts))
        # Tokens per expert since the last bias update; a plain tensor rather than a buffer so
        # data-parallel buffer broadcasting does not overwrite each GPU's count with GPU 0's.
        self.load_count: Tensor | None = None
        if self.balanced:
            self.gate = nn.Linear(d, num_experts)
            self.register_buffer("ebias", torch.zeros(num_experts))

    @property
    def balanced(self) -> bool:
        """Whether the layer has a learned router whose bias the trainer updates every step."""
        return self.routing == Routing.LOSS_FREE and self.num_experts > 1

    def assign(self, x: Tensor, z: Tensor) -> tuple[Tensor, Tensor | None]:
        """Choose an expert for each token.

        Args:
            x: token activations, shape (tokens, d)
            z: atomic number of each token, shape (tokens,)

        Returns:
            Expert index per token and, for loss-free routing, the affinity of the chosen expert
            (otherwise None)
        """
        if not self.balanced:
            return self.z2e[z], None
        affinity = torch.sigmoid(self.gate(x).float())
        chosen = (affinity + self.ebias).argmax(dim=-1)
        if self.training:
            self._count(chosen)
        return chosen, affinity.gather(1, chosen[:, None])

    @torch.no_grad()
    def _count(self, chosen: Tensor) -> None:
        counts = torch.bincount(chosen, minlength=self.num_experts).float()
        if self.load_count is None or self.load_count.device != counts.device:
            self.load_count = torch.zeros_like(counts)
        self.load_count += counts

    @torch.no_grad()
    def pending_load(self) -> Tensor:
        """Tokens routed to each expert since the last bias update (zeros if none)."""
        if self.load_count is None:
            return self.ebias.new_zeros(self.num_experts)
        return self.load_count

    @torch.no_grad()
    def update_bias(self, load: Tensor | None = None) -> None:
        """Move each balancing bias one step toward equal loads, then reset the count.

        b_k += rate * sign(mean load - load_k), DeepSeek-V3's rule. `load` is the token count per
        expert over the whole optimizer step (summed over GPUs by the caller); by default this
        layer's own count, all-reduced when running distributed.

        Args:
            load: tokens per expert for this step
        """
        if load is None:
            load = self.pending_load().clone()
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(load)
        if load.sum() > 0:
            self.ebias += BIAS_RATE * torch.sign(load.mean() - load)
        if self.load_count is not None:
            self.load_count.zero_()

    def forward(self, x: Tensor, z: Tensor) -> Tensor:  # ty: ignore[invalid-mutable-override]
        """Apply each token's routed expert.

        Args:
            x: token activations, shape (tokens, d)
            z: atomic number of each token, shape (tokens,)

        Returns:
            Expert outputs, shape (tokens, d)
        """
        chosen, affinity = self.assign(x, z)
        out = expert_ffn(x, chosen, w1=self.W1, w2=self.W2, b1=self.b1, b2=self.b2)
        return out if affinity is None else out * affinity.to(out.dtype)
