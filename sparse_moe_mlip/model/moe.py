"""Per-atom feed-forward mixture of experts with element or loss-free routing."""

from enum import StrEnum

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn.functional import softmax

from sparse_moe_mlip.model.dispatch import expert_ffn

# Ten most common OMol25 elements, assigned to experts round-robin; all others use expert 0.
COMMON_ELEMENTS = (1, 6, 7, 8, 9, 16, 15, 17, 5, 35)

HALOGENS = (9, 17, 35, 53, 85)
P_BLOCK = (2, 5, 10, 14, 15, 16, 18, 32, 33, 34, 36, 51, 52, 54, 86)
TRANSITION = (*range(21, 31), *range(39, 49), *range(57, 81), *range(89, 100))
OTHER_METALS = (3, 4, 11, 12, 13, 19, 20, 31, 37, 38, 49, 50, 55, 56, 81, 82, 83, 84, 87, 88)
# H, C, O, N, then halogens, other p-block nonmetals and metalloids (with noble gases),
# transition metals with lanthanides and actinides, and alkali, alkaline-earth, and other metals.
CHEMISTRY_GROUPS = ((1,), (6,), (8,), (7,), HALOGENS, P_BLOCK, TRANSITION, OTHER_METALS)


class Routing(StrEnum):
    """Ways to choose an expert for each atom."""

    ELEMENT = "element"
    LOSS_FREE = "loss_free"


class Gate(StrEnum):
    """Loss-free router construction.

    `SIGMOID` follows DeepSeek-V3's auxiliary-loss-free router (Wang et al., arXiv 2408.15664):
    per-expert sigmoid affinities, a balancing bias added only for the top-1 choice, the chosen
    affinity (unnormalized, so the gate keeps a gradient under top-1) as the output weight, and one
    bias update per optimizer step from the expert loads summed over every micro-batch and GPU.
    The gate weights train with AdamW. `SOFTMAX` is the original construction: softmax weights,
    a bias step every forward pass from a running load average, and the gate on Muon; kept so
    earlier runs can be loaded and compared. `SIGMOID_UNIT` is `SIGMOID` with an output weight of
    exactly one in the forward pass (affinity / affinity.detach()), so the gate chooses the expert
    without rescaling its output but receives the gradient of `SIGMOID` divided by the affinity.
    Upcycling a dense checkpoint needs this: every expert then reproduces the dense output however
    the gate moves.
    """

    SIGMOID = "sigmoid"
    SIGMOID_UNIT = "sigmoid_unit"
    SOFTMAX = "softmax"


class ElementGroups(StrEnum):
    """Element-to-expert tables for element routing."""

    CHEMISTRY = "chemistry"
    FREQUENCY = "frequency"


def element_to_expert(
    num_elements: int, num_experts: int, groups: ElementGroups = ElementGroups.CHEMISTRY
) -> Tensor:
    """Build the fixed element-to-expert lookup table.

    `CHEMISTRY` gives H, C, O, and N their own experts and groups every other element by its
    place in the periodic table (`CHEMISTRY_GROUPS`); group `g` uses expert `g % num_experts`, so
    with more experts than groups the extra experts are unused. `FREQUENCY` assigns the ten most
    common elements round-robin and sends every other element to expert 0.

    Args:
        num_elements: size of the atomic-number vocabulary
        num_experts: number of experts
        groups: which table to build

    Returns:
        Expert index for each atomic number, shape (num_elements,)

    Raises:
        ValueError: groups is not recognized

    Examples:
        >>> table = element_to_expert(100, 8)
        >>> [table[z].item() for z in (1, 6, 8, 7, 17, 16, 26, 11)]
        [0, 1, 2, 3, 4, 5, 6, 7]
        >>> table = element_to_expert(10, 4, ElementGroups.FREQUENCY)
        >>> [table[z].item() for z in (1, 6, 7, 8, 9, 2)]
        [0, 1, 2, 3, 0, 0]
    """
    table = torch.zeros(num_elements, dtype=torch.long)
    match ElementGroups(groups):
        case ElementGroups.CHEMISTRY:
            for g, members in enumerate(CHEMISTRY_GROUPS):
                for z in members:
                    if z < num_elements:
                        table[z] = g % num_experts
        case ElementGroups.FREQUENCY:
            for rank, z in enumerate(COMMON_ELEMENTS):
                if z < num_elements:
                    table[z] = rank % num_experts
        case _:
            raise ValueError(f"Unknown element groups: {groups}")
    return table


def swiglu_hidden(d_ff: int) -> int:
    """Return the SwiGLU hidden width with the parameters of a SiLU layer `d_ff` wide.

    SwiGLU has three weight matrices instead of two, so its hidden width is two thirds of
    `d_ff`, rounded to a multiple of 8 so bf16 matrix multiplies stay aligned.

    Args:
        d_ff: hidden width of the equivalent SiLU layer

    Returns:
        SwiGLU hidden width

    Examples:
        >>> swiglu_hidden(4 * 2048), swiglu_hidden(32)
        (5464, 24)
    """
    return max(1, round(2 * d_ff / 3 / 8)) * 8


class ExpertFFN(nn.Module):
    """Feed-forward layer split into experts, each atom evaluated by exactly one.

    Experts are two-layer SiLU networks, or SwiGLU networks (`gated`) whose hidden width is
    either reduced to keep the SiLU parameter count (`matched`) or the full `d_ff`, as in
    Kreiman et al.'s released code. With one expert this is an ordinary dense feed-forward
    layer. Loss-free routing scores
    experts with a linear gate and adds a balancing bias before choosing the top expert; the
    bias is nudged toward equal loads during training and frozen at inference, and the output
    is scaled by the unbiased gate probability so the gate receives gradient.
    """

    b1: nn.Parameter | None
    b2: nn.Parameter | None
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
        element_groups: ElementGroups = ElementGroups.CHEMISTRY,
        num_elements: int = 100,
        bias_rate: float = 1e-3,
        balance_band: float = 1.0,
        load_decay: float = 0.98,
        gated: bool = False,
        matched: bool = True,
        bias: bool | None = None,
        gate: Gate = Gate.SIGMOID,
    ) -> None:
        """Initialize expert weights and the router.

        Args:
            d: model width
            d_ff: hidden width of each expert
            num_experts: number of experts
            routing: expert assignment scheme
            element_groups: element-to-expert table for element routing
            num_elements: size of the atomic-number vocabulary
            bias_rate: step size of the loss-free balancing bias
            balance_band: loads within [mean / band, band * mean] leave the balancing bias alone
                (1 pushes every expert toward the mean load, DeepSeek-V3's rule)
            load_decay: decay of the running expert-load average
            gated: SwiGLU experts instead of SiLU experts
            matched: shrink the SwiGLU hidden width to the SiLU parameter count
            bias: add biases (default: SiLU experts have them, SwiGLU experts do not)
            gate: loss-free router construction
        """
        super().__init__()
        self.num_experts = num_experts
        self.routing = Routing(routing)
        self.bias_rate = bias_rate
        if balance_band < 1:
            raise ValueError(f"balance_band must be >= 1, got {balance_band}")
        self.balance_band = balance_band
        self.load_decay = load_decay
        self.gated = gated
        if gated and matched:
            d_ff = swiglu_hidden(d_ff)
        width = 2 * d_ff if gated else d_ff
        self.W1 = nn.Parameter(torch.randn(num_experts, d, width) * d**-0.5)
        self.W2 = nn.Parameter(torch.randn(num_experts, d_ff, d) * d_ff**-0.5)
        if (not gated) if bias is None else bias:
            self.b1 = nn.Parameter(torch.zeros(num_experts, width))
            self.b2 = nn.Parameter(torch.zeros(num_experts, d))
        else:
            self.register_parameter("b1", None)
            self.register_parameter("b2", None)
        self.register_buffer("z2e", element_to_expert(num_elements, num_experts, element_groups))
        self.gate_style = Gate(gate)
        # Tokens per expert since the last bias update; a plain tensor rather than a buffer so
        # data-parallel buffer broadcasting does not overwrite each GPU's count with GPU 0's.
        self.load_count: Tensor | None = None
        if self.routing == Routing.LOSS_FREE:
            self.gate = nn.Linear(d, num_experts)
            self.register_buffer("ebias", torch.zeros(num_experts))
            if self.gate_style == Gate.SOFTMAX:
                self.register_buffer("load_ema", torch.full((num_experts,), 1 / num_experts))

    @property
    def balances_per_step(self) -> bool:
        """Whether the trainer must call `update_bias` once per optimizer step."""
        return self.routing == Routing.LOSS_FREE and self.gate_style != Gate.SOFTMAX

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
        if self.gate_style != Gate.SOFTMAX:
            affinity = torch.sigmoid(scores.float())
            chosen = (affinity + self.ebias).argmax(dim=-1)
            if self.training:
                self._count(chosen)
            weight = affinity.gather(1, chosen[:, None])
            if self.gate_style == Gate.SIGMOID_UNIT:
                weight = weight / weight.detach()
            return chosen, weight
        chosen = (scores + self.ebias).argmax(dim=-1)
        if self.training:
            self._update_bias_ema(chosen)
        prob = softmax(scores.float(), dim=-1).gather(1, chosen[:, None])
        return chosen, prob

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
        """Move each balancing bias one step toward the allowed load band, then reset the count.

        An expert above `balance_band` times the mean load has its bias lowered by `bias_rate`, one
        below the mean divided by `balance_band` has it raised, and the rest are left alone. With a
        band of 1 this is b_k += rate * sign(mean load - load_k), DeepSeek-V3's rule. `load` is the
        token count per expert over the whole optimizer step (summed over GPUs by the caller); by
        default this layer's own count, all-reduced when running distributed.

        Args:
            load: tokens per expert for this step
        """
        if load is None:
            load = self.pending_load().clone()
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(load)
        if load.sum() > 0:
            mean = load.mean()
            over = load > self.balance_band * mean
            under = load * self.balance_band < mean
            self.ebias += self.bias_rate * (under.float() - over.float())
        if self.load_count is not None:
            self.load_count.zero_()

    @torch.no_grad()
    def _update_bias_ema(self, chosen: Tensor) -> None:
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
            x, chosen, w1=self.W1, w2=self.W2, b1=self.b1, b2=self.b2, gated=self.gated
        )
        return out if prob is None else out * prob.to(out.dtype)
