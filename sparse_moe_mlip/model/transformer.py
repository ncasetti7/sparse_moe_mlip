"""Graph-free transformer MLIP with a per-atom mixture-of-experts feed-forward layer."""

from contextlib import nullcontext
from dataclasses import asdict, dataclass
from enum import StrEnum

import torch
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention, silu

from sparse_moe_mlip.model.moe import ElementGroups, ExpertFFN, Routing

MAX_ABS_CHARGE = 10
# OMol25 spin multiplicities reach 11 (ten unpaired electrons).
MAX_SPIN = 11
GLOBAL_TOKENS = 2
EXPERT_PARAMS = ("W1", "b1", "W2", "b2")


class BlockStyle(StrEnum):
    """Transformer block and output-head design.

    `CLASSIC` is the original model: LayerNorm, biased projections, SiLU experts, and a linear
    energy head. `LLAMA` follows the LLaMA 2 backbone used by Kreiman et al. (arXiv
    2510.02259): RMSNorm, bias-free projections, SwiGLU experts with the same parameter count,
    and gated-MLP energy and force heads.
    """

    CLASSIC = "classic"
    LLAMA = "llama"


class ChargeSpin(StrEnum):
    """How molecular charge and spin multiplicity enter the model.

    `EMBED` adds a learned embedding per charge and per multiplicity to every atom. `TOKENS`
    adds two tokens to the sequence whose embeddings shift linearly with charge and
    multiplicity, the continuous encoding Kreiman et al. found stabilized training.
    """

    NONE = "none"
    EMBED = "embed"
    TOKENS = "tokens"


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Architecture hyperparameters.

    Attributes:
        d: model width
        heads: attention heads
        layers: transformer blocks
        experts: experts per feed-forward layer (1 is dense)
        ffn_mult: expert hidden width as a multiple of `d`
        routing: expert assignment scheme
        element_groups: element-to-expert table for element routing
        num_elements: size of the atomic-number vocabulary
        charge_spin: how molecular charge and spin multiplicity enter the model
        block: transformer block and output-head design
        direct_forces: predict forces with a head instead of differentiating the energy
    """

    d: int = 512
    heads: int = 8
    layers: int = 6
    experts: int = 8
    ffn_mult: int = 4
    routing: Routing = Routing.ELEMENT
    element_groups: ElementGroups = ElementGroups.CHEMISTRY
    num_elements: int = 100
    charge_spin: ChargeSpin = ChargeSpin.TOKENS
    block: BlockStyle = BlockStyle.LLAMA
    direct_forces: bool = True

    def to_dict(self) -> dict[str, int | str | bool]:
        """Return a serializable copy of the configuration.

        Returns:
            Field values with enums converted to strings
        """
        return {k: str(v) if isinstance(v, StrEnum) else v for k, v in asdict(self).items()}


def _full_precision(x: Tensor) -> Tensor:
    return x.float() if x.dtype in {torch.bfloat16, torch.float16} else x


def _norm(block: BlockStyle, d: int) -> nn.Module:
    return nn.LayerNorm(d) if block == BlockStyle.CLASSIC else nn.RMSNorm(d)


class GatedMLP(nn.Module):
    """SwiGLU output head: a gated hidden layer as wide as the input, then a linear readout."""

    def __init__(self, d: int, out: int) -> None:
        """Initialize the gated hidden layer and the readout.

        Args:
            d: input width, also the hidden width
            out: output width
        """
        super().__init__()
        self.hidden = nn.Linear(d, 2 * d, bias=False)
        self.readout = nn.Linear(d, out)

    def forward(self, x: Tensor) -> Tensor:  # ty: ignore[invalid-mutable-override]
        """Apply the head.

        Args:
            x: features, shape (..., d)

        Returns:
            Outputs, shape (..., out)
        """
        gate, value = self.hidden(x).chunk(2, dim=-1)
        return self.readout(silu(gate) * value)


class Block(nn.Module):
    """Pre-norm transformer block: all-token attention, then the feed-forward layers.

    Atoms go to their routed expert. With charge and spin tokens, those two tokens share a
    dense feed-forward layer of their own, hidden width `d`, so no atom expert serves them.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        """Initialize attention and feed-forward sublayers.

        Args:
            cfg: architecture hyperparameters
        """
        super().__init__()
        self.heads = cfg.heads
        bias = cfg.block == BlockStyle.CLASSIC
        self.n1 = _norm(cfg.block, cfg.d)
        self.n2 = _norm(cfg.block, cfg.d)
        self.qkv = nn.Linear(cfg.d, 3 * cfg.d, bias=bias)
        self.o = nn.Linear(cfg.d, cfg.d, bias=bias)
        self.ffn = ExpertFFN(
            cfg.d,
            cfg.ffn_mult * cfg.d,
            cfg.experts,
            routing=cfg.routing,
            element_groups=cfg.element_groups,
            num_elements=cfg.num_elements,
            gated=cfg.block == BlockStyle.LLAMA,
        )
        self.globals = GLOBAL_TOKENS if cfg.charge_spin == ChargeSpin.TOKENS else 0
        self.global_ffn = (
            ExpertFFN(cfg.d, cfg.d, 1, gated=cfg.block == BlockStyle.LLAMA)
            if self.globals
            else None
        )

    def forward(  # ty: ignore[invalid-mutable-override]
        self, x: Tensor, mask: Tensor, key_mask: Tensor, z: Tensor
    ) -> Tensor:
        """Update token features; feed-forward layers run on real tokens only.

        Args:
            x: token features, global tokens first, shape (batch, atoms, d)
            mask: True for real tokens, shape (batch, atoms)
            key_mask: attention mask over keys, shape (batch, 1, atoms, atoms)
            z: atomic numbers (0 for global tokens and padding), shape (batch, atoms)

        Returns:
            Updated atom features (padding rows receive no feed-forward update)
        """
        b, n, d = x.shape
        q, k, v = (
            self.qkv(self.n1(x))
            .reshape(b, n, 3, self.heads, d // self.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        attn = scaled_dot_product_attention(q, k, v, attn_mask=key_mask)
        x = x + self.o(attn.transpose(1, 2).reshape(b, n, d))
        h = self.n2(x)
        update = torch.zeros_like(h)
        if self.global_ffn is not None:
            g = h[:, : self.globals].reshape(-1, d)
            update[:, : self.globals] = self.global_ffn(g, z.new_zeros(g.shape[0])).reshape(
                b, self.globals, d
            )
        atoms = mask.clone()
        atoms[:, : self.globals] = False
        real = atoms.reshape(-1)
        flat = update.reshape(b * n, d)
        flat[real] = self.ffn(h.reshape(b * n, d)[real], z.reshape(-1)[real]).to(flat.dtype)
        return x + update


class AtomTransformer(nn.Module):
    """Graph-free transformer MLIP: each atom is a token, attention spans the whole molecule.

    Atom tokens are an element embedding plus a learned map of molecule-centered Cartesian
    coordinates. Charge and spin either add embeddings to every atom or enter as two global
    tokens that every atom can attend to, with a dense feed-forward layer of their own.
    Rotational symmetry is not built in. Energy is a sum of per-atom energies; forces come from
    a direct head or from the negative energy gradient.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        """Initialize embeddings, blocks, and output heads.

        Args:
            cfg: architecture hyperparameters
        """
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.num_elements, cfg.d, padding_idx=0)
        self.coord = nn.Sequential(nn.Linear(3, cfg.d), nn.SiLU(), nn.Linear(cfg.d, cfg.d))
        match cfg.charge_spin:
            case ChargeSpin.EMBED:
                self.charge_embed = nn.Embedding(2 * MAX_ABS_CHARGE + 1, cfg.d)
                self.spin_embed = nn.Embedding(MAX_SPIN + 1, cfg.d)
                nn.init.zeros_(self.charge_embed.weight)
                nn.init.zeros_(self.spin_embed.weight)
            case ChargeSpin.TOKENS:
                self.charge_token = nn.Parameter(torch.randn(cfg.d))
                self.spin_token = nn.Parameter(torch.randn(cfg.d))
                self.charge_value = nn.Linear(1, cfg.d, bias=False)
                self.spin_value = nn.Linear(1, cfg.d, bias=False)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.enorm = _norm(cfg.block, cfg.d)
        if cfg.block == BlockStyle.CLASSIC:
            self.energy_head: nn.Module = nn.Linear(cfg.d, 1)
            force_layers = [nn.Linear(cfg.d, cfg.d), nn.SiLU(), nn.Linear(cfg.d, 3)]
        else:
            self.energy_head = GatedMLP(cfg.d, 1)
            force_layers = [GatedMLP(cfg.d, 3)]
        if cfg.direct_forces:
            self.force_head = nn.Sequential(_norm(cfg.block, cfg.d), *force_layers)

    def _features(
        self, z: Tensor, pos: Tensor, mask: Tensor, charge: Tensor | None, spin: Tensor | None
    ) -> Tensor:
        m = mask[..., None].to(pos.dtype)
        center = (pos * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp(min=1)
        x = self.embed(z) + self.coord((pos - center) * m)
        tokens = self.cfg.charge_spin == ChargeSpin.TOKENS
        if self.cfg.charge_spin == ChargeSpin.EMBED and charge is not None and spin is not None:
            q = (charge.clamp(-MAX_ABS_CHARGE, MAX_ABS_CHARGE) + MAX_ABS_CHARGE).long()
            x = (
                x
                + (self.charge_embed(q) + self.spin_embed(spin.clamp(0, MAX_SPIN).long()))[:, None]
            )
        if tokens:
            x = torch.cat([self._global_tokens(x, charge, spin), x], dim=1)
            mask = torch.cat([mask.new_ones(mask.shape[0], GLOBAL_TOKENS), mask], dim=1)
            z = torch.cat([z.new_zeros(z.shape[0], GLOBAL_TOKENS), z], dim=1)
        key_mask = mask[:, None, None, :].expand(-1, 1, mask.shape[1], -1)
        for blk in self.blocks:
            x = blk(x, mask, key_mask, z)
        return x[:, GLOBAL_TOKENS:] if tokens else x

    def _global_tokens(self, x: Tensor, charge: Tensor | None, spin: Tensor | None) -> Tensor:
        """Build the charge and spin tokens; missing values mean a neutral singlet.

        Charge is scaled by `MAX_ABS_CHARGE` and multiplicity minus one by `MAX_SPIN - 1`, so
        the extreme OMol25 states sit at magnitude 1.
        """
        b = x.shape[0]
        q = x.new_zeros(b) if charge is None else charge.to(x.dtype)
        s = x.new_ones(b) if spin is None else spin.to(x.dtype)
        q_tok = self.charge_token + self.charge_value((q / MAX_ABS_CHARGE)[:, None])
        s_tok = self.spin_token + self.spin_value(((s - 1) / (MAX_SPIN - 1))[:, None])
        return torch.stack([q_tok, s_tok], dim=1).to(x.dtype)

    def _energy(self, x: Tensor, mask: Tensor) -> Tensor:
        with torch.autocast(x.device.type, enabled=False):
            x = _full_precision(x)
            return (self.energy_head(self.enorm(x)) * mask[..., None].to(x.dtype)).sum((1, 2))

    def forward(  # ty: ignore[invalid-mutable-override]
        self,
        z: Tensor,
        pos: Tensor,
        mask: Tensor,
        charge: Tensor | None = None,
        spin: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Predict energies and forces for a padded batch of molecules.

        Args:
            z: atomic numbers, 0 for padding, shape (batch, atoms)
            pos: Cartesian coordinates in Å, shape (batch, atoms, 3)
            mask: True for real atoms, shape (batch, atoms)
            charge: total charge per molecule, shape (batch,)
            spin: spin multiplicity per molecule, shape (batch,)

        Returns:
            Energies, shape (batch,), and forces with padding zeroed, shape (batch, atoms, 3).
            The output heads and the energy sum run in fp32 even under bf16 autocast, and
            conservative forces are computed with gradients enabled even under `torch.no_grad`
        """
        if self.cfg.direct_forces:
            x = self._features(z, pos, mask, charge, spin)
            with torch.autocast(x.device.type, enabled=False):
                x_full = _full_precision(x)
                forces = self.force_head(x_full) * mask[..., None].to(x_full.dtype)
            return self._energy(x, mask), forces
        # Training differentiates the forces, and only the math attention kernel has a double
        # backward.
        attention = sdpa_kernel(SDPBackend.MATH) if self.training else nullcontext()
        with torch.enable_grad(), attention:
            if not pos.requires_grad:
                pos = pos.detach().requires_grad_(True)
            x = self._features(z, pos, mask, charge, spin)
            energy = self._energy(x, mask)
            (grad,) = torch.autograd.grad(energy.sum(), pos, create_graph=self.training)
        return energy, -grad * mask[..., None]

    def parameter_counts(self) -> tuple[int, int]:
        """Count total parameters and parameters used per atom.

        Returns:
            Total and active parameter counts

        Examples:
            >>> model = AtomTransformer(ModelConfig(d=16, heads=2, layers=1, experts=4))
            >>> total, active = model.parameter_counts()
            >>> total > active
            True
        """
        total = sum(p.numel() for p in self.parameters())
        expert = sum(
            p.numel()
            for n, p in self.named_parameters()
            if n.split(".")[-2:-1] == ["ffn"] and n.split(".")[-1] in EXPERT_PARAMS
        )
        return total, total - expert + expert // self.cfg.experts
