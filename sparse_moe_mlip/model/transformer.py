"""Graph-free transformer MLIP with a per-atom mixture-of-experts feed-forward layer."""

from dataclasses import asdict, dataclass
from enum import StrEnum

import torch
from torch import Tensor, nn
from torch.nn.functional import scaled_dot_product_attention, silu

from sparse_moe_mlip.model.moe import ExpertFFN, Routing

MAX_ABS_CHARGE = 10
# OMol25 spin multiplicities reach 11 (ten unpaired electrons).
MAX_SPIN = 11
NUM_ELEMENTS = 100
# Charge and spin tokens, then learned register tokens, ahead of the atoms in every sequence.
REGISTERS = 7
GLOBAL_TOKENS = 2 + REGISTERS
# Hidden width of the energy and force heads as a multiple of the model width.
HEAD_MULT = 4
NORM_EPS = 1e-6
INIT_STD = 0.02
EXPERT_PARAMS = ("W1", "b1", "W2", "b2")


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Architecture hyperparameters.

    Attributes:
        d: model width
        heads: attention heads
        layers: transformer blocks
        experts: experts per feed-forward layer (1 is dense)
        ffn_mult: hidden width of each expert as a multiple of `d`
        routing: expert assignment scheme
    """

    d: int = 1024
    heads: int = 8
    layers: int = 12
    experts: int = 1
    ffn_mult: int = 4
    routing: Routing = Routing.ELEMENT

    def to_dict(self) -> dict[str, int | str]:
        """Return a serializable copy of the configuration.

        Returns:
            Field values with enums converted to strings
        """
        return {k: str(v) if isinstance(v, StrEnum) else v for k, v in asdict(self).items()}


def _full_precision(x: Tensor) -> Tensor:
    return x.float() if x.dtype in {torch.bfloat16, torch.float16} else x


def _norm(width: int) -> nn.RMSNorm:
    return nn.RMSNorm(width, eps=NORM_EPS)


class GatedMLP(nn.Module):
    """SwiGLU output head: a gated hidden layer, then a linear readout."""

    def __init__(self, d: int, out: int, hidden: int) -> None:
        """Initialize the gated hidden layer and the readout.

        Args:
            d: input width
            out: output width
            hidden: hidden width
        """
        super().__init__()
        self.hidden = nn.Linear(d, 2 * hidden)
        self.readout = nn.Linear(hidden, out)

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
    """Pre-norm LLaMA 2 transformer block: all-token attention, then the feed-forward layer.

    Queries and keys are RMS-normalized per head, which bounds the attention logits as the
    weights grow. Atoms go to their routed expert; the charge, spin, and register tokens pass
    through the same layer as atoms with atomic number 0.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        """Initialize attention and feed-forward sublayers.

        Args:
            cfg: architecture hyperparameters
        """
        super().__init__()
        self.heads = cfg.heads
        head_dim = cfg.d // cfg.heads
        self.n1 = _norm(cfg.d)
        self.n2 = _norm(cfg.d)
        self.qkv = nn.Linear(cfg.d, 3 * cfg.d)
        self.o = nn.Linear(cfg.d, cfg.d)
        self.qn = _norm(head_dim)
        self.kn = _norm(head_dim)
        self.ffn = ExpertFFN(
            cfg.d, cfg.ffn_mult * cfg.d, cfg.experts, routing=cfg.routing, num_elements=NUM_ELEMENTS
        )

    def forward(  # ty: ignore[invalid-mutable-override]
        self, x: Tensor, mask: Tensor, key_mask: Tensor, z: Tensor
    ) -> Tensor:
        """Update token features; the feed-forward layer runs on real tokens only.

        Args:
            x: token features, global tokens first, shape (batch, tokens, d)
            mask: True for real tokens, shape (batch, tokens)
            key_mask: True where a token may attend, shape (batch, 1, tokens, tokens)
            z: atomic numbers (0 for global tokens and padding), shape (batch, tokens)

        Returns:
            Updated token features (padding rows receive no feed-forward update)
        """
        b, n, d = x.shape
        q, k, v = (
            self.qkv(self.n1(x))
            .reshape(b, n, 3, self.heads, d // self.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        attn = scaled_dot_product_attention(self.qn(q), self.kn(k), v, attn_mask=key_mask)
        x = x + self.o(attn.transpose(1, 2).reshape(b, n, d))
        h = self.n2(x)
        update = torch.zeros_like(h)
        real = mask.reshape(-1)
        flat = update.reshape(b * n, d)
        flat[real] = self.ffn(h.reshape(b * n, d)[real], z.reshape(-1)[real]).to(flat.dtype)
        return x + update


class AtomTransformer(nn.Module):
    """Graph-free transformer MLIP: each atom is a token, attention spans the whole molecule.

    Follows the graph-free transformer of Kreiman et al. (arXiv 2510.02259) and their released
    code. An atom's token concatenates a learned vector shared by all atoms, a linear map of its
    molecule-centered Cartesian coordinates, and an element embedding, each a third of the width.
    Molecular charge and spin multiplicity enter as two tokens, each a learned embedding per value
    plus a linear map of the raw value, followed by learned register tokens; every atom can attend
    to them. The blocks use the LLaMA 2 design (RMSNorm, SwiGLU feed-forward layers), and gated
    energy and force heads read the final features after two RMSNorms. Energy is a sum of per-atom
    energies and forces come from a direct head; rotational symmetry is not built in and is
    learned from randomly rotated training structures.

    The coordinate and charge/spin maps, the heads, and the energy sum run in fp32 even under bf16
    autocast: bf16 keeps 8 significant bits, so rounding coordinates of 8-16 Å would move atoms by
    up to 0.03 Å.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        """Initialize embeddings, blocks, and output heads.

        Args:
            cfg: architecture hyperparameters
        """
        super().__init__()
        self.cfg = cfg
        third = cfg.d // 3
        self.atom_token = nn.Parameter(torch.randn(third))
        self.embed = nn.Embedding(NUM_ELEMENTS, third, padding_idx=0)
        self.coord = nn.Linear(3, cfg.d - 2 * third, bias=False)
        self.charge_embed = nn.Embedding(2 * MAX_ABS_CHARGE + 1, cfg.d)
        self.spin_embed = nn.Embedding(MAX_SPIN + 1, cfg.d)
        self.charge_value = nn.Linear(1, cfg.d, bias=False)
        self.spin_value = nn.Linear(1, cfg.d, bias=False)
        self.register_tokens = nn.Parameter(torch.randn(REGISTERS, cfg.d))
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        # Final norm, then the norm feeding both heads, as in Kreiman et al.'s released code.
        self.readout = nn.Sequential(_norm(cfg.d), _norm(cfg.d))
        hidden = HEAD_MULT * cfg.d
        self.energy_head = GatedMLP(cfg.d, 1, hidden)
        # A one-element Sequential so parameter names match the released checkpoints.
        self.force_head = nn.Sequential(GatedMLP(cfg.d, 3, hidden))
        self._init_weights()

    def _init_weights(self) -> None:
        """Draw weights and learned tokens from N(0, 0.02²) and zero biases (Hugging Face LLaMA)."""
        for module in self.modules():
            if isinstance(module, nn.Linear | nn.Embedding):
                nn.init.normal_(module.weight, std=INIT_STD)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
            if isinstance(module, nn.Embedding) and module.padding_idx is not None:
                nn.init.zeros_(module.weight[module.padding_idx])
            if isinstance(module, ExpertFFN):
                nn.init.normal_(module.W1, std=INIT_STD)
                nn.init.normal_(module.W2, std=INIT_STD)
        nn.init.normal_(self.atom_token, std=INIT_STD)
        nn.init.normal_(self.register_tokens, std=INIT_STD)

    def _features(
        self, z: Tensor, pos: Tensor, mask: Tensor, charge: Tensor | None, spin: Tensor | None
    ) -> Tensor:
        m = mask[..., None].to(pos.dtype)
        center = (pos * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp(min=1)
        with torch.autocast(pos.device.type, enabled=False):
            coord = self.coord(_full_precision((pos - center) * m))
        atom = self.atom_token.expand(*z.shape, -1)
        x = torch.cat([atom, coord, self.embed(z)], dim=-1)
        x = torch.cat([self._global_tokens(x, charge, spin), x], dim=1)
        mask = torch.cat([mask.new_ones(mask.shape[0], GLOBAL_TOKENS), mask], dim=1)
        z = torch.cat([z.new_zeros(z.shape[0], GLOBAL_TOKENS), z], dim=1)
        key_mask = mask[:, None, None, :].expand(-1, 1, mask.shape[1], -1)
        for blk in self.blocks:
            x = blk(x, mask, key_mask, z)
        return x[:, GLOBAL_TOKENS:]

    def _global_tokens(self, x: Tensor, charge: Tensor | None, spin: Tensor | None) -> Tensor:
        """Build the charge and spin tokens, then the registers.

        Missing charge and spin mean a neutral singlet.
        """
        b = x.shape[0]
        dtype = _full_precision(x).dtype
        q = x.new_zeros(b, dtype=dtype) if charge is None else charge.to(dtype)
        s = x.new_ones(b, dtype=dtype) if spin is None else spin.to(dtype)
        with torch.autocast(x.device.type, enabled=False):
            qi = (q.clamp(-MAX_ABS_CHARGE, MAX_ABS_CHARGE) + MAX_ABS_CHARGE).long()
            si = s.clamp(0, MAX_SPIN).long()
            tokens = [
                self.charge_embed(qi) + self.charge_value(q[:, None]),
                self.spin_embed(si) + self.spin_value(s[:, None]),
                *self.register_tokens.expand(b, -1, -1).unbind(1),
            ]
        return torch.stack(tokens, dim=1).to(x.dtype)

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
            Energies, shape (batch,), and forces with padding zeroed, shape (batch, atoms, 3)
        """
        x = self._features(z, pos, mask, charge, spin)
        with torch.autocast(x.device.type, enabled=False):
            x = _full_precision(x)
            m = mask[..., None].to(x.dtype)
            # Each head applies the readout norms itself; sharing one application would give the
            # same predictions but sum the gradients in a different order than the paper's runs.
            forces = self.force_head(self.readout(x)) * m
            energy = (self.energy_head(self.readout(x)) * m).sum((1, 2))
        return energy, forces

    def parameter_counts(self) -> tuple[int, int]:
        """Count total parameters and parameters used per atom.

        Returns:
            Total and active parameter counts

        Examples:
            >>> model = AtomTransformer(ModelConfig(d=48, heads=2, layers=1, experts=4))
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
