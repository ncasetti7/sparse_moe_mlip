"""Graph-free transformer MLIP with a per-atom mixture-of-experts feed-forward layer."""

from contextlib import nullcontext
from dataclasses import asdict, dataclass
from enum import StrEnum

import torch
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention

from sparse_moe_mlip.model.moe import ElementGroups, ExpertFFN, Routing

MAX_ABS_CHARGE = 10
# OMol25 spin multiplicities reach 11 (ten unpaired electrons).
MAX_SPIN = 11
EXPERT_PARAMS = ("W1", "b1", "W2", "b2")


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
        charge_spin: add molecular charge and spin embeddings to every atom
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
    charge_spin: bool = True
    direct_forces: bool = True

    def to_dict(self) -> dict[str, int | str | bool]:
        """Return a serializable copy of the configuration.

        Returns:
            Field values with enums converted to strings
        """
        return {k: str(v) if isinstance(v, StrEnum) else v for k, v in asdict(self).items()}


def _full_precision(x: Tensor) -> Tensor:
    return x.float() if x.dtype in {torch.bfloat16, torch.float16} else x


class Block(nn.Module):
    """Pre-norm transformer block: all-atom attention, then the expert feed-forward layer."""

    def __init__(self, cfg: ModelConfig) -> None:
        """Initialize attention and feed-forward sublayers.

        Args:
            cfg: architecture hyperparameters
        """
        super().__init__()
        self.heads = cfg.heads
        self.n1 = nn.LayerNorm(cfg.d)
        self.n2 = nn.LayerNorm(cfg.d)
        self.qkv = nn.Linear(cfg.d, 3 * cfg.d)
        self.o = nn.Linear(cfg.d, cfg.d)
        self.ffn = ExpertFFN(
            cfg.d,
            cfg.ffn_mult * cfg.d,
            cfg.experts,
            routing=cfg.routing,
            element_groups=cfg.element_groups,
            num_elements=cfg.num_elements,
        )

    def forward(  # ty: ignore[invalid-mutable-override]
        self, x: Tensor, mask: Tensor, key_mask: Tensor, z: Tensor
    ) -> Tensor:
        """Update atom features; the feed-forward layer runs on real atoms only.

        Args:
            x: atom features, shape (batch, atoms, d)
            mask: True for real atoms, shape (batch, atoms)
            key_mask: attention mask over keys, shape (batch, 1, atoms, atoms)
            z: atomic numbers, shape (batch, atoms)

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
        real = mask.reshape(-1)
        h = self.n2(x).reshape(b * n, d)[real]
        update = torch.zeros(b * n, d, dtype=h.dtype, device=h.device)
        update[real] = self.ffn(h, z.reshape(-1)[real])
        return x + update.reshape(b, n, d)


class AtomTransformer(nn.Module):
    """Graph-free transformer MLIP: each atom is a token, attention spans the whole molecule.

    Atom tokens are an element embedding plus a learned map of molecule-centered Cartesian
    coordinates, optionally plus charge and spin embeddings shared by all atoms of a molecule.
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
        if cfg.charge_spin:
            self.charge_embed = nn.Embedding(2 * MAX_ABS_CHARGE + 1, cfg.d)
            self.spin_embed = nn.Embedding(MAX_SPIN + 1, cfg.d)
            nn.init.zeros_(self.charge_embed.weight)
            nn.init.zeros_(self.spin_embed.weight)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.enorm = nn.LayerNorm(cfg.d)
        self.energy_head = nn.Linear(cfg.d, 1)
        if cfg.direct_forces:
            self.force_head = nn.Sequential(
                nn.LayerNorm(cfg.d), nn.Linear(cfg.d, cfg.d), nn.SiLU(), nn.Linear(cfg.d, 3)
            )

    def _features(
        self, z: Tensor, pos: Tensor, mask: Tensor, charge: Tensor | None, spin: Tensor | None
    ) -> Tensor:
        m = mask[..., None].to(pos.dtype)
        center = (pos * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp(min=1)
        x = self.embed(z) + self.coord((pos - center) * m)
        if self.cfg.charge_spin and charge is not None and spin is not None:
            q = (charge.clamp(-MAX_ABS_CHARGE, MAX_ABS_CHARGE) + MAX_ABS_CHARGE).long()
            x = (
                x
                + (self.charge_embed(q) + self.spin_embed(spin.clamp(0, MAX_SPIN).long()))[:, None]
            )
        key_mask = mask[:, None, None, :].expand(-1, 1, mask.shape[1], -1)
        for blk in self.blocks:
            x = blk(x, mask, key_mask, z)
        return x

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
            p.numel() for n, p in self.named_parameters() if n.split(".")[-1] in EXPERT_PARAMS
        )
        return total, total - expert + expert // self.cfg.experts
