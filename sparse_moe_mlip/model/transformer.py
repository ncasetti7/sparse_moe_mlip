"""Graph-free transformer MLIP with a per-atom mixture-of-experts feed-forward layer."""

from contextlib import nullcontext
from dataclasses import asdict, dataclass
from enum import StrEnum

import torch
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import pad, scaled_dot_product_attention, silu

from sparse_moe_mlip.model.moe import ElementGroups, ExpertFFN, Gate, Routing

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


class Embedding(StrEnum):
    """How an atom's element and coordinates combine into its token.

    `SUM` adds an element embedding to an MLP of the coordinates. `CONCAT` follows Kreiman et
    al.'s released code: a learned atom-token slice, a linear map of the coordinates, and an
    element embedding, each a third of the width, side by side.
    """

    SUM = "sum"
    CONCAT = "concat"


class Init(StrEnum):
    """Weight initialization.

    `DEFAULT` keeps PyTorch's per-layer defaults. `NORMAL` draws weights and learned tokens from a
    normal distribution with standard deviation 0.02 and zeroes biases, the Hugging Face LLaMA
    initialization Kreiman et al. use. A unit-scale atom token would otherwise make up most of
    every atom's input and dwarf the element embedding.
    """

    DEFAULT = "default"
    NORMAL = "normal"


class ChargeSpin(StrEnum):
    """How molecular charge and spin multiplicity enter the model.

    `EMBED` adds a learned embedding per charge and per multiplicity to every atom. `TOKENS`
    adds two tokens to the sequence whose embeddings shift linearly with charge and
    multiplicity, the continuous encoding Kreiman et al.'s paper describes. `DISCRETE` adds two
    tokens, each a learned embedding per value plus a linear map of the raw value, as their
    released code does.
    """

    NONE = "none"
    EMBED = "embed"
    TOKENS = "tokens"
    DISCRETE = "discrete"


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
        gate: loss-free router construction (see `Gate`)
        balance_band: loss-free balancing tolerance; expert loads within [mean / band, band * mean]
            are left alone (1 balances every expert toward the mean load)
        num_elements: size of the atomic-number vocabulary
        charge_spin: how molecular charge and spin multiplicity enter the model
        block: transformer block and output-head design
        direct_forces: predict forces with a head instead of differentiating the energy
        ffn_matched: shrink SwiGLU experts to the SiLU parameter count (llama block)
        head_mult: hidden width of the gated output heads as a multiple of `d` (llama block)
        bias: biases in attention, experts, and head hidden layers (llama block)
        embedding: how element and coordinates form an atom token
        registers: extra learned tokens every atom can attend to
        init: weight initialization
        norm_fp32: compute RMSNorm in float32 under bf16 autocast, as Hugging Face's LLaMA does
        norm_eps: RMSNorm epsilon (None is PyTorch's default, the dtype's machine epsilon)
        shared_ffn: global tokens use the main feed-forward layer, as atoms with atomic number 0
        readout_norm: a final RMSNorm and a pre-readout RMSNorm feed both output heads, in place
            of a norm per head, as in Kreiman et al.'s released code
        qk_norm: RMSNorm each attention head's queries and keys, which bounds the attention logits
            as the weights grow
    """

    d: int = 512
    heads: int = 8
    layers: int = 6
    experts: int = 8
    ffn_mult: int = 4
    routing: Routing = Routing.ELEMENT
    element_groups: ElementGroups = ElementGroups.CHEMISTRY
    gate: Gate = Gate.SIGMOID
    balance_band: float = 1.0
    num_elements: int = 100
    charge_spin: ChargeSpin = ChargeSpin.TOKENS
    block: BlockStyle = BlockStyle.LLAMA
    direct_forces: bool = True
    ffn_matched: bool = True
    head_mult: int = 1
    bias: bool = False
    embedding: Embedding = Embedding.SUM
    registers: int = 0
    init: Init = Init.DEFAULT
    norm_fp32: bool = False
    norm_eps: float | None = None
    shared_ffn: bool = False
    readout_norm: bool = False
    qk_norm: bool = False

    @property
    def globals(self) -> int:
        """Tokens ahead of the atoms: charge and spin tokens, then registers."""
        tokens = self.charge_spin in {ChargeSpin.TOKENS, ChargeSpin.DISCRETE}
        return (GLOBAL_TOKENS if tokens else 0) + self.registers

    def to_dict(self) -> dict[str, int | str | bool]:
        """Return a serializable copy of the configuration.

        Returns:
            Field values with enums converted to strings
        """
        return {k: str(v) if isinstance(v, StrEnum) else v for k, v in asdict(self).items()}


def _full_precision(x: Tensor) -> Tensor:
    return x.float() if x.dtype in {torch.bfloat16, torch.float16} else x


class WindowError(ValueError):
    """Attention window with a non-positive radius or a taper outside (0, radius)."""


@dataclass(frozen=True, slots=True)
class AttentionWindow:
    """Distance window on atom-to-atom attention, for running trained models on large systems.

    Each atom attends only to atoms within `radius`. Over the last `taper` before the radius a
    cosine weight scales attention smoothly to zero, so energies and forces stay continuous as
    atoms cross the edge. Charge, spin, and register tokens still attend to and are attended by
    every atom.

    Attributes:
        radius: distance in Å beyond which atoms do not attend to each other
        taper: width in Å of the cosine taper that ends at `radius`
    """

    radius: float
    taper: float = 1

    def __post_init__(self) -> None:
        """Check that the taper fits inside the radius.

        Raises:
            WindowError: if `radius` is not positive or `taper` is not in (0, radius)
        """
        if not 0 < self.taper < self.radius:
            raise WindowError(f"need 0 < taper < radius, got {self.taper} and {self.radius}")

    def bias(self, pos: Tensor, mask: Tensor) -> Tensor:
        """Additive attention bias between atoms: the log of each pair's taper weight.

        Args:
            pos: Cartesian coordinates in Å, shape (batch, atoms, 3)
            mask: True for real atoms, shape (batch, atoms)

        Returns:
            Bias in fp32, shape (batch, atoms, atoms): 0 within `radius - taper`, -inf beyond
            `radius`, and 0 for any pair with a padding atom

        Examples:
            >>> pos = torch.tensor([[[0.0, 0, 0], [3.5, 0, 0], [9.0, 0, 0]]])
            >>> AttentionWindow(4, 1).bias(pos, torch.ones(1, 3, dtype=torch.bool))[0, 0]
            tensor([ 0.0000, -0.6931,    -inf])
        """
        pos = _full_precision(pos)
        d2 = (pos[:, :, None] - pos[:, None]).square().sum(-1)
        inner = self.radius - self.taper
        edge = d2 > inner**2
        # The square root's gradient is undefined at zero distance, so take it only on the taper.
        d = torch.where(edge, d2, torch.ones_like(d2)).sqrt()
        t = ((d - inner) / self.taper).clamp(0, 1)
        w = 0.5 * (1 + torch.cos(torch.pi * t))
        tiny = torch.finfo(w.dtype).tiny
        log_w = torch.where(w > 0, w.clamp(min=tiny).log(), -torch.inf)
        pair = mask[:, :, None] & mask[:, None] & edge
        return torch.where(pair, log_w, torch.zeros_like(log_w))


class FullPrecisionRMSNorm(nn.RMSNorm):
    """RMSNorm computed in float32 whatever the input precision, returned in the input's dtype."""

    def forward(self, x: Tensor) -> Tensor:
        """Normalize `x` in float32.

        Returns:
            Normalized `x` in its own dtype
        """
        with torch.autocast(x.device.type, enabled=False):
            return super().forward(x.float()).to(x.dtype)


def _norm(cfg: ModelConfig, width: int | None = None) -> nn.Module:
    width = width or cfg.d
    if cfg.block == BlockStyle.CLASSIC:
        return nn.LayerNorm(width)
    rms = FullPrecisionRMSNorm if cfg.norm_fp32 else nn.RMSNorm
    return rms(width, eps=cfg.norm_eps)


class GatedMLP(nn.Module):
    """SwiGLU output head: a gated hidden layer, then a linear readout."""

    def __init__(self, d: int, out: int, hidden: int | None = None, bias: bool = False) -> None:
        """Initialize the gated hidden layer and the readout.

        Args:
            d: input width
            out: output width
            hidden: hidden width (default `d`)
            bias: bias in the hidden layer
        """
        super().__init__()
        hidden = hidden or d
        self.hidden = nn.Linear(d, 2 * hidden, bias=bias)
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
    """Pre-norm transformer block: all-token attention, then the feed-forward layers.

    Atoms go to their routed expert. Global tokens (charge, spin, registers) share a dense
    feed-forward layer of their own, hidden width `d`, so no atom expert serves them, unless
    `shared_ffn` sends them through the main layer as atomic number 0.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        """Initialize attention and feed-forward sublayers.

        Args:
            cfg: architecture hyperparameters
        """
        super().__init__()
        self.heads = cfg.heads
        llama = cfg.block == BlockStyle.LLAMA
        bias = not llama or cfg.bias
        self.n1 = _norm(cfg)
        self.n2 = _norm(cfg)
        self.qkv = nn.Linear(cfg.d, 3 * cfg.d, bias=bias)
        self.o = nn.Linear(cfg.d, cfg.d, bias=bias)
        self.qn = _norm(cfg, cfg.d // cfg.heads) if cfg.qk_norm else None
        self.kn = _norm(cfg, cfg.d // cfg.heads) if cfg.qk_norm else None
        self.ffn = ExpertFFN(
            cfg.d,
            cfg.ffn_mult * cfg.d,
            cfg.experts,
            routing=cfg.routing,
            element_groups=cfg.element_groups,
            num_elements=cfg.num_elements,
            gated=llama,
            gate=cfg.gate,
            balance_band=cfg.balance_band,
            matched=cfg.ffn_matched,
            bias=bias,
        )
        self.globals = cfg.globals
        self.shared = cfg.shared_ffn
        self.global_ffn = (
            ExpertFFN(cfg.d, cfg.d, 1, gated=llama, bias=bias)
            if self.globals and not self.shared
            else None
        )

    def forward(  # ty: ignore[invalid-mutable-override]
        self, x: Tensor, mask: Tensor, key_mask: Tensor, z: Tensor
    ) -> Tensor:
        """Update token features; feed-forward layers run on real tokens only.

        Args:
            x: token features, global tokens first, shape (batch, tokens, d)
            mask: True for real tokens, shape (batch, atoms)
            key_mask: attention mask, shape (batch, 1, atoms, atoms): boolean (True attends) or an
                additive float bias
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
        if self.qn is not None and self.kn is not None:
            q, k = self.qn(q), self.kn(k)
        if key_mask.is_floating_point():
            key_mask = key_mask.to(q.dtype)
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
        if not self.shared:
            atoms[:, : self.globals] = False
        real = atoms.reshape(-1)
        flat = update.reshape(b * n, d)
        flat[real] = self.ffn(h.reshape(b * n, d)[real], z.reshape(-1)[real]).to(flat.dtype)
        return x + update


class AtomTransformer(nn.Module):
    """Graph-free transformer MLIP: each atom is a token, attention spans the whole molecule.

    Atom tokens combine an element embedding with a learned map of molecule-centered Cartesian
    coordinates. Charge and spin either add embeddings to every atom or enter as two global
    tokens that every atom can attend to; learned register tokens can join them, and global
    tokens have a dense feed-forward layer of their own.
    Rotational symmetry is not built in. Energy is a sum of per-atom energies; forces come from
    a direct head or from the negative energy gradient.
    The coordinate map runs in fp32 even under bf16 autocast: bf16 keeps 8 significant bits, so
    rounding coordinates of 8-16 Å moves atoms by up to 0.03 Å, enough to set a floor on the
    force error (88 meV/Å for the d1024 ceiling, 61 meV/Å with an fp32 map and the same weights).
    Setting `window` to an `AttentionWindow` limits atom-to-atom attention to nearby atoms; it
    is an inference option, unset in training.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        """Initialize embeddings, blocks, and output heads.

        Args:
            cfg: architecture hyperparameters
        """
        super().__init__()
        self.cfg = cfg
        self.window: AttentionWindow | None = None
        if cfg.embedding == Embedding.CONCAT:
            third = cfg.d // 3
            self.atom_token = nn.Parameter(torch.randn(third))
            self.embed = nn.Embedding(cfg.num_elements, third, padding_idx=0)
            self.coord: nn.Module = nn.Linear(3, cfg.d - 2 * third, bias=False)
        else:
            self.embed = nn.Embedding(cfg.num_elements, cfg.d, padding_idx=0)
            self.coord = nn.Sequential(nn.Linear(3, cfg.d), nn.SiLU(), nn.Linear(cfg.d, cfg.d))
        match cfg.charge_spin:
            case ChargeSpin.EMBED:
                self.charge_embed = nn.Embedding(2 * MAX_ABS_CHARGE + 1, cfg.d)
                self.spin_embed = nn.Embedding(MAX_SPIN + 1, cfg.d)
                nn.init.zeros_(self.charge_embed.weight)
                nn.init.zeros_(self.spin_embed.weight)
            case ChargeSpin.DISCRETE:
                self.charge_embed = nn.Embedding(2 * MAX_ABS_CHARGE + 1, cfg.d)
                self.spin_embed = nn.Embedding(MAX_SPIN + 1, cfg.d)
                self.charge_value = nn.Linear(1, cfg.d, bias=False)
                self.spin_value = nn.Linear(1, cfg.d, bias=False)
            case ChargeSpin.TOKENS:
                self.charge_token = nn.Parameter(torch.randn(cfg.d))
                self.spin_token = nn.Parameter(torch.randn(cfg.d))
                self.charge_value = nn.Linear(1, cfg.d, bias=False)
                self.spin_value = nn.Linear(1, cfg.d, bias=False)
        if cfg.registers:
            self.register_tokens = nn.Parameter(torch.randn(cfg.registers, cfg.d))
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.readout = nn.Sequential(_norm(cfg), _norm(cfg)) if cfg.readout_norm else None
        if self.readout is None:
            self.enorm = _norm(cfg)
        force_layers: list[nn.Module]
        if cfg.block == BlockStyle.CLASSIC:
            self.energy_head: nn.Module = nn.Linear(cfg.d, 1)
            force_layers: list[nn.Module] = [
                nn.Linear(cfg.d, cfg.d),
                nn.SiLU(),
                nn.Linear(cfg.d, 3),
            ]
        else:
            hidden = cfg.head_mult * cfg.d
            self.energy_head = GatedMLP(cfg.d, 1, hidden, cfg.bias)
            force_layers = [GatedMLP(cfg.d, 3, hidden, cfg.bias)]
        if cfg.direct_forces:
            if self.readout is None:
                force_layers.insert(0, _norm(cfg))
            self.force_head = nn.Sequential(*force_layers)
        if cfg.init == Init.NORMAL:
            self._init_normal()

    def _init_normal(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear | nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
            if isinstance(module, nn.Embedding) and module.padding_idx is not None:
                nn.init.zeros_(module.weight[module.padding_idx])
            if isinstance(module, ExpertFFN):
                nn.init.normal_(module.W1, std=0.02)
                nn.init.normal_(module.W2, std=0.02)
        for name in ("atom_token", "charge_token", "spin_token", "register_tokens"):
            if hasattr(self, name):
                nn.init.normal_(getattr(self, name), std=0.02)

    def _features(
        self, z: Tensor, pos: Tensor, mask: Tensor, charge: Tensor | None, spin: Tensor | None
    ) -> Tensor:
        window = None if self.window is None else self.window.bias(pos, mask)
        m = mask[..., None].to(pos.dtype)
        center = (pos * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp(min=1)
        with torch.autocast(pos.device.type, enabled=False):
            coord = self.coord(_full_precision((pos - center) * m))
        if self.cfg.embedding == Embedding.CONCAT:
            atom = self.atom_token.expand(*z.shape, -1)
            x = torch.cat([atom, coord, self.embed(z)], dim=-1)
        else:
            x = self.embed(z) + coord
        g = self.cfg.globals
        if self.cfg.charge_spin == ChargeSpin.EMBED and charge is not None and spin is not None:
            q = (charge.clamp(-MAX_ABS_CHARGE, MAX_ABS_CHARGE) + MAX_ABS_CHARGE).long()
            x = (
                x
                + (self.charge_embed(q) + self.spin_embed(spin.clamp(0, MAX_SPIN).long()))[:, None]
            )
        if g:
            x = torch.cat([self._global_tokens(x, charge, spin), x], dim=1)
            mask = torch.cat([mask.new_ones(mask.shape[0], g), mask], dim=1)
            z = torch.cat([z.new_zeros(z.shape[0], g), z], dim=1)
        key_mask = mask[:, None, None, :].expand(-1, 1, mask.shape[1], -1)
        if window is not None:
            key_mask = pad(window, (g, 0, g, 0)).masked_fill(~key_mask[:, 0], -torch.inf)[:, None]
        for blk in self.blocks:
            x = blk(x, mask, key_mask, z)
        return x[:, g:]

    def _global_tokens(self, x: Tensor, charge: Tensor | None, spin: Tensor | None) -> Tensor:
        """Build the charge and spin tokens, then any registers.

        Missing charge and spin mean a neutral singlet.

        For `TOKENS`, charge is scaled by `MAX_ABS_CHARGE` and multiplicity minus one by
        `MAX_SPIN - 1`, so the extreme OMol25 states sit at magnitude 1; `DISCRETE` feeds the raw
        values to its linear maps. The maps run in fp32 even under bf16 autocast.
        """
        b = x.shape[0]
        tokens = []
        dtype = _full_precision(x).dtype
        q = x.new_zeros(b, dtype=dtype) if charge is None else charge.to(dtype)
        s = x.new_ones(b, dtype=dtype) if spin is None else spin.to(dtype)
        with torch.autocast(x.device.type, enabled=False):
            if self.cfg.charge_spin == ChargeSpin.DISCRETE:
                qi = (q.clamp(-MAX_ABS_CHARGE, MAX_ABS_CHARGE) + MAX_ABS_CHARGE).long()
                si = s.clamp(0, MAX_SPIN).long()
                tokens += [
                    self.charge_embed(qi) + self.charge_value(q[:, None]),
                    self.spin_embed(si) + self.spin_value(s[:, None]),
                ]
            if self.cfg.charge_spin == ChargeSpin.TOKENS:
                tokens += [
                    self.charge_token + self.charge_value((q / MAX_ABS_CHARGE)[:, None]),
                    self.spin_token + self.spin_value(((s - 1) / (MAX_SPIN - 1))[:, None]),
                ]
        if self.cfg.registers:
            tokens += list(self.register_tokens.expand(b, -1, -1).unbind(1))
        return torch.stack(tokens, dim=1).to(x.dtype)

    def _energy(self, x: Tensor, mask: Tensor) -> Tensor:
        with torch.autocast(x.device.type, enabled=False):
            x = _full_precision(x)
            h = self.enorm(x) if self.readout is None else self.readout(x)
            return (self.energy_head(h) * mask[..., None].to(x.dtype)).sum((1, 2))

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
                h = x_full if self.readout is None else self.readout(x_full)
                forces = self.force_head(h) * mask[..., None].to(x_full.dtype)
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
