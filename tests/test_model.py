"""Tests for the transformer MLIP and its expert layers."""

from dataclasses import replace

import torch
from numpy.testing import assert_allclose
from pytest import mark, raises
from torch import nn

from sparse_moe_mlip.model import (
    AtomTransformer,
    AttentionWindow,
    BlockStyle,
    ChargeSpin,
    Embedding,
    Init,
    ModelConfig,
    Routing,
)
from sparse_moe_mlip.model.dispatch import expert_ffn
from sparse_moe_mlip.model.moe import ExpertFFN, Gate
from sparse_moe_mlip.model.transformer import (
    Block,
    FullPrecisionRMSNorm,
    GatedMLP,
    WindowError,
)

TINY = ModelConfig(d=16, heads=2, layers=2, experts=4, ffn_mult=2)
EMBED = replace(TINY, charge_spin=ChargeSpin.EMBED)
KREIMAN = replace(
    TINY,
    ffn_matched=False,
    head_mult=4,
    bias=True,
    embedding=Embedding.CONCAT,
    registers=8,
    init=Init.NORMAL,
)
VARIANTS = [
    TINY,
    EMBED,
    KREIMAN,
    replace(TINY, block=BlockStyle.CLASSIC, charge_spin=ChargeSpin.EMBED),
    replace(TINY, charge_spin=ChargeSpin.NONE),
]
WATER_Z = torch.tensor([[8, 1, 1, 0]])
WATER_POS = torch.tensor([[[0.0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0], [0, 0, 0]]])
WATER_MASK = WATER_Z > 0


def _per_token_reference(x: torch.Tensor, assign: torch.Tensor, layer: ExpertFFN) -> torch.Tensor:
    assert layer.b1 is not None
    assert layer.b2 is not None
    rows = [
        torch.nn.functional.silu(x[i] @ layer.W1[k] + layer.b1[k]) @ layer.W2[k] + layer.b2[k]
        for i, k in enumerate(assign.tolist())
    ]
    return torch.stack(rows)


def test_loop_dispatch_matches_per_token_experts() -> None:
    """Loop dispatch applies exactly each token's assigned expert, in the original order."""
    torch.manual_seed(0)
    layer = ExpertFFN(8, 16, 4)
    x = torch.randn(11, 8)
    assign = torch.tensor([3, 0, 0, 2, 3, 1, 1, 3, 0, 2, 2])
    out = expert_ffn(x, assign, w1=layer.W1, b1=layer.b1, w2=layer.W2, b2=layer.b2)
    assert_allclose(out.detach(), _per_token_reference(x, assign, layer).detach(), rtol=1e-5)


def test_loop_dispatch_gradients_match_per_token_experts() -> None:
    """Weight and input gradients match the per-token reference, including an unused expert."""
    torch.manual_seed(0)
    layer = ExpertFFN(8, 16, 4)
    assert layer.b1 is not None
    assert layer.b2 is not None
    x = torch.randn(9, 8, requires_grad=True)
    assign = torch.tensor([3, 0, 0, 3, 3, 1, 1, 3, 0])
    inputs = (x, layer.W1, layer.W2, layer.b1, layer.b2)
    out = expert_ffn(x, assign, w1=layer.W1, b1=layer.b1, w2=layer.W2, b2=layer.b2)
    got = torch.autograd.grad(out.sum(), inputs)
    want = torch.autograd.grad(_per_token_reference(x, assign, layer).sum(), inputs)
    for g, w in zip(got, want, strict=True):
        assert_allclose(g, w, rtol=1e-5, atol=1e-6)
    assert got[1][2].abs().sum() == 0


def test_gated_dispatch_matches_per_token_swiglu() -> None:
    """Gated dispatch applies each token's SwiGLU expert: SiLU of the gate half times the value."""
    torch.manual_seed(0)
    layer = ExpertFFN(8, 16, 4, gated=True)
    x = torch.randn(9, 8)
    assign = torch.tensor([1, 0, 3, 3, 2, 0, 1, 1, 2])
    out = expert_ffn(x, assign, w1=layer.W1, w2=layer.W2, gated=True)
    rows = []
    for i, k in enumerate(assign.tolist()):
        gate, value = (x[i] @ layer.W1[k]).chunk(2)
        rows.append((torch.nn.functional.silu(gate) * value) @ layer.W2[k])
    assert_allclose(out.detach(), torch.stack(rows).detach(), rtol=1e-5, atol=1e-6)


def test_gated_experts_match_silu_parameter_count() -> None:
    """SwiGLU experts have the parameters of the SiLU experts they replace, to within 1%."""
    silu = sum(p.numel() for p in ExpertFFN(512, 2048, 8).parameters())
    gated = sum(p.numel() for p in ExpertFFN(512, 2048, 8, gated=True).parameters())
    assert abs(gated / silu - 1) < 0.01


def test_classic_block_keeps_original_parameter_names() -> None:
    """The classic block loads checkpoints trained before the LLaMA-style block existed."""
    cfg = replace(TINY, block=BlockStyle.CLASSIC, charge_spin=ChargeSpin.EMBED)
    names = set(AtomTransformer(cfg).state_dict())
    expected = {
        "charge_embed.weight",
        "blocks.0.qkv.bias",
        "blocks.0.ffn.b1",
        "force_head.3.weight",
    }
    assert expected <= names


def test_element_routing_sends_each_element_to_one_expert() -> None:
    """Element routing assigns every atom of an element to the same expert."""
    layer = ExpertFFN(8, 16, 4, routing=Routing.ELEMENT)
    z = torch.tensor([1, 6, 1, 8, 6, 1])
    chosen, prob = layer.assign(torch.randn(6, 8), z)
    assert chosen.tolist() == [0, 1, 0, 2, 1, 0]
    assert prob is None


def test_softmax_router_bias_lowers_overloaded_expert() -> None:
    """The original softmax router lowers the bias of an overloaded expert every forward pass."""
    torch.manual_seed(0)
    layer = ExpertFFN(8, 16, 4, routing=Routing.LOSS_FREE, gate=Gate.SOFTMAX)
    with torch.no_grad():
        layer.gate.bias.copy_(torch.tensor([5.0, 0, 0, 0]))
    layer.train()
    for _ in range(20):
        layer.assign(torch.randn(64, 8), torch.ones(64, dtype=torch.long))
    assert layer.ebias[0] < layer.ebias[1:].min()


def test_sigmoid_router_weights_by_chosen_affinity() -> None:
    """The DeepSeek-style router picks the top biased affinity and weights by the unbiased one."""
    torch.manual_seed(0)
    layer = ExpertFFN(8, 16, 4, routing=Routing.LOSS_FREE).eval()
    with torch.no_grad():
        layer.ebias.copy_(torch.tensor([0.0, 0.0, 0.0, 10.0]))
    x = torch.randn(32, 8)
    chosen, weight = layer.assign(x, torch.ones(32, dtype=torch.long))
    affinity = torch.sigmoid(layer.gate(x))
    assert (chosen == 3).all()
    assert weight is not None
    assert_allclose(weight.squeeze(1).detach(), affinity[:, 3].detach(), rtol=1e-6)
    assert ((weight > 0) & (weight < 1)).all()


def test_sigmoid_router_counts_until_the_step_update() -> None:
    """Loads accumulate over training micro-batches; one update moves the bias, then resets."""
    torch.manual_seed(0)
    layer = ExpertFFN(8, 16, 4, routing=Routing.LOSS_FREE)
    with torch.no_grad():
        layer.gate.bias.copy_(torch.tensor([5.0, 0, 0, 0]))
    z = torch.ones(64, dtype=torch.long)
    layer.eval()
    layer.assign(torch.randn(64, 8), z)
    assert layer.pending_load().sum() == 0
    layer.train()
    for _ in range(3):
        layer.assign(torch.randn(64, 8), z)
    assert layer.pending_load().sum() == 3 * 64
    assert (layer.ebias == 0).all()
    layer.update_bias()
    assert layer.ebias[0] == -layer.bias_rate
    assert (layer.ebias[1:] == layer.bias_rate).all()
    assert layer.pending_load().sum() == 0


def test_sigmoid_router_leaves_balanced_bias_alone() -> None:
    """Equal loads leave the balancing bias unchanged (sign of zero)."""
    layer = ExpertFFN(8, 16, 4, routing=Routing.LOSS_FREE)
    layer.update_bias(torch.tensor([10.0, 10.0, 10.0, 10.0]))
    assert (layer.ebias == 0).all()


def test_balance_band_one_is_deepseek_rule() -> None:
    """A band of 1 moves the bias exactly as sign(mean load - load), ties included."""
    torch.manual_seed(0)
    for load in (torch.randint(0, 50, (8,)).float(), torch.tensor([3.0, 3, 3, 1, 5, 3, 0, 6])):
        layer = ExpertFFN(8, 16, 8, routing=Routing.LOSS_FREE)
        expected = layer.bias_rate * torch.sign(load.mean() - load)
        layer.update_bias(load)
        assert torch.equal(layer.ebias, expected)


def test_balance_band_leaves_loads_inside_band_alone() -> None:
    """With a band of 4 only experts above 4x or below 1/4 of the mean load are pushed."""
    layer = ExpertFFN(8, 16, 8, routing=Routing.LOSS_FREE, balance_band=4.0)
    rate = layer.bias_rate
    # mean 10: 41 is above 40, 2 and 0 are below 2.5, the rest (3 included) lie inside
    layer.update_bias(torch.tensor([41.0, 3.0, 2.0, 0.0, 9.0, 9.0, 8.0, 8.0]))
    assert torch.equal(layer.ebias, rate * torch.tensor([-1.0, 0, 1, 1, 0, 0, 0, 0]))
    # mean 10, every load inside the band (edges included): the bias does not move
    layer.update_bias(torch.tensor([40.0, 2.5, 2.5, 5.0, 5.0, 10.0, 10.0, 5.0]))
    assert torch.equal(layer.ebias, rate * torch.tensor([-1.0, 0, 1, 1, 0, 0, 0, 0]))


def test_balance_band_below_one_is_rejected() -> None:
    """A band narrower than the mean itself is meaningless."""
    with raises(ValueError, match="balance_band"):
        ExpertFFN(8, 16, 4, routing=Routing.LOSS_FREE, balance_band=0.5)


def test_balance_band_reaches_every_layer() -> None:
    """The model configuration's band is handed to every expert layer."""
    model = AtomTransformer(
        ModelConfig(d=16, heads=2, layers=2, experts=4, routing=Routing.LOSS_FREE, balance_band=3.0)
    )
    bands = [
        m.balance_band for m in model.modules() if isinstance(m, ExpertFFN) and m.num_experts > 1
    ]
    assert bands == [3.0, 3.0]


def test_sigmoid_router_gate_receives_gradient() -> None:
    """Under top-1 routing the gate still gets a gradient through the chosen affinity."""
    torch.manual_seed(0)
    layer = ExpertFFN(8, 16, 4, routing=Routing.LOSS_FREE)
    layer(torch.randn(16, 8), torch.ones(16, dtype=torch.long)).sum().backward()
    assert layer.gate.weight.grad is not None
    assert layer.gate.weight.grad.abs().sum() > 0


def test_unit_gate_reproduces_identical_experts_whatever_the_gate() -> None:
    """With identical experts the unit gate reproduces the single expert for any gate weights."""
    torch.manual_seed(0)
    dense = ExpertFFN(8, 16, 1, gated=True)
    layer = ExpertFFN(8, 16, 4, routing=Routing.LOSS_FREE, gate=Gate.SIGMOID_UNIT, gated=True)
    with torch.no_grad():
        layer.W1.copy_(dense.W1.expand_as(layer.W1))
        layer.W2.copy_(dense.W2.expand_as(layer.W2))
        layer.gate.weight.normal_(std=3.0)
    x, z = torch.randn(32, 8), torch.ones(32, dtype=torch.long)
    assert_allclose(layer(x, z).detach(), dense(x, z).detach(), rtol=1e-6, atol=1e-6)


def test_unit_gate_gradient_is_sigmoid_gradient_over_affinity() -> None:
    """The unit gate's gate gradient equals the sigmoid gate's divided by the chosen affinity."""
    torch.manual_seed(0)
    unit = ExpertFFN(8, 16, 4, routing=Routing.LOSS_FREE, gate=Gate.SIGMOID_UNIT)
    plain = ExpertFFN(8, 16, 4, routing=Routing.LOSS_FREE)
    plain.load_state_dict(unit.state_dict())
    x, z = torch.randn(1, 8), torch.ones(1, dtype=torch.long)
    unit(x, z).sum().backward()
    plain(x, z).sum().backward()
    _, affinity = plain.assign(x, z)
    assert affinity is not None
    assert unit.gate.weight.grad is not None
    assert plain.gate.weight.grad is not None
    assert_allclose(
        unit.gate.weight.grad, plain.gate.weight.grad / affinity.item(), rtol=1e-5, atol=1e-7
    )


def test_unit_gate_balances_per_step() -> None:
    """The unit gate uses the per-step bias update and AdamW like the sigmoid gate."""
    assert ExpertFFN(8, 16, 4, routing=Routing.LOSS_FREE, gate=Gate.SIGMOID_UNIT).balances_per_step


@mark.parametrize("routing", [Routing.ELEMENT, Routing.LOSS_FREE])
@mark.parametrize("cfg", VARIANTS)
def test_energy_is_translation_invariant(routing: Routing, cfg: ModelConfig) -> None:
    """Rigidly translating a molecule leaves its predicted energy unchanged."""
    torch.manual_seed(0)
    model = AtomTransformer(replace(cfg, routing=routing)).eval()
    e0, _ = model(WATER_Z, WATER_POS, WATER_MASK)
    e1, _ = model(WATER_Z, WATER_POS + torch.tensor([3.0, -2.0, 7.5]), WATER_MASK)
    assert_allclose(e0.detach(), e1.detach(), rtol=1e-5, atol=1e-5)


@mark.parametrize("cfg", VARIANTS)
def test_padding_does_not_change_predictions(cfg: ModelConfig) -> None:
    """Adding padding atoms leaves energies and real-atom forces unchanged."""
    torch.manual_seed(0)
    model = AtomTransformer(cfg).eval()
    e0, f0 = model(WATER_Z[:, :3], WATER_POS[:, :3], WATER_MASK[:, :3])
    e1, f1 = model(WATER_Z, WATER_POS, WATER_MASK)
    assert_allclose(e0.detach(), e1.detach(), rtol=1e-5, atol=1e-6)
    assert_allclose(f0.detach(), f1[:, :3].detach(), rtol=1e-5, atol=1e-6)


@mark.parametrize("cfg", VARIANTS)
def test_conservative_forces_match_finite_differences(cfg: ModelConfig) -> None:
    """Conservative forces equal the negative finite-difference energy gradient."""
    torch.manual_seed(0)
    model = AtomTransformer(replace(cfg, direct_forces=False)).double().eval()
    pos = WATER_POS.double()
    _, forces = model(WATER_Z, pos.clone(), WATER_MASK)
    h = 1e-5
    shift = torch.zeros_like(pos)
    shift[0, 1, 0] = h
    with torch.no_grad():
        e_plus, _ = model(WATER_Z, pos + shift, WATER_MASK)
        e_minus, _ = model(WATER_Z, pos - shift, WATER_MASK)
    numeric = -(e_plus - e_minus) / (2 * h)
    assert_allclose(forces[0, 1, 0].item(), numeric.item(), rtol=1e-4)


def test_charge_and_spin_change_energy_once_trained() -> None:
    """Charge and spin embeddings separate otherwise identical inputs once they are nonzero."""
    torch.manual_seed(0)
    model = AtomTransformer(EMBED).eval()
    with torch.no_grad():
        model.charge_embed.weight.normal_()
    neutral, _ = model(WATER_Z, WATER_POS, WATER_MASK, torch.tensor([0]), torch.tensor([1]))
    cation, _ = model(WATER_Z, WATER_POS, WATER_MASK, torch.tensor([1]), torch.tensor([1]))
    assert abs((neutral - cation).item()) > 1e-4


def test_every_omol_charge_and_spin_has_its_own_embedding() -> None:
    """The extreme OMol25 states (charge ±10, multiplicity 11) are not clamped onto neighbors."""
    torch.manual_seed(0)
    model = AtomTransformer(EMBED).eval()
    with torch.no_grad():
        model.charge_embed.weight.normal_()
        model.spin_embed.weight.normal_()
    energies = [
        model(WATER_Z, WATER_POS, WATER_MASK, torch.tensor([q]), torch.tensor([s]))[0].item()
        for q, s in ((-10, 1), (-9, 1), (9, 1), (10, 1), (0, 10), (0, 11))
    ]
    assert len({round(e, 6) for e in energies}) == len(energies)


def test_charge_and_spin_tokens_separate_every_omol_state() -> None:
    """Global charge and spin tokens give each OMol25 charge and multiplicity its own energy."""
    torch.manual_seed(0)
    model = AtomTransformer(TINY).eval()
    energies = [
        model(WATER_Z, WATER_POS, WATER_MASK, torch.tensor([q]), torch.tensor([s]))[0].item()
        for q, s in ((-10, 1), (-1, 1), (0, 1), (1, 1), (10, 1), (0, 2), (0, 11))
    ]
    assert len({round(e, 6) for e in energies}) == len(energies)


def test_missing_charge_and_spin_mean_neutral_singlet() -> None:
    """Without charge and spin inputs, the global tokens encode a neutral singlet."""
    torch.manual_seed(0)
    model = AtomTransformer(TINY).eval()
    implicit, _ = model(WATER_Z, WATER_POS, WATER_MASK)
    explicit, _ = model(WATER_Z, WATER_POS, WATER_MASK, torch.tensor([0]), torch.tensor([1]))
    assert_allclose(implicit.detach(), explicit.detach())


@mark.parametrize("cfg", VARIANTS)
def test_bf16_autocast_keeps_energy_and_forces_in_fp32(cfg: ModelConfig) -> None:
    """Under bf16 autocast the energy sum and force head still produce fp32 outputs.

    A bf16 energy sum keeps about three significant digits, tens of meV for a 10 eV molecule.
    """
    model = AtomTransformer(cfg).eval()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        energy, forces = model(WATER_Z, WATER_POS, WATER_MASK)
    assert energy.dtype == forces.dtype == torch.float32


@mark.parametrize("cfg", VARIANTS)
def test_bf16_autocast_keeps_coordinates_in_fp32(cfg: ModelConfig) -> None:
    """A 4 mÅ move 12 Å from the center, a sixteenth of bf16's spacing there, still registers."""
    model = AtomTransformer(cfg).eval()
    coords: list[torch.Tensor] = []
    model.coord.register_forward_hook(lambda _m, _i, out: coords.append(out))
    pos = torch.tensor([[[-12.0, 0, 0], [12.0, 0, 0], [0, 1.0, 0], [0, 0, 0]]])
    moved = pos.clone()
    moved[0, 1, 0] += 0.004
    with torch.autocast("cpu", dtype=torch.bfloat16):
        model(WATER_Z, pos, WATER_MASK, torch.tensor([1]), torch.tensor([2]))
        model(WATER_Z, moved, WATER_MASK, torch.tensor([1]), torch.tensor([2]))
    assert coords[0].dtype == torch.float32
    assert not torch.equal(coords[0][0, 1], coords[1][0, 1])


@mark.parametrize("charge_spin", [ChargeSpin.EMBED, ChargeSpin.TOKENS])
def test_feed_forward_skips_padding_atoms(charge_spin: ChargeSpin) -> None:
    """Routed experts see only real atoms: neither padding nor the charge and spin tokens."""
    cfg = ModelConfig(
        d=16, heads=2, layers=1, experts=4, routing=Routing.LOSS_FREE, charge_spin=charge_spin
    )
    model = AtomTransformer(cfg)
    layer = next(m for m in model.modules() if isinstance(m, Block)).ffn
    seen: list[int] = []
    layer.register_forward_pre_hook(lambda _, args: seen.append(args[0].shape[0]))
    model(WATER_Z, WATER_POS, WATER_MASK)
    assert seen == [3]


def test_charge_and_spin_tokens_use_their_own_feed_forward_layer() -> None:
    """The two global tokens of each molecule go through the shared, non-expert layer."""
    model = AtomTransformer(replace(TINY, layers=1))
    layer = next(m for m in model.modules() if isinstance(m, Block)).global_ffn
    assert layer is not None
    seen: list[int] = []
    layer.register_forward_pre_hook(lambda _, args: seen.append(args[0].shape[0]))
    model(WATER_Z.repeat(3, 1), WATER_POS.repeat(3, 1, 1), WATER_MASK.repeat(3, 1))
    assert seen == [6]


def test_global_feed_forward_counts_as_active() -> None:
    """Only routed experts are divided by the expert count; the global layer is always used."""
    model = AtomTransformer(TINY)
    total, active = model.parameter_counts()
    blocks = [m for m in model.modules() if isinstance(m, Block)]
    routed = sum(p.numel() for blk in blocks for p in blk.ffn.parameters())
    assert total - active == routed - routed // TINY.experts


def test_kreiman_widths_follow_released_code() -> None:
    """Full-width SwiGLU experts and 4d-wide gated heads, with biases, as in their 1B config."""
    model = AtomTransformer(KREIMAN)
    block, head = model.blocks[0], model.energy_head
    assert isinstance(block, Block)
    assert isinstance(head, GatedMLP)
    d = KREIMAN.d
    assert tuple(block.ffn.W1.shape) == (KREIMAN.experts, d, 2 * KREIMAN.ffn_mult * d)
    assert block.ffn.b1 is not None
    assert block.qkv.bias is not None
    assert head.hidden.weight.shape == (2 * 4 * d, d)
    assert head.hidden.bias is not None


def test_concat_embedding_splits_width_in_thirds() -> None:
    """Atom token, coordinate map, and element embedding fill the width side by side."""
    model = AtomTransformer(replace(TINY, d=20, embedding=Embedding.CONCAT))
    assert model.atom_token.shape == (6,)
    assert model.embed.weight.shape == (TINY.num_elements, 6)
    assert model.coord.weight.shape == (8, 3)
    energy, forces = model(WATER_Z, WATER_POS, WATER_MASK)
    assert energy.shape == (1,)
    assert forces.shape == (1, 4, 3)


def test_normal_init_matches_huggingface() -> None:
    """Weights and tokens start normal with standard deviation 0.02, biases and padding at zero."""
    model = AtomTransformer(replace(KREIMAN, d=192, heads=4))
    assert abs(model.atom_token.std().item() - 0.02) < 0.004
    assert abs(model.register_tokens.std().item() - 0.02) < 0.004
    tokens = AtomTransformer(replace(KREIMAN, d=192, heads=4, charge_spin=ChargeSpin.TOKENS))
    assert abs(tokens.charge_token.std().item() - 0.02) < 0.004
    block = model.blocks[0]
    assert isinstance(block, Block)
    assert block.qkv.bias is not None
    assert abs(block.ffn.W1.std().item() - 0.02) < 0.002
    assert abs(block.qkv.weight.std().item() - 0.02) < 0.002
    assert block.qkv.bias.abs().max() == 0
    assert model.embed.weight[0].abs().max() == 0


def test_fp32_norm_matches_float32_under_bf16_autocast() -> None:
    """`norm_fp32` gives float32 RMSNorm results under bf16 autocast, in the input's dtype."""
    torch.manual_seed(0)
    x = torch.randn(4, 64).bfloat16() * 100
    norm = FullPrecisionRMSNorm(64)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = norm(x)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out, nn.RMSNorm(64)(x.float()).bfloat16())
    model = AtomTransformer(replace(KREIMAN, norm_fp32=True))
    assert isinstance(model.blocks[0].n1, FullPrecisionRMSNorm)


KREIMAN_CODE = replace(
    KREIMAN,
    charge_spin=ChargeSpin.DISCRETE,
    shared_ffn=True,
    readout_norm=True,
    norm_eps=1e-6,
    experts=1,
)


def test_discrete_charge_spin_separates_states() -> None:
    """Each charge gets its own learned token, so charges +1 and -1 give different energies."""
    model = AtomTransformer(KREIMAN_CODE).eval()
    spin = torch.ones(1)
    plus, _ = model(WATER_Z, WATER_POS, WATER_MASK, torch.ones(1), spin)
    minus, _ = model(WATER_Z, WATER_POS, WATER_MASK, -torch.ones(1), spin)
    assert KREIMAN_CODE.globals == 10
    assert not torch.allclose(plus, minus)


def test_shared_ffn_serves_global_tokens() -> None:
    """With `shared_ffn`, the main feed-forward layer updates global tokens and atoms alike."""
    model = AtomTransformer(KREIMAN_CODE)
    block = model.blocks[0]
    assert isinstance(block, Block)
    assert block.global_ffn is None
    seen = []
    block.ffn.register_forward_hook(lambda m, args, out: seen.append(args[0].shape[0]))
    model(WATER_Z, WATER_POS, WATER_MASK)
    assert seen == [KREIMAN_CODE.globals + 3]


def test_readout_norm_feeds_both_heads() -> None:
    """Two stacked norms with the configured epsilon replace the per-head norms."""
    model = AtomTransformer(KREIMAN_CODE)
    assert model.readout is not None
    assert all(isinstance(n, nn.RMSNorm) and n.eps == 1e-6 for n in model.readout)
    assert not hasattr(model, "enorm")
    assert not any(isinstance(m, nn.RMSNorm) for m in model.force_head)
    energy, forces = model(WATER_Z, WATER_POS, WATER_MASK)
    assert energy.shape == (1,)
    assert forces.shape == (1, 4, 3)


def test_qk_norm_bounds_attention_logits() -> None:
    """Per-head query and key norms make attention invariant to scaling the projection."""
    cfg = replace(KREIMAN_CODE, qk_norm=True)
    model = AtomTransformer(cfg).eval()
    block = model.blocks[0]
    assert isinstance(block, Block)
    assert isinstance(block.qn, nn.RMSNorm)
    assert block.qn.normalized_shape == (cfg.d // cfg.heads,)
    _, before = model(WATER_Z, WATER_POS, WATER_MASK)
    with torch.no_grad():
        block.qkv.weight[: 2 * cfg.d] *= 10
        if block.qkv.bias is not None:
            block.qkv.bias[: 2 * cfg.d] *= 10
    _, after = model(WATER_Z, WATER_POS, WATER_MASK)
    torch.testing.assert_close(after, before, rtol=1e-4, atol=1e-5)


def test_registers_join_the_global_tokens() -> None:
    """Registers sit after charge and spin and share their feed-forward layer."""
    model = AtomTransformer(KREIMAN)
    seen = []
    block = model.blocks[0]
    assert isinstance(block, Block)
    layer = block.global_ffn
    assert layer is not None
    layer.register_forward_hook(lambda m, args, out: seen.append(args[0].shape[0]))
    model(WATER_Z, WATER_POS, WATER_MASK)
    assert KREIMAN.globals == 10
    assert seen == [10]


# Two waters 4.6 Å apart: with a 5 Å window and 1 Å taper the O-O pair sits on the taper.
DIMER_Z = torch.tensor([[8, 1, 1, 8, 1, 1, 0]])
DIMER_POS = torch.cat(
    [WATER_POS[:, :3], WATER_POS[:, :3] + torch.tensor([4.6, 0.5, 0]), WATER_POS[:, 3:]], 1
)
DIMER_MASK = DIMER_Z > 0


@mark.parametrize("cfg", VARIANTS)
def test_window_wider_than_molecule_changes_nothing(cfg: ModelConfig) -> None:
    """An attention window wider than the molecule reproduces the unwindowed predictions."""
    torch.manual_seed(0)
    model = AtomTransformer(cfg).eval()
    e0, f0 = model(DIMER_Z, DIMER_POS, DIMER_MASK)
    model.window = AttentionWindow(50, 2)
    e1, f1 = model(DIMER_Z, DIMER_POS, DIMER_MASK)
    assert_allclose(e0.detach(), e1.detach(), rtol=1e-5, atol=1e-6)
    assert_allclose(f0.detach(), f1.detach(), rtol=1e-5, atol=1e-6)


def test_window_changes_predictions_when_atoms_fall_outside() -> None:
    """A window narrower than the molecule changes what atoms attend to."""
    torch.manual_seed(0)
    model = AtomTransformer(TINY).eval()
    e0, _ = model(DIMER_Z, DIMER_POS, DIMER_MASK)
    model.window = AttentionWindow(3, 1)
    e1, _ = model(DIMER_Z, DIMER_POS, DIMER_MASK)
    assert (e0 - e1).abs().item() > 1e-4


@mark.parametrize("cfg", VARIANTS)
def test_window_ignores_padding(cfg: ModelConfig) -> None:
    """Padding atoms leave windowed energies and real-atom forces unchanged."""
    torch.manual_seed(0)
    model = AtomTransformer(cfg).eval()
    model.window = AttentionWindow(5, 1)
    e0, f0 = model(DIMER_Z[:, :6], DIMER_POS[:, :6], DIMER_MASK[:, :6])
    e1, f1 = model(DIMER_Z, DIMER_POS, DIMER_MASK)
    assert_allclose(e0.detach(), e1.detach(), rtol=1e-5, atol=1e-6)
    assert_allclose(f0.detach(), f1[:, :6].detach(), rtol=1e-5, atol=1e-6)


def test_windowed_conservative_forces_match_finite_differences() -> None:
    """Windowed conservative forces equal the finite-difference gradient on the taper."""
    torch.manual_seed(0)
    model = AtomTransformer(replace(TINY, direct_forces=False)).double().eval()
    model.window = AttentionWindow(5, 1)
    pos = DIMER_POS.double()
    _, forces = model(DIMER_Z, pos.clone(), DIMER_MASK)
    assert torch.isfinite(forces).all()
    h = 1e-5
    shift = torch.zeros_like(pos)
    shift[0, 3, 0] = h
    with torch.no_grad():
        e_plus, _ = model(DIMER_Z, pos + shift, DIMER_MASK)
        e_minus, _ = model(DIMER_Z, pos - shift, DIMER_MASK)
    numeric = -(e_plus - e_minus) / (2 * h)
    assert_allclose(forces[0, 3, 0].item(), numeric.item(), rtol=1e-4)


def test_windowed_energy_is_continuous_at_the_radius() -> None:
    """Energy changes smoothly as a molecule crosses the window radius."""
    torch.manual_seed(0)
    model = AtomTransformer(replace(TINY, charge_spin=ChargeSpin.NONE)).double().eval()
    model.window = AttentionWindow(5, 1)
    far = WATER_POS[:, :3].double()

    def energy(sep: float) -> float:
        pos = torch.cat([far, far + torch.tensor([sep, 0, 0]).double()], 1)
        return model(DIMER_Z[:, :6], pos, DIMER_MASK[:, :6])[0].item()

    # The O-O distance crosses 5 Å between these separations; the nearest H-H pair stays farther.
    assert abs(energy(5 - 1e-6) - energy(5 + 1e-6)) < 1e-6


def test_window_needs_taper_inside_radius() -> None:
    """A taper as wide as the radius is rejected."""
    with raises(WindowError):
        AttentionWindow(2, 2)
