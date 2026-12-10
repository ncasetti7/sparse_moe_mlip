"""Tests for the transformer MLIP and its expert layers."""

from dataclasses import replace

import torch
from numpy.testing import assert_allclose
from pytest import mark
from torch import nn
from torch.nn.functional import silu

from sparse_moe_mlip.model import AtomTransformer, ModelConfig, Routing
from sparse_moe_mlip.model.dispatch import expert_ffn
from sparse_moe_mlip.model.moe import BIAS_RATE, ExpertFFN
from sparse_moe_mlip.model.transformer import (
    GLOBAL_TOKENS,
    HEAD_MULT,
    NORM_EPS,
    NUM_ELEMENTS,
    Block,
    GatedMLP,
)

TINY = ModelConfig(d=48, heads=2, layers=2, experts=4, ffn_mult=2)
VARIANTS = [
    TINY,
    replace(TINY, routing=Routing.LOSS_FREE),
    replace(TINY, experts=1),
]
VARIANT_IDS = ["element", "loss_free", "dense"]
WATER_Z = torch.tensor([[8, 1, 1, 0]])
WATER_POS = torch.tensor([[[0.0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0], [0, 0, 0]]])
WATER_MASK = WATER_Z > 0


def _per_token_reference(x: torch.Tensor, assign: torch.Tensor, layer: ExpertFFN) -> torch.Tensor:
    rows = []
    for i, k in enumerate(assign.tolist()):
        gate, value = (x[i] @ layer.W1[k] + layer.b1[k]).chunk(2)
        rows.append((silu(gate) * value) @ layer.W2[k] + layer.b2[k])
    return torch.stack(rows)


def _layer() -> ExpertFFN:
    layer = ExpertFFN(8, 16, 4)
    with torch.no_grad():
        layer.b1.normal_()
        layer.b2.normal_()
    return layer


def test_dispatch_matches_per_token_swiglu_experts() -> None:
    """Dispatch applies exactly each token's SwiGLU expert with biases, in the original order."""
    torch.manual_seed(0)
    layer = _layer()
    x = torch.randn(11, 8)
    assign = torch.tensor([3, 0, 0, 2, 3, 1, 1, 3, 0, 2, 2])
    out = expert_ffn(x, assign, w1=layer.W1, b1=layer.b1, w2=layer.W2, b2=layer.b2)
    want = _per_token_reference(x, assign, layer)
    assert_allclose(out.detach(), want.detach(), rtol=1e-5, atol=1e-6)


def test_dispatch_gradients_match_per_token_experts() -> None:
    """Weight and input gradients match the per-token reference, including an unused expert."""
    torch.manual_seed(0)
    layer = _layer()
    x = torch.randn(9, 8, requires_grad=True)
    assign = torch.tensor([3, 0, 0, 3, 3, 1, 1, 3, 0])
    inputs = (x, layer.W1, layer.W2, layer.b1, layer.b2)
    out = expert_ffn(x, assign, w1=layer.W1, b1=layer.b1, w2=layer.W2, b2=layer.b2)
    got = torch.autograd.grad(out.sum(), inputs)
    want = torch.autograd.grad(_per_token_reference(x, assign, layer).sum(), inputs)
    for g, w in zip(got, want, strict=True):
        assert_allclose(g, w, rtol=1e-5, atol=1e-6)
    assert got[1][2].abs().sum() == 0


def test_element_routing_sends_each_element_to_one_expert() -> None:
    """Element routing assigns every atom of an element to the same expert, unweighted."""
    layer = ExpertFFN(8, 16, 4, routing=Routing.ELEMENT)
    z = torch.tensor([1, 6, 1, 8, 6, 1, 0])
    chosen, prob = layer.assign(torch.randn(7, 8), z)
    assert chosen.tolist() == [0, 1, 0, 2, 1, 0, 0]
    assert prob is None
    assert not layer.balanced


def test_sigmoid_router_weights_by_chosen_affinity() -> None:
    """The router picks the top biased affinity and weights by the unbiased one."""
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


def test_router_counts_until_the_step_update() -> None:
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
    assert layer.ebias[0] == -BIAS_RATE
    assert (layer.ebias[1:] == BIAS_RATE).all()
    assert layer.pending_load().sum() == 0


def test_bias_update_is_deepseek_sign_rule() -> None:
    """The bias moves by rate * sign(mean load - load), ties and equal loads included."""
    torch.manual_seed(0)
    for load in (
        torch.randint(0, 50, (8,)).float(),
        torch.tensor([3.0, 3, 3, 1, 5, 3, 0, 6]),
        torch.full((8,), 10.0),
    ):
        layer = ExpertFFN(8, 16, 8, routing=Routing.LOSS_FREE)
        layer.update_bias(load)
        assert torch.equal(layer.ebias, BIAS_RATE * torch.sign(load.mean() - load))


def test_router_gate_receives_gradient() -> None:
    """Under top-1 routing the gate still gets a gradient through the chosen affinity."""
    torch.manual_seed(0)
    layer = ExpertFFN(8, 16, 4, routing=Routing.LOSS_FREE)
    layer(torch.randn(16, 8), torch.ones(16, dtype=torch.long)).sum().backward()
    assert layer.gate.weight.grad is not None
    assert layer.gate.weight.grad.abs().sum() > 0


def test_single_expert_has_no_router() -> None:
    """A dense layer has nothing to balance, whatever its routing setting."""
    layer = ExpertFFN(8, 16, 1, routing=Routing.LOSS_FREE)
    assert not layer.balanced
    assert not hasattr(layer, "gate")


@mark.parametrize("routing", [Routing.ELEMENT, Routing.LOSS_FREE])
@mark.parametrize("cfg", VARIANTS, ids=VARIANT_IDS)
def test_energy_is_translation_invariant(routing: Routing, cfg: ModelConfig) -> None:
    """Rigidly translating a molecule leaves its predicted energy unchanged."""
    torch.manual_seed(0)
    model = AtomTransformer(replace(cfg, routing=routing)).eval()
    e0, _ = model(WATER_Z, WATER_POS, WATER_MASK)
    e1, _ = model(WATER_Z, WATER_POS + torch.tensor([3.0, -2.0, 7.5]), WATER_MASK)
    assert_allclose(e0.detach(), e1.detach(), rtol=1e-5, atol=1e-5)


@mark.parametrize("cfg", VARIANTS, ids=VARIANT_IDS)
def test_padding_does_not_change_predictions(cfg: ModelConfig) -> None:
    """Adding padding atoms leaves energies and real-atom forces unchanged."""
    torch.manual_seed(0)
    model = AtomTransformer(cfg).eval()
    e0, f0 = model(WATER_Z[:, :3], WATER_POS[:, :3], WATER_MASK[:, :3])
    e1, f1 = model(WATER_Z, WATER_POS, WATER_MASK)
    assert_allclose(e0.detach(), e1.detach(), rtol=1e-5, atol=1e-6)
    assert_allclose(f0.detach(), f1[:, :3].detach(), rtol=1e-5, atol=1e-6)
    assert f1[0, 3].abs().sum() == 0


def test_charge_and_spin_tokens_separate_every_omol_state() -> None:
    """Each OMol25 charge and multiplicity, the extremes included, gets its own energy."""
    torch.manual_seed(0)
    model = AtomTransformer(TINY).eval()
    states = ((-10, 1), (-9, 1), (-1, 1), (0, 1), (1, 1), (9, 1), (10, 1), (0, 2), (0, 10), (0, 11))
    energies = [
        model(WATER_Z, WATER_POS, WATER_MASK, torch.tensor([q]), torch.tensor([s]))[0].item()
        for q, s in states
    ]
    assert len({round(e, 6) for e in energies}) == len(energies)


def test_missing_charge_and_spin_mean_neutral_singlet() -> None:
    """Without charge and spin inputs, the global tokens encode a neutral singlet."""
    torch.manual_seed(0)
    model = AtomTransformer(TINY).eval()
    implicit, _ = model(WATER_Z, WATER_POS, WATER_MASK)
    explicit, _ = model(WATER_Z, WATER_POS, WATER_MASK, torch.tensor([0]), torch.tensor([1]))
    assert_allclose(implicit.detach(), explicit.detach())


@mark.parametrize("cfg", VARIANTS, ids=VARIANT_IDS)
def test_bf16_autocast_keeps_energy_and_forces_in_fp32(cfg: ModelConfig) -> None:
    """Under bf16 autocast the energy sum and force head still produce fp32 outputs.

    A bf16 energy sum keeps about three significant digits, tens of meV for a 10 eV molecule.
    """
    model = AtomTransformer(cfg).eval()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        energy, forces = model(WATER_Z, WATER_POS, WATER_MASK)
    assert energy.dtype == forces.dtype == torch.float32


def test_bf16_autocast_keeps_coordinates_in_fp32() -> None:
    """A 4 mÅ move 12 Å from the center, a sixteenth of bf16's spacing there, still registers."""
    model = AtomTransformer(TINY).eval()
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


@mark.parametrize("routing", [Routing.ELEMENT, Routing.LOSS_FREE])
def test_feed_forward_sees_global_tokens_and_atoms_but_not_padding(routing: Routing) -> None:
    """The feed-forward layer runs on the global tokens (as z=0) and real atoms only."""
    model = AtomTransformer(replace(TINY, layers=1, routing=routing))
    layer = next(m for m in model.modules() if isinstance(m, Block)).ffn
    seen: list[tuple[int, list[int]]] = []
    layer.register_forward_pre_hook(lambda _, args: seen.append((len(args[0]), args[1].tolist())))
    model(WATER_Z.repeat(2, 1), WATER_POS.repeat(2, 1, 1), WATER_MASK.repeat(2, 1))
    assert GLOBAL_TOKENS == 9
    assert seen == [(2 * (GLOBAL_TOKENS + 3), ([0] * GLOBAL_TOKENS + [8, 1, 1]) * 2)]


def test_routed_experts_count_once_as_active() -> None:
    """Only routed expert weights are divided by the expert count."""
    model = AtomTransformer(TINY)
    total, active = model.parameter_counts()
    blocks = [m for m in model.modules() if isinstance(m, Block)]
    routed = sum(getattr(blk.ffn, n).numel() for blk in blocks for n in ("W1", "b1", "W2", "b2"))
    assert total - active == routed - routed // TINY.experts
    dense_total, dense_active = AtomTransformer(replace(TINY, experts=1)).parameter_counts()
    assert dense_total == dense_active


def test_widths_follow_released_code() -> None:
    """Full-width SwiGLU experts and gated heads of width HEAD_MULT * d, all with biases."""
    model = AtomTransformer(TINY)
    block, head = model.blocks[0], model.energy_head
    assert isinstance(block, Block)
    assert isinstance(head, GatedMLP)
    d = TINY.d
    assert tuple(block.ffn.W1.shape) == (TINY.experts, d, 2 * TINY.ffn_mult * d)
    assert tuple(block.ffn.W2.shape) == (TINY.experts, TINY.ffn_mult * d, d)
    assert tuple(block.ffn.b1.shape) == (TINY.experts, 2 * TINY.ffn_mult * d)
    assert block.qkv.bias is not None
    assert block.o.bias is not None
    assert head.hidden.weight.shape == (2 * HEAD_MULT * d, d)
    assert head.hidden.bias is not None


def test_concat_embedding_splits_width_in_thirds() -> None:
    """Atom token, coordinate map, and element embedding fill the width side by side."""
    model = AtomTransformer(replace(TINY, d=20))
    assert model.atom_token.shape == (6,)
    assert model.embed.weight.shape == (NUM_ELEMENTS, 6)
    assert model.coord.weight.shape == (8, 3)
    energy, forces = model(WATER_Z, WATER_POS, WATER_MASK)
    assert energy.shape == (1,)
    assert forces.shape == (1, 4, 3)


def test_normal_init_matches_huggingface() -> None:
    """Weights and tokens start normal with standard deviation 0.02, biases and padding at zero."""
    model = AtomTransformer(replace(TINY, d=192, heads=4, layers=1))
    assert abs(model.atom_token.std().item() - 0.02) < 0.006
    assert abs(model.register_tokens.std().item() - 0.02) < 0.004
    block = model.blocks[0]
    assert isinstance(block, Block)
    assert abs(block.ffn.W1.std().item() - 0.02) < 0.002
    assert abs(block.qkv.weight.std().item() - 0.02) < 0.002
    assert block.qkv.bias.abs().max() == 0
    assert block.ffn.b1.abs().max() == 0
    assert model.embed.weight[0].abs().max() == 0


def test_readout_is_two_norms_feeding_both_heads() -> None:
    """Two stacked RMSNorms read the final features for both heads."""
    model = AtomTransformer(TINY)
    assert len(model.readout) == 2
    assert all(isinstance(n, nn.RMSNorm) and n.eps == NORM_EPS for n in model.readout)
    assert not any(isinstance(m, nn.RMSNorm) for m in model.force_head.modules())


def test_qk_norm_bounds_attention_logits() -> None:
    """Per-head query and key norms make attention invariant to scaling their projections."""
    model = AtomTransformer(replace(TINY, experts=1)).eval()
    block = model.blocks[0]
    assert isinstance(block, Block)
    assert block.qn.normalized_shape == (TINY.d // TINY.heads,)
    _, before = model(WATER_Z, WATER_POS, WATER_MASK)
    with torch.no_grad():
        block.qkv.weight[: 2 * TINY.d] *= 10
        block.qkv.bias[: 2 * TINY.d] *= 10
    _, after = model(WATER_Z, WATER_POS, WATER_MASK)
    torch.testing.assert_close(after, before, rtol=1e-4, atol=1e-5)
