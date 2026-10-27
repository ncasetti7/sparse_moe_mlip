"""Tests for the transformer MLIP and its expert layers."""

import torch
from numpy.testing import assert_allclose
from pytest import mark

from sparse_moe_mlip.model import AtomTransformer, ModelConfig, Routing
from sparse_moe_mlip.model.dispatch import expert_ffn
from sparse_moe_mlip.model.moe import ExpertFFN

TINY = ModelConfig(d=16, heads=2, layers=2, experts=4, ffn_mult=2)
WATER_Z = torch.tensor([[8, 1, 1, 0]])
WATER_POS = torch.tensor([[[0.0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0], [0, 0, 0]]])
WATER_MASK = WATER_Z > 0


def _per_token_reference(x: torch.Tensor, assign: torch.Tensor, layer: ExpertFFN) -> torch.Tensor:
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


def test_element_routing_sends_each_element_to_one_expert() -> None:
    """Element routing assigns every atom of an element to the same expert."""
    layer = ExpertFFN(8, 16, 4, routing=Routing.ELEMENT)
    z = torch.tensor([1, 6, 1, 8, 6, 1])
    chosen, prob = layer.assign(torch.randn(6, 8), z)
    assert chosen.tolist() == [0, 1, 0, 2, 1, 0]
    assert prob is None


def test_loss_free_bias_lowers_overloaded_expert() -> None:
    """Training-mode routing lowers the bias of an expert that receives too many tokens."""
    torch.manual_seed(0)
    layer = ExpertFFN(8, 16, 4, routing=Routing.LOSS_FREE)
    with torch.no_grad():
        layer.gate.bias.copy_(torch.tensor([5.0, 0, 0, 0]))
    layer.train()
    for _ in range(20):
        layer.assign(torch.randn(64, 8), torch.ones(64, dtype=torch.long))
    assert layer.ebias[0] < layer.ebias[1:].min()


@mark.parametrize("routing", [Routing.ELEMENT, Routing.LOSS_FREE])
def test_energy_is_translation_invariant(routing: Routing) -> None:
    """Rigidly translating a molecule leaves its predicted energy unchanged."""
    torch.manual_seed(0)
    model = AtomTransformer(ModelConfig(d=16, heads=2, layers=2, experts=4, routing=routing)).eval()
    e0, _ = model(WATER_Z, WATER_POS, WATER_MASK)
    e1, _ = model(WATER_Z, WATER_POS + torch.tensor([3.0, -2.0, 7.5]), WATER_MASK)
    assert_allclose(e0.detach(), e1.detach(), rtol=1e-5, atol=1e-5)


def test_padding_does_not_change_predictions() -> None:
    """Adding padding atoms leaves energies and real-atom forces unchanged."""
    torch.manual_seed(0)
    model = AtomTransformer(TINY).eval()
    e0, f0 = model(WATER_Z[:, :3], WATER_POS[:, :3], WATER_MASK[:, :3])
    e1, f1 = model(WATER_Z, WATER_POS, WATER_MASK)
    assert_allclose(e0.detach(), e1.detach(), rtol=1e-5, atol=1e-6)
    assert_allclose(f0.detach(), f1[:, :3].detach(), rtol=1e-5, atol=1e-6)


def test_conservative_forces_match_finite_differences() -> None:
    """Conservative forces equal the negative finite-difference energy gradient."""
    torch.manual_seed(0)
    cfg = ModelConfig(d=16, heads=2, layers=2, experts=4, direct_forces=False)
    model = AtomTransformer(cfg).double().eval()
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
    model = AtomTransformer(TINY).eval()
    with torch.no_grad():
        model.charge_embed.weight.normal_()
    neutral, _ = model(WATER_Z, WATER_POS, WATER_MASK, torch.tensor([0]), torch.tensor([1]))
    cation, _ = model(WATER_Z, WATER_POS, WATER_MASK, torch.tensor([1]), torch.tensor([1]))
    assert abs((neutral - cation).item()) > 1e-4


def test_every_omol_charge_and_spin_has_its_own_embedding() -> None:
    """The extreme OMol25 states (charge ±10, multiplicity 11) are not clamped onto neighbors."""
    torch.manual_seed(0)
    model = AtomTransformer(TINY).eval()
    with torch.no_grad():
        model.charge_embed.weight.normal_()
        model.spin_embed.weight.normal_()
    energies = [
        model(WATER_Z, WATER_POS, WATER_MASK, torch.tensor([q]), torch.tensor([s]))[0].item()
        for q, s in ((-10, 1), (-9, 1), (9, 1), (10, 1), (0, 10), (0, 11))
    ]
    assert len({round(e, 6) for e in energies}) == len(energies)


def test_bf16_autocast_keeps_energy_and_forces_in_fp32() -> None:
    """Under bf16 autocast the energy sum and force head still produce fp32 outputs.

    A bf16 energy sum keeps about three significant digits, tens of meV for a 10 eV molecule.
    """
    model = AtomTransformer(TINY).eval()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        energy, forces = model(WATER_Z, WATER_POS, WATER_MASK)
    assert energy.dtype == forces.dtype == torch.float32


def test_feed_forward_skips_padding_atoms() -> None:
    """Loss-free routing statistics count only real atoms, not padding."""
    cfg = ModelConfig(d=16, heads=2, layers=1, experts=4, routing=Routing.LOSS_FREE)
    model = AtomTransformer(cfg)
    layer = next(m for m in model.modules() if isinstance(m, ExpertFFN))
    seen: list[int] = []
    layer.register_forward_pre_hook(lambda _, args: seen.append(args[0].shape[0]))
    model(WATER_Z, WATER_POS, WATER_MASK)
    assert seen == [3]
