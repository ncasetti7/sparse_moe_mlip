"""Tests for scripts/upcycle.py: plain and Drop-Upcycling conversion of a dense checkpoint."""

import importlib.util
from pathlib import Path

import torch
from pytest import approx, mark

from sparse_moe_mlip.model import AtomTransformer, ModelConfig
from sparse_moe_mlip.model.transformer import BlockStyle, ChargeSpin

_spec = importlib.util.spec_from_file_location(
    "upcycle", Path(__file__).parents[1] / "scripts" / "upcycle.py"
)
assert _spec is not None
assert _spec.loader is not None
upcycle_script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(upcycle_script)


def _states(gated: bool) -> tuple[dict, dict]:
    torch.manual_seed(0)

    def model(experts: int) -> dict:
        cfg = ModelConfig(
            d=32,
            heads=2,
            layers=2,
            experts=experts,
            charge_spin=ChargeSpin.NONE,
            block=BlockStyle.LLAMA if gated else BlockStyle.CLASSIC,
            bias=True,
            ffn_matched=False,
        )
        return AtomTransformer(cfg).state_dict()

    return model(1), model(4)


@mark.parametrize("gated", [False, True])
def test_drop_zero_is_plain_upcycling(gated: bool) -> None:
    """With no drop every expert is still an exact copy of the dense layer."""
    dense, moe = _states(gated)
    plain = upcycle_script.upcycle(dense, moe, "element")
    dropped = upcycle_script.drop_upcycle(
        upcycle_script.upcycle(dense, moe, "element"), 0.0, seed=1
    )
    assert all(torch.equal(plain[k], dropped[k]) for k in plain)


@mark.parametrize("gated", [False, True])
def test_drop_redraws_a_different_half_of_each_expert(gated: bool) -> None:
    """Each expert re-draws `rate` of its neurons, a different set per expert.

    The same neurons change in W1 (both SwiGLU halves) and W2; the rest keep the dense values.
    """
    dense, moe = _states(gated)
    out = upcycle_script.drop_upcycle(upcycle_script.upcycle(dense, moe, "element"), 0.5)
    w1, w2, ref1, ref2 = (
        out["blocks.0.ffn.W1"],
        out["blocks.0.ffn.W2"],
        dense["blocks.0.ffn.W1"][0],
        dense["blocks.0.ffn.W2"][0],
    )
    d_ff = w2.shape[1]
    sets = []
    for k in range(w2.shape[0]):
        changed = (w2[k] != ref2).any(dim=1)
        assert int(changed.sum()) == d_ff // 2
        for h in range(w1.shape[-1] // d_ff):
            part = w1[k][:, h * d_ff : (h + 1) * d_ff]
            assert torch.equal((part != ref1[:, h * d_ff : (h + 1) * d_ff]).any(dim=0), changed)
        sets.append(changed)
    assert len({tuple(s.tolist()) for s in sets}) == len(sets)
    redrawn = w2[0][sets[0]]
    assert redrawn.std().item() == approx(ref2.std().item(), rel=0.2)


def test_drop_leaves_shared_weights_alone() -> None:
    """Attention and other shared tensors stay exactly as in the dense model."""
    dense, moe = _states(True)
    out = upcycle_script.drop_upcycle(upcycle_script.upcycle(dense, moe, "element"), 0.5)
    shared = [k for k in out if ".ffn." not in k and k in dense and out[k].shape == dense[k].shape]
    assert shared
    assert all(torch.equal(out[k], dense[k]) for k in shared)
