"""Sparse upcycling: build a K-expert checkpoint from a dense (`experts: 1`) checkpoint.

Shapes come from a template checkpoint of the target model (any checkpoint of the same config).
Tensors of equal shape are copied; expert tensors with leading dimension 1 in the source and K in
the target are repeated, so every expert starts as the dense feed-forward layer. Target-only
tensors (router gate and balancing bias) are zeroed for loss-free routing. With `--gate sigmoid`
the chosen affinity is then exactly 0.5, so W2 and b2 are doubled to reproduce the dense output;
`--gate sigmoid_unit` (output weight one) and element routing need no rescaling. Check the result
with `smm eval`: the upcycled checkpoint must match the dense one exactly.

`--drop r` applies Drop-Upcycling (Nakamura et al., arXiv 2502.19261) to break the symmetry between
the copies: in every expert of every layer, an independent random fraction `r` of hidden neurons
(SwiGLU gate and value columns of W1 and their biases, and rows of W2) is re-drawn from a normal
distribution with the mean and standard deviation of the dense weights of that kind. The other
neurons keep the dense values. With `--drop 0` the result is plain upcycling.

Usage:
    python scripts/upcycle.py DENSE.pt TEMPLATE.pt OUT.pt --gate {element,sigmoid,sigmoid_unit}
        [--drop R] [--seed S]
"""

import argparse

import torch
from torch import Tensor

GATE_KEYS = ("ffn.gate.weight", "ffn.gate.bias", "ffn.ebias")
OUTPUT_KEYS = ("ffn.W2", "ffn.b2")


def upcycle(src: dict[str, Tensor], template: dict[str, Tensor], gate: str) -> dict[str, Tensor]:
    """Fill the template's tensors from the dense state dict.

    Args:
        src: dense model state dict
        template: state dict of the target MoE model, for keys and shapes
        gate: `element`, `sigmoid`, or `sigmoid_unit`

    Returns:
        Upcycled state dict with the template's keys

    Raises:
        SystemExit: if a shared tensor has an incompatible shape
    """
    out = {}
    for k, t in template.items():
        s = src.get(k)
        if s is None:
            out[k] = t.clone()
        elif s.shape == t.shape:
            out[k] = s.clone()
        elif s.ndim == t.ndim and s.shape[0] == 1 and s.shape[1:] == t.shape[1:]:
            out[k] = s.repeat(t.shape[0], *([1] * (s.ndim - 1)))
        else:
            raise SystemExit(f"shape mismatch {k}: {tuple(s.shape)} vs {tuple(t.shape)}")
        if gate != "element" and k.endswith(GATE_KEYS):
            out[k].zero_()
        if gate == "sigmoid" and k.endswith(OUTPUT_KEYS) and out[k].shape[0] > 1:
            out[k].mul_(2.0)
    return out


def _redraw(t: Tensor, idx: Tensor, dim: int, like: Tensor, gen: torch.Generator) -> None:
    """Overwrite slices `idx` of `t` along `dim` with normal draws matching `like`'s statistics."""
    shape = list(t.shape)
    shape[dim] = len(idx)
    mean, std = like.float().mean(), like.float().std()
    draw = torch.randn(shape, generator=gen) * std + mean
    t.index_copy_(dim, idx, draw.to(t.dtype))


def drop_upcycle(state: dict[str, Tensor], rate: float, seed: int = 0) -> dict[str, Tensor]:
    """Re-draw a random fraction of each expert's hidden neurons, in place.

    Args:
        state: upcycled state dict whose routed experts are still identical copies
        rate: fraction of hidden neurons re-drawn in each expert
        seed: random seed

    Returns:
        The same state dict

    Examples:
        >>> w1, w2 = torch.randn(1, 3, 8).repeat(2, 1, 1), torch.randn(1, 4, 3).repeat(2, 1, 1)
        >>> s = {"blocks.0.ffn.W1": w1, "blocks.0.ffn.W2": w2.clone()}
        >>> s = drop_upcycle(s, 0.5)
        >>> [int((s["blocks.0.ffn.W2"][k] != w2[k]).any(dim=1).sum()) for k in range(2)]
        [2, 2]
    """
    gen = torch.Generator().manual_seed(seed)
    for key in sorted(k for k in state if k.endswith("ffn.W1")):
        w1, w2 = state[key], state[key[: -len("W1")] + "W2"]
        b1 = state.get(key[: -len("W1")] + "b1")
        experts, d_ff = w2.shape[0], w2.shape[1]
        if experts < 2 or rate == 0:
            continue
        halves = w1.shape[-1] // d_ff
        dense_w1, dense_w2 = w1[0].clone(), w2[0].clone()
        dense_b1 = None if b1 is None else b1[0].clone()
        n = round(rate * d_ff)
        for k in range(experts):
            idx = torch.randperm(d_ff, generator=gen)[:n].sort().values
            for h in range(halves):
                part = slice(h * d_ff, (h + 1) * d_ff)
                _redraw(w1[k], idx + h * d_ff, 1, dense_w1[:, part], gen)
                if b1 is not None and dense_b1 is not None:
                    _redraw(b1[k], idx + h * d_ff, 0, dense_b1[part], gen)
            _redraw(w2[k], idx, 0, dense_w2, gen)
    return state


def main() -> None:
    """Upcycle a dense checkpoint from the command line."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("dense")
    p.add_argument("template")
    p.add_argument("out")
    p.add_argument("--gate", choices=["element", "sigmoid", "sigmoid_unit"], required=True)
    p.add_argument("--drop", type=float, default=0.0, help="fraction of neurons re-drawn")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if not 0 <= args.drop <= 1:
        raise SystemExit("--drop must be in [0, 1]")
    src = torch.load(args.dense, map_location="cpu", weights_only=True)["model"]
    template = torch.load(args.template, map_location="cpu", weights_only=True)["model"]
    state = drop_upcycle(upcycle(src, template, args.gate), args.drop, args.seed)
    torch.save({"model": state}, args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
