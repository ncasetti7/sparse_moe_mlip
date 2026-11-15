"""Sparse upcycling: build a K-expert checkpoint from a dense (`experts: 1`) checkpoint.

Shapes come from a template checkpoint of the target model (any checkpoint of the same config).
Tensors of equal shape are copied; expert tensors with leading dimension 1 in the source and K in
the target are repeated, so every expert starts as the dense feed-forward layer. Target-only
tensors (router gate and balancing bias) are zeroed for loss-free routing. With `--gate sigmoid`
the chosen affinity is then exactly 0.5, so W2 and b2 are doubled to reproduce the dense output;
`--gate sigmoid_unit` (output weight one) and element routing need no rescaling. Check the result
with `smm eval`: the upcycled checkpoint must match the dense one exactly.

Usage:
    python scripts/upcycle.py DENSE.pt TEMPLATE.pt OUT.pt --gate {element,sigmoid,sigmoid_unit}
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


def main() -> None:
    """Upcycle a dense checkpoint from the command line."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("dense")
    p.add_argument("template")
    p.add_argument("out")
    p.add_argument("--gate", choices=["element", "sigmoid", "sigmoid_unit"], required=True)
    args = p.parse_args()
    src = torch.load(args.dense, map_location="cpu", weights_only=True)["model"]
    template = torch.load(args.template, map_location="cpu", weights_only=True)["model"]
    torch.save({"model": upcycle(src, template, args.gate)}, args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
