"""Measure how far upcycled experts have moved from their dense starting point and from each other.

For every routed feed-forward weight (`blocks.<i>.ffn.W1` / `W2` with more than one expert) this
prints, per layer, each expert's relative distance from the dense layer, ||W_k - W_dense|| /
||W_dense||, and the mean relative distance between pairs of experts. Experts that stay near 0
on both are still copies of the dense layer, so the extra capacity is unused.

Usage:
    python scripts/expert_divergence.py MOE.pt DENSE.pt
"""

import argparse
import re
from itertools import combinations

import torch
from torch import Tensor

ROUTED = re.compile(r"blocks\.(\d+)\.ffn\.(W1|W2)$")


def divergence(
    moe: dict[str, Tensor], dense: dict[str, Tensor]
) -> list[tuple[str, list[float], float]]:
    """Distances of each routed expert weight from the dense weight and between experts.

    Args:
        moe: MoE model state dict
        dense: dense model state dict (`experts: 1`) the MoE was upcycled from

    Returns:
        (name, relative distance of each expert from the dense weight, mean pairwise relative
        distance between experts) for each routed weight, in layer order

    Examples:
        >>> w = torch.ones(1, 2, 2)
        >>> divergence({"blocks.0.ffn.W1": torch.cat([w, 2 * w])}, {"blocks.0.ffn.W1": w})
        [('blocks.0.ffn.W1', [0.0, 1.0], 1.0)]
    """
    rows = []
    for name in sorted(moe, key=lambda k: (len(k), k)):
        w = moe[name]
        if not ROUTED.search(name) or w.shape[0] < 2:
            continue
        ref = dense[name][0].float()
        scale = ref.norm().item()
        experts = [w[k].float() for k in range(w.shape[0])]
        to_dense = [(e - ref).norm().item() / scale for e in experts]
        pairs = [(a - b).norm().item() / scale for a, b in combinations(experts, 2)]
        rows.append((name, to_dense, sum(pairs) / len(pairs)))
    return rows


def main() -> None:
    """Print the divergence table for one MoE checkpoint."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("moe")
    p.add_argument("dense")
    args = p.parse_args()
    moe = torch.load(args.moe, map_location="cpu", weights_only=True)["model"]
    dense = torch.load(args.dense, map_location="cpu", weights_only=True)["model"]
    print(f"{'weight':<20} {'from dense: mean':>17} {'max':>7} {'between experts':>16}")
    for name, to_dense, between in divergence(moe, dense):
        mean = sum(to_dense) / len(to_dense)
        print(f"{name:<20} {mean:>17.4f} {max(to_dense):>7.4f} {between:>16.4f}")


if __name__ == "__main__":
    main()
