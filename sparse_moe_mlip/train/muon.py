"""Muon (Jordan et al., 2024) for weight matrices, with AdamW for the remaining parameters."""

from collections.abc import Iterable
from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor

# Quintic Newton-Schulz coefficients of the reference implementation.
NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)


def orthogonalize(g: Tensor, steps: int = 5) -> Tensor:
    """Push the singular values of a matrix, or of each matrix in a stack, toward one.

    The reference coefficients trade exactness for speed: singular values land near 0.7-1.2.

    Args:
        g: matrices, shape (..., rows, cols)
        steps: Newton-Schulz iterations

    Returns:
        Orthogonalized matrices in bf16, same shape

    Examples:
        >>> sv = torch.linalg.svdvals(orthogonalize(torch.randn(2, 8, 4)).float())
        >>> bool(sv.min() > 0.5 and sv.max() < 1.5)
        True
    """
    a, b, c = NS_COEFFICIENTS
    x = g.bfloat16()
    tall = x.shape[-2] > x.shape[-1]
    if tall:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        gram = x @ x.mT
        x = a * x + (b * gram + c * gram @ gram) @ x
    return x.mT if tall else x


def balance(sizes: list[int], ranks: int) -> list[int]:
    """Assign items to ranks, largest first, each to the least-loaded rank.

    Args:
        sizes: work per item
        ranks: number of ranks

    Returns:
        Owning rank of each item, in input order

    Examples:
        >>> balance([1, 5, 2, 4], 2)
        [0, 0, 1, 1]
    """
    load, owner = [0] * ranks, [0] * len(sizes)
    for i in sorted(range(len(sizes)), key=lambda i: -sizes[i]):
        r = min(range(ranks), key=load.__getitem__)
        owner[i], load[r] = r, load[r] + sizes[i]
    return owner


class MuonAdamW(torch.optim.Optimizer):
    """Muon for groups with `muon: True`, AdamW for the others.

    Muon groups hold matrices stored as (out, in), like `nn.Linear` weights, or with
    `in_out: True` as (..., in, out), like stacked expert weights. `split: n` cuts each matrix's
    output dimension into `n` equal blocks orthogonalized separately, for fused projections.
    Each block's update is scaled by sqrt(max(1, out / in)), as in the reference implementation,
    or with `moonlight: True` by 0.2 sqrt(max(out, in)), as in Moonlight-style kernels. Every
    group keeps its starting learning rate as `base_lr`.

    Orthogonalization costs grow with total, not active, parameters, so under data parallelism
    each rank orthogonalizes a balanced share of the matrices and broadcasts the updates;
    momentum stays on every rank, so any rank's state is a complete checkpoint.
    """

    def __init__(
        self,
        groups: Iterable[dict[str, Any]],
        *,
        momentum: float = 0.95,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        ns_steps: int = 5,
    ) -> None:
        """Initialize from parameter groups, each with `params`, `lr`, and `weight_decay`.

        Args:
            groups: parameter groups; Muon groups set `muon: True` and may set `in_out: True`
            momentum: Muon momentum (Nesterov)
            betas: AdamW moment decays
            eps: AdamW denominator offset
            ns_steps: Newton-Schulz iterations
        """
        defaults = {"muon": False, "in_out": False, "split": 1, "moonlight": False}
        groups = [{**defaults, **g, "base_lr": g["lr"]} for g in groups]
        super().__init__(groups, {"momentum": momentum, "betas": betas, "eps": eps})
        self.ns_steps = ns_steps

    @torch.no_grad()
    def step(self, closure: None = None) -> None:  # ty: ignore[invalid-method-override]
        """Take one optimization step."""
        world = dist.get_world_size() if dist.is_initialized() else 1
        rank = dist.get_rank() if world > 1 else 0
        muon = []
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                if group["muon"]:
                    muon.append((p, group, self._momentum(p, group)))
                else:
                    self._adamw(p, group)
        owners = balance([p.numel() for p, _, _ in muon], world)
        updates = [
            self._direction(g, group)
            if owner == rank
            else torch.empty_like(g, dtype=torch.bfloat16)
            for (_, group, g), owner in zip(muon, owners, strict=True)
        ]
        for (p, group, _), owner, update in zip(muon, owners, updates, strict=True):
            if world > 1:
                dist.broadcast(update, src=owner)
            fan_in, fan_out = p.shape[-2:] if group["in_out"] else p.shape[-2:][::-1]
            fan_out //= group.get("split", 1)
            if group.get("moonlight", False):
                scale = 0.2 * max(fan_in, fan_out) ** 0.5
            else:
                scale = max(1.0, fan_out / fan_in) ** 0.5
            p.mul_(1 - group["lr"] * group["weight_decay"])
            p.add_(update.to(p.dtype), alpha=-group["lr"] * scale)

    def _direction(self, g: Tensor, group: dict[str, Any]) -> Tensor:
        out_dim = -1 if group["in_out"] else -2
        blocks = g.chunk(group.get("split", 1), dim=out_dim)
        return torch.cat([orthogonalize(b, self.ns_steps) for b in blocks], dim=out_dim)

    def _momentum(self, p: Tensor, group: dict[str, Any]) -> Tensor:
        state = self.state[p]
        if not state:
            state["momentum"] = torch.zeros_like(p)
        buf, mu, grad = state["momentum"], group["momentum"], p.grad
        assert grad is not None
        buf.lerp_(grad, 1 - mu)
        return grad.lerp(buf, mu)

    def _adamw(self, p: Tensor, group: dict[str, Any]) -> None:
        state = self.state[p]
        if not state:
            state["step"] = 0
            state["exp_avg"] = torch.zeros_like(p)
            state["exp_avg_sq"] = torch.zeros_like(p)
        (b1, b2), grad = group["betas"], p.grad
        assert grad is not None
        state["step"] += 1
        state["exp_avg"].lerp_(grad, 1 - b1)
        state["exp_avg_sq"].mul_(b2).addcmul_(grad, grad, value=1 - b2)
        t = state["step"]
        denom = (state["exp_avg_sq"] / (1 - b2**t)).sqrt_().add_(group["eps"])
        p.mul_(1 - group["lr"] * group["weight_decay"])
        p.addcdiv_(state["exp_avg"], denom, value=-group["lr"] / (1 - b1**t))
