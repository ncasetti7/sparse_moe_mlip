"""Muon (Jordan et al., 2024) for weight matrices, with AdamW for the remaining parameters."""

from collections.abc import Iterable
from typing import Any

import torch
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


class MuonAdamW(torch.optim.Optimizer):
    """Muon for groups with `muon: True`, AdamW for the others.

    Muon groups hold matrices stored as (out, in), like `nn.Linear` weights, or with
    `in_out: True` as (..., in, out), like stacked expert weights; each matrix is orthogonalized
    on its own and its update scaled by sqrt(max(1, out / in)), as in the reference
    implementation. Every group keeps its starting learning rate as `base_lr`.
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
        groups = [{"muon": False, "in_out": False, **g, "base_lr": g["lr"]} for g in groups]
        super().__init__(groups, {"momentum": momentum, "betas": betas, "eps": eps})
        self.ns_steps = ns_steps

    @torch.no_grad()
    def step(self, closure: None = None) -> None:  # ty: ignore[invalid-method-override]
        """Take one optimization step."""
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    (self._muon if group["muon"] else self._adamw)(p, group)

    def _muon(self, p: Tensor, group: dict[str, Any]) -> None:
        state = self.state[p]
        if not state:
            state["momentum"] = torch.zeros_like(p)
        buf, mu, grad = state["momentum"], group["momentum"], p.grad
        assert grad is not None
        buf.lerp_(grad, 1 - mu)
        update = orthogonalize(grad.lerp(buf, mu), self.ns_steps)
        fan_in, fan_out = p.shape[-2:] if group["in_out"] else p.shape[-2:][::-1]
        p.mul_(1 - group["lr"] * group["weight_decay"])
        p.add_(update.to(p.dtype), alpha=-group["lr"] * max(1.0, fan_out / fan_in) ** 0.5)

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
