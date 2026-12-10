"""Dense-to-MoE conversion: split each feed-forward layer of a trained dense model into experts.

Blocks are converted in order, first to last, so each layer is fitted to the inputs it receives
once the preceding layers are converted. For each block:

1. Run the block over cached calibration representations and collect its feed-forward inputs,
   capped per element group so abundant elements do not dominate; 15% are held out.
2. Take the dense layer's outputs on those inputs as regression targets.
3. Assign atoms to experts by element group (element routing), or by k-means clustering of the
   inputs and a linear router fitted to the clusters (loss-free routing). The router is scaled
   so the median chosen logit is 3 (affinity ~0.95), since the expert output is multiplied by it.
4. Initialize each expert from the dense layer's most active hidden units on its atoms, fit its
   output layer by ridge regression (penalty chosen on held-out atoms), then distill all of its
   weights to the dense outputs with Adam, keeping the best held-out step.
5. Insert the converted layer and propagate the cached representations through the block.
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn.functional import cross_entropy, silu

from sparse_moe_mlip.data.packed import PackedDataset, stratified_subset
from sparse_moe_mlip.model import AtomTransformer, Routing
from sparse_moe_mlip.model.moe import ExpertFFN
from sparse_moe_mlip.train.config import RunConfig

HOLDOUT = 0.15
CALIBRATION_BATCH = 32
RIDGE = (1e-3, 1e-2, 1e-1, 1.0)
# Router logit of the median chosen expert after scaling: sigmoid(3) ~ 0.95.
ROUTER_LOGIT = 3.0


def _hidden(x: Tensor, w1: Tensor, b1: Tensor) -> Tensor:
    gate, value = (x @ w1 + b1).chunk(2, dim=-1)
    return silu(gate) * value


def relative_error(pred: Tensor, target: Tensor) -> float:
    """Return the squared error relative to the target's squared norm.

    Args:
        pred: predictions
        target: targets

    Returns:
        sum((pred - target)²) / sum(target²)

    Examples:
        >>> relative_error(torch.tensor([1.0, 0.0]), torch.tensor([1.0, 1.0]))
        0.5
    """
    return float(((pred - target) ** 2).sum() / (target**2).sum())


def kmeans(x: Tensor, k: int, seed: int, iters: int = 30) -> Tensor:
    """Cluster rows with k-means, initialized by k-means++.

    Args:
        x: points, shape (n, d)
        k: clusters
        seed: random seed
        iters: Lloyd iterations

    Returns:
        Cluster of each point, shape (n,)
    """
    gen = torch.Generator(device=x.device).manual_seed(seed)
    c = x[torch.randint(len(x), (1,), generator=gen, device=x.device)]
    for _ in range(k - 1):
        d = torch.cdist(x, c).min(1).values ** 2
        c = torch.cat([c, x[torch.multinomial(d / d.sum(), 1, generator=gen)]])
    for _ in range(iters):
        a = torch.cdist(x, c).argmin(1)
        c = torch.stack([x[a == j].mean(0) if (a == j).any() else c[j] for j in range(k)])
    return torch.cdist(x, c).argmin(1)


def fit_router(x: Tensor, labels: Tensor, k: int, steps: int = 500) -> nn.Linear:
    """Fit a linear router to cluster labels by cross-entropy, then scale its logits.

    Args:
        x: inputs, shape (n, d)
        labels: cluster of each input, shape (n,)
        k: experts
        steps: Adam steps

    Returns:
        Router whose median chosen logit is `ROUTER_LOGIT`
    """
    router = nn.Linear(x.shape[1], k).to(x.device)
    opt = torch.optim.Adam(router.parameters(), lr=1e-2)
    for _ in range(steps):
        opt.zero_grad()
        cross_entropy(router(x), labels).backward()
        opt.step()
    with torch.no_grad():
        scale = ROUTER_LOGIT / float(router(x).max(1).values.median().clamp(min=1e-3))
        router.weight.mul_(scale)
        router.bias.mul_(scale)
    return router


def _distill(
    weights: tuple[Tensor, Tensor, Tensor, Tensor],
    train: tuple[Tensor, Tensor, Tensor],
    held: tuple[Tensor, Tensor, Tensor],
    *,
    steps: int = 600,
    batch: int = 4096,
    lr: float = 1e-4,
) -> tuple[float, list[Tensor]]:
    """Fit one expert's weights so expert(x) * affinity matches the dense outputs.

    Args:
        weights: initial W1, b1, W2, b2
        train: training inputs, targets, and affinities
        held: held-out inputs, targets, and affinities
        steps: Adam steps (cosine learning-rate decay)
        batch: atoms per step
        lr: peak learning rate

    Returns:
        Best held-out relative error and the weights that reached it
    """
    ps = [nn.Parameter(t.clone()) for t in weights]
    opt = torch.optim.Adam(ps, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    x, y, a = train
    xv, yv, av = held

    def expert(xx: Tensor, aa: Tensor) -> Tensor:
        return (_hidden(xx, ps[0], ps[1]) @ ps[2] + ps[3]) * aa

    with torch.no_grad():
        best = (relative_error(expert(xv, av), yv), [p.detach().clone() for p in ps])
    gen = torch.Generator(device=x.device).manual_seed(0)
    for s in range(steps):
        i = torch.randint(len(x), (min(batch, len(x)),), generator=gen, device=x.device)
        opt.zero_grad()
        ((expert(x[i], a[i]) - y[i]) ** 2).mean().backward()
        opt.step()
        sched.step()
        if (s + 1) % 50 == 0:
            with torch.no_grad():
                err = relative_error(expert(xv, av), yv)
            if err < best[0]:
                best = (err, [p.detach().clone() for p in ps])
    return best


def _expert(
    k: int,
    labels: Tensor,
    *,
    holdout: Tensor,
    data: tuple[Tensor, Tensor, Tensor],
    dense: tuple[Tensor, Tensor, Tensor, Tensor],
    width: int,
) -> tuple[list[Tensor], dict[str, float]]:
    """Initialize and distill expert `k` from the dense layer `dense` (W1, b1, W2, b2)."""
    x, y, affinity = data
    w1, b1, w2, b2 = dense
    mine = labels == k
    tr, va = mine & ~holdout, mine & holdout
    if tr.sum() < 16 or va.sum() < 4:
        tr = va = mine if mine.sum() else torch.ones_like(mine)
    xt, yt, at = x[tr], y[tr], affinity[tr]
    xv, yv, av = x[va], y[va], affinity[va]
    hidden = w2.shape[0]
    with torch.no_grad():
        act = _hidden(xt, w1, b1)
        top = act.abs().mean(0).topk(width).indices
        cols = torch.cat([top, top + hidden])
        w1k, b1k = w1[:, cols], b1[cols]
        ones_t, ones_v = xt.new_ones(len(xt), 1), xv.new_ones(len(xv), 1)
        ht = torch.cat([act[:, top], ones_t], 1) * at
        hv = torch.cat([_hidden(xv, w1k, b1k), ones_v], 1) * av
        err_top = relative_error(hv[:, :-1] @ w2[top] + av * b2, yv)
        gram, rhs = ht.T @ ht, ht.T @ yt
        ridge: tuple[float, Tensor, float] | None = None
        for lam in RIDGE:
            reg = lam * float(gram.diagonal().mean()) * torch.eye(len(gram), device=x.device)
            w = torch.linalg.solve(gram + reg, rhs)
            err = relative_error(hv @ w, yv)
            if ridge is None or err < ridge[0]:
                ridge = (err, w, lam)
        assert ridge is not None
    err_ridge, w, lam = ridge
    err_distill, weights = _distill((w1k, b1k, w[:-1], w[-1]), (xt, yt, at), (xv, yv, av))
    stats = {
        "train_atoms": int(tr.sum()),
        "heldout_top_units": round(err_top, 4),
        "heldout_ridge": round(err_ridge, 4),
        "heldout_distill": round(err_distill, 4),
        "ridge": lam,
    }
    return weights, stats


def moefy(
    dense_config: Path,
    dense_weights: Path,
    moe_config: Path,
    out: Path,
    *,
    molecules: int = 8192,
    cap: int = 40_000,
    seed: int = 0,
) -> Path:
    """Convert a trained dense model into the MoE model of `moe_config`.

    The MoE configuration sets the number of experts, their width, and the routing; it must match
    the dense model otherwise. Experts may share dense hidden units, so experts times width may
    exceed the dense width. Calibration molecules come from the dense run's training set.

    Args:
        dense_config: run configuration of the dense model
        dense_weights: dense checkpoint
        moe_config: run configuration of the MoE model
        out: converted checkpoint to write (held-out errors go to the same name with `.json`)
        molecules: calibration molecules, stratified by source
        cap: calibration atoms per element group and layer
        seed: random seed

    Returns:
        Converted checkpoint, loadable as `run.init_from` of the MoE run
    """
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dense_cfg = RunConfig.from_yaml(dense_config)
    moe_cfg = RunConfig.from_yaml(moe_config).model
    model = AtomTransformer(dense_cfg.model.build())
    model.load_state_dict(torch.load(dense_weights, map_location="cpu", weights_only=True)["model"])
    model = model.to(device).eval()
    k, width = moe_cfg.experts, moe_cfg.ffn_mult * moe_cfg.d
    groups = ExpertFFN(moe_cfg.d, width, k, routing=moe_cfg.routing).z2e.to(device)
    if moe_cfg.routing == Routing.ELEMENT and int(groups.max()) + 1 < k:
        raise ValueError(f"element routing reaches only {int(groups.max()) + 1} of {k} experts")

    # Residual stream entering the first block, for every calibration batch.
    cache: list[list[Tensor]] = []
    hook = model.blocks[0].register_forward_pre_hook(
        lambda _, args: cache.append([args[0].detach(), args[1], args[3]])
    )
    ds = PackedDataset(dense_cfg.data.train)
    idx = np.sort(stratified_subset(ds, molecules, seed=1))
    with torch.no_grad():
        for start in range(0, len(idx), CALIBRATION_BATCH):
            b = ds.batch(idx[start : start + CALIBRATION_BATCH]).to(device)
            model(b.z, b.pos, b.mask, b.charge, b.spin)
    hook.remove()

    gen = torch.Generator().manual_seed(seed)
    stats = []
    for layer, blk in enumerate(model.blocks):
        dense_ffn = blk.ffn
        assert isinstance(dense_ffn, ExpertFFN)
        w1, b1, w2, b2 = (getattr(dense_ffn, n)[0].detach() for n in ("W1", "b1", "W2", "b2"))
        xs: list[Tensor] = []
        gs: list[Tensor] = []
        counts = np.zeros(k, dtype=int)

        def collect(
            _: nn.Module,
            args: tuple[Tensor, Tensor],
            xs: list[Tensor] = xs,
            gs: list[Tensor] = gs,
            counts: np.ndarray = counts,
        ) -> None:
            x, z = args
            g = groups[z]
            for e in range(k):
                sel = (g == e).nonzero().squeeze(1)
                room = cap - counts[e]
                if room > 0 and len(sel):
                    sel = sel[torch.randperm(len(sel), generator=gen)[:room].to(device)]
                    xs.append(x[sel].detach())
                    gs.append(g[sel])
                    counts[e] += len(sel)

        handle = dense_ffn.register_forward_pre_hook(collect)
        with torch.no_grad():
            for x, mask, z in cache:
                blk(x, mask, mask[:, None, None, :].expand(-1, 1, mask.shape[1], -1), z)
        handle.remove()
        x = torch.cat(xs)
        with torch.no_grad():
            y = torch.cat(
                [_hidden(x[i : i + 8192], w1, b1) @ w2 + b2 for i in range(0, len(x), 8192)]
            )
        holdout = (torch.rand(len(x), generator=gen) < HOLDOUT).to(device)

        ffn = ExpertFFN(moe_cfg.d, width, k, routing=moe_cfg.routing).to(device)
        if moe_cfg.routing == Routing.ELEMENT:
            labels = torch.cat(gs)
            affinity = x.new_ones(len(x), 1)
        else:
            router = fit_router(x[~holdout], kmeans(x[~holdout], k, seed=layer), k)
            with torch.no_grad():
                ffn.gate.load_state_dict(router.state_dict())
                aff = torch.sigmoid(router(x))
            labels = aff.argmax(1)
            affinity = aff.gather(1, labels[:, None])
        layer_stats = []
        experts = []
        for e in range(k):
            weights, s = _expert(
                e,
                labels,
                holdout=holdout,
                data=(x, y, affinity),
                dense=(w1, b1, w2, b2),
                width=width,
            )
            experts.append(weights)
            layer_stats.append(s)
        with torch.no_grad():
            for i, name in enumerate(("W1", "b1", "W2", "b2")):
                getattr(ffn, name).copy_(torch.stack([w[i] for w in experts]))
        blk.ffn = ffn.eval()
        with torch.no_grad():
            for c in cache:
                x_in, mask, z = c
                c[0] = blk(x_in, mask, mask[:, None, None, :].expand(-1, 1, mask.shape[1], -1), z)
        mean = {
            key: float(np.mean([s[key] for s in layer_stats]))
            for key in ("heldout_top_units", "heldout_ridge", "heldout_distill")
        }
        print(f"layer {layer}: held-out relative error {mean}", flush=True)
        stats.append({"layer": layer, "experts": layer_stats})

    converted = AtomTransformer(moe_cfg.build())
    converted.load_state_dict(model.cpu().state_dict())
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": converted.state_dict()}, out)
    out.with_suffix(".json").write_text(json.dumps(stats, indent=1))
    return out
