"""Inference time per atom on validation molecules, in total and by component."""

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from sparse_moe_mlip.data.packed import Batch, PackedDataset, stratified_subset
from sparse_moe_mlip.model import AtomTransformer
from sparse_moe_mlip.model.moe import ExpertFFN
from sparse_moe_mlip.model.precision import Precision, precision_context
from sparse_moe_mlip.model.transformer import GLOBAL_TOKENS
from sparse_moe_mlip.train.config import RunConfig

BUDGETS = (8192, 16384, 32768, 65536, 131072, 262144)


def pack(natoms: np.ndarray, budget: int) -> list[list[int]]:
    """Group molecules, sorted by size, into padded batches of at most `budget` tokens.

    A batch's token count is its number of molecules times the token count of its largest
    molecule, including the charge, spin, and register tokens.

    Args:
        natoms: atoms per molecule
        budget: maximum padded tokens per batch

    Returns:
        Molecule indices of each batch

    Examples:
        >>> pack(np.array([1, 1, 1, 7]), 32)
        [[0, 1, 2], [3]]
    """
    out: list[list[int]] = []
    cur: list[int] = []
    for i in np.argsort(natoms, kind="stable").tolist():
        n = int(natoms[i]) + GLOBAL_TOKENS
        if cur and (len(cur) + 1) * n > budget:
            out.append(cur)
            cur = []
        cur.append(i)
    return [*out, cur] if cur else out


@dataclass
class _Recorder:
    """CUDA events at component boundaries during one instrumented pass."""

    events: list[tuple[str, torch.cuda.Event]] = field(default_factory=list)

    def mark(self, tag: str) -> None:
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.events.append((tag, event))

    def components(self) -> dict[str, float]:
        """Milliseconds in attention, routing, and experts, summed over every block and batch.

        Attention runs from a block's start to its feed-forward layer (norms, projections,
        attention); routing is the expert assignment; experts are the feed-forward matrix
        multiplications, including dispatch and gather.
        """
        out = {"attention": 0.0, "routing": 0.0, "experts": 0.0}
        last: dict[str, torch.cuda.Event] = {}
        for tag, event in self.events:
            if tag == "ffn_start" and "block_start" in last:
                out["attention"] += last.pop("block_start").elapsed_time(event)
            elif tag == "routed":
                out["routing"] += last["ffn_start"].elapsed_time(event)
            elif tag == "ffn_end":
                out["experts"] += last["routed"].elapsed_time(event)
            last[tag] = event
        return out


def _instrument(model: AtomTransformer, rec: _Recorder) -> Callable[[], None]:
    """Record component boundaries in every block; returns a function that undoes it."""
    handles = []
    ffns = [m for m in model.modules() if isinstance(m, ExpertFFN)]
    for blk in model.blocks:
        handles.append(blk.register_forward_pre_hook(lambda *_: rec.mark("block_start")))
    for ffn in ffns:
        handles.append(ffn.register_forward_pre_hook(lambda *_: rec.mark("ffn_start")))
        handles.append(ffn.register_forward_hook(lambda *_: rec.mark("ffn_end")))

        def assign(x: Tensor, z: Tensor, ffn: ExpertFFN = ffn) -> tuple[Tensor, Tensor | None]:
            out = ExpertFFN.assign(ffn, x, z)
            rec.mark("routed")
            return out

        ffn.assign = assign  # ty: ignore[invalid-assignment]

    def undo() -> None:
        for h in handles:
            h.remove()
        for ffn in ffns:
            del ffn.assign

    return undo


def _run(model: nn.Module, batches: list[Batch], precision: Precision) -> None:
    with torch.no_grad(), precision_context(precision, "cuda"):
        for b in batches:
            model(b.z, b.pos, b.mask, b.charge, b.spin)


def _seconds(model: nn.Module, batches: list[Batch], precision: Precision, repeats: int) -> float:
    _run(model, batches, precision)  # warm-up
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        _run(model, batches, precision)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def benchmark(
    val: Path,
    models: dict[str, Path],
    *,
    molecules: int = 4096,
    budgets: tuple[int, ...] = BUDGETS,
    precision: Precision = Precision.TF32,
    repeats: int = 3,
) -> dict[str, Any]:
    """Time each model's forward pass over the same validation molecules at every batch size.

    A source-stratified sample of molecules is packed into padded batches at each token budget
    and copied to the GPU before timing. Each measurement is one warm-up pass followed by
    `repeats` timed passes, of which the median is reported as microseconds per real atom. At
    the fastest budget, a separate instrumented pass splits the time into attention, routing,
    experts, and everything else (embedding, scatter, heads).

    Args:
        val: packed validation set
        models: name to run directory holding `config.yaml` and, optionally, `best.pt`
            (random weights otherwise)
        molecules: molecules to sample
        budgets: maximum padded tokens per batch to test
        precision: precision of the forward passes
        repeats: timed passes per measurement

    Returns:
        Timings per model and budget, with the fastest budget marked and broken down
    """
    device = torch.device("cuda")
    ds = PackedDataset(val)
    idx = np.asarray(stratified_subset(ds, molecules, seed=1))
    natoms = ds.natoms[idx]
    atoms = int(natoms.sum())
    cached = {
        budget: [ds.batch(idx[group].tolist()).to(device) for group in pack(natoms, budget)]
        for budget in budgets
    }
    timed: dict[str, dict[str, Any]] = {}
    result = {
        "gpu": torch.cuda.get_device_name(),
        "precision": str(precision),
        "molecules": len(idx),
        "atoms": atoms,
        "models": timed,
    }
    for name, run_dir in models.items():
        cfg = RunConfig.from_yaml(run_dir / "config.yaml")
        model = AtomTransformer(cfg.model.build())
        trained = (run_dir / "best.pt").exists()
        if trained:
            state = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
            model.load_state_dict(state["model"])
        model = model.to(device).eval()
        total, active = model.parameter_counts()
        rows: list[dict[str, Any]] = []
        for budget, batches in cached.items():
            try:
                seconds = _seconds(model, batches, precision, repeats)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                rows.append({"budget": budget, "oom": True})
                continue
            rows.append(
                {
                    "budget": budget,
                    "batches": len(batches),
                    "seconds": seconds,
                    "us_per_atom": 1e6 * seconds / atoms,
                }
            )
            print(name, rows[-1], flush=True)
        best = min((r for r in rows if not r.get("oom")), key=lambda r: r["us_per_atom"])
        best["best"] = True
        rec = _Recorder()
        undo = _instrument(model, rec)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start.record()
        _run(model, cached[best["budget"]], precision)
        end.record()
        torch.cuda.synchronize()
        undo()
        total_ms = start.elapsed_time(end)
        parts = rec.components()
        parts["other"] = total_ms - sum(parts.values())
        best["breakdown_us_per_atom"] = {k: 1e3 * v / atoms for k, v in parts.items()}
        timed[name] = {
            "run_dir": str(run_dir),
            "trained": trained,
            "total_params": total,
            "active_params": active,
            "timings": rows,
        }
        del model
        torch.cuda.empty_cache()
    return result
