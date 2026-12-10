"""Evaluation of a checkpoint on a full validation set, split into shards across GPUs or jobs."""

import json
from pathlib import Path

import numpy as np
import torch

from sparse_moe_mlip.data.packed import PackedDataset
from sparse_moe_mlip.data.reference import EnergyReference
from sparse_moe_mlip.eval.metrics import GROUPS, GroupErrors, charge_spin_group
from sparse_moe_mlip.model import AtomTransformer
from sparse_moe_mlip.model.precision import Precision, precision_context
from sparse_moe_mlip.train.config import RunConfig

# Molecules per contiguous block; blocks are dealt round-robin to shards.
BLOCK = 4096
RESULT = "result.json"


def shard_path(out_dir: Path, shard: int, shards: int) -> Path:
    """Return the file holding one shard's error sums.

    Args:
        out_dir: evaluation output directory
        shard: shard index
        shards: number of shards

    Returns:
        Shard file

    Examples:
        >>> shard_path(Path("out"), 3, 16).name
        'shard03of16.json'
    """
    return out_dir / f"shard{shard:02d}of{shards:02d}.json"


def evaluate_shard(
    config: Path,
    weights: Path,
    val: Path,
    out_dir: Path,
    *,
    shard: int = 0,
    shards: int = 1,
    precision: Precision = Precision.FP32,
    batch_size: int | None = None,
) -> Path:
    """Evaluate one shard of a validation set and save its raw error sums.

    Saving sums rather than means makes merging shards exact. A shard whose file already exists
    is skipped, so interrupted jobs can simply be rerun.

    Args:
        config: run configuration of the model
        weights: checkpoint
        val: packed validation set
        out_dir: output directory
        shard: shard index
        shards: number of shards
        precision: precision of the forward passes
        batch_size: molecules per batch (default: the run's validation batch size)

    Returns:
        Shard file
    """
    out = shard_path(out_dir, shard, shards)
    if out.exists():
        print(f"{out} exists, skipping")
        return out
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = RunConfig.from_yaml(config)
    model = AtomTransformer(cfg.model.build())
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)["model"])
    model = model.to(device).eval()
    ds = PackedDataset(val)
    offset = EnergyReference.load(
        cfg.data.reference or cfg.run.out_dir / "reference.json"
    ).baseline(ds)
    bs = batch_size or cfg.data.val_batch_size
    by_state, by_source = GroupErrors(GROUPS), GroupErrors(ds.sources)
    n = 0
    with torch.no_grad():
        for start in range(shard * BLOCK, len(ds), shards * BLOCK):
            stop = min(start + BLOCK, len(ds))
            for i in range(start, stop, bs):
                b = ds.batch(range(i, min(i + bs, stop)), offset).to(device)
                with precision_context(precision, device.type):
                    energy, forces = model(b.z, b.pos, b.mask, b.charge, b.spin)
                by_state.add(charge_spin_group(b.charge, b.spin), b, energy, forces)
                by_source.add(b.source, b, energy, forces)
                n += len(b.z)
            force = by_state.summary(energies=False)["force_mae"]
            print(f"block {start}: {n} molecules, force MAE {force:.2f} meV/Å", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    row = {
        "config": str(config),
        "weights": str(weights),
        "val": str(val),
        "precision": str(precision),
        "molecules": n,
        "groups": list(GROUPS),
        "sources": list(ds.sources),
        "state": by_state.sums.tolist(),
        "source": by_source.sums.tolist(),
    }
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(row))
    tmp.replace(out)
    return out


def merge_shards(out_dir: Path) -> dict[str, object]:
    """Combine every shard's error sums into the final errors and write `result.json`.

    Args:
        out_dir: evaluation output directory

    Returns:
        Overall and per-group errors, with per-source errors under `by_source`

    Raises:
        FileNotFoundError: a shard is missing
    """
    files = sorted(out_dir.glob("shard*of*.json"))
    if not files:
        raise FileNotFoundError(f"no shards in {out_dir}")
    shards = int(files[0].stem.split("of")[1])
    if len(files) != shards:
        raise FileNotFoundError(f"{len(files)} of {shards} shards in {out_dir}")
    rows = [json.loads(f.read_text()) for f in files]
    by_state, by_source = GroupErrors(rows[0]["groups"]), GroupErrors(rows[0]["sources"])
    by_state.sums = torch.tensor(np.sum([r["state"] for r in rows], axis=0))
    by_source.sums = torch.tensor(np.sum([r["source"] for r in rows], axis=0))
    result: dict[str, object] = {
        "molecules": sum(r["molecules"] for r in rows),
        "weights": rows[0]["weights"],
        "precision": rows[0]["precision"],
        **by_state.summary(energies=True),
        "by_source": by_source.summary(energies=True),
    }
    (out_dir / RESULT).write_text(json.dumps(result, indent=1))
    return result
