"""Command-line interface: `smm train|status|restart|reference|subset|eval|bench`."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from sparse_moe_mlip.bench.timing import (
    PRODUCTION,
    dense_equivalent,
    synthetic_batch,
    time_inference,
    time_training_step,
)
from sparse_moe_mlip.data.packed import PackedDataset, stratified_subset, write_packed
from sparse_moe_mlip.data.reference import EnergyReference, fit_reference
from sparse_moe_mlip.eval.metrics import evaluate
from sparse_moe_mlip.model import AtomTransformer
from sparse_moe_mlip.train import checkpoint
from sparse_moe_mlip.train.config import Precision, RunConfig
from sparse_moe_mlip.train.trainer import LAST, RESTART, train

# Exit code of `smm status` while a run is unfinished, so job scripts can resubmit.
UNFINISHED = 3


def _run_dir(run: Path) -> Path:
    return RunConfig.from_yaml(run).run.out_dir if run.is_file() else run


def _eval(
    config: Path, weights: Path, split: str | None, precision: Precision | None
) -> dict[str, float]:
    cfg = RunConfig.from_yaml(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = split or cfg.data.primary_val
    sets = {"train": cfg.data.train, **cfg.data.val}
    if split not in sets:
        raise SystemExit(f"unknown split {split!r}; choose from {', '.join(sets)}")
    ds = PackedDataset(sets[split])
    ref_path = cfg.data.reference or cfg.run.out_dir / "reference.json"
    offset = EnergyReference.load(ref_path).baseline(ds)
    model = AtomTransformer(cfg.model.build()).to(device)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)["model"])
    bs = cfg.data.val_batch_size
    batches = (ds.batch(range(i, min(i + bs, len(ds))), offset) for i in range(0, len(ds), bs))
    precision = precision or cfg.run.eval_precision
    return evaluate(model, batches, device, precision=precision, sources=ds.sources)


def _bench(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch = synthetic_batch(args.molecules, args.atoms, device)
    for experts in args.experts:
        cfg = replace(
            PRODUCTION,
            d=args.d,
            experts=experts,
            ffn_mult=args.ffn_mult,
            layers=args.layers,
            heads=args.heads,
            direct_forces=not args.conservative,
        )
        row: dict[str, float | int | str] = {"d": args.d, "experts": experts, "device": str(device)}
        row["precision"] = str(args.precision) + ("-cast" if args.cast else "")
        if args.kind == "train":
            t = time_training_step(cfg, batch, precision=args.precision)
            row |= {"total": t.total_params, "active": t.active_params, "ms_step": t.ms}
            row["peak_gb"] = t.peak_gb
            row["gpu_h_per_4m_epoch"] = t.gpu_hours_per_4m_epoch
        else:
            kw = {"precision": args.precision, "cast": args.cast}
            moe = time_inference(cfg, batch, **kw)
            dense = time_inference(dense_equivalent(cfg), batch, **kw)
            row |= {"total": moe.total_params, "active": moe.active_params}
            row |= {"ms_moe": moe.ms, "ms_dense": dense.ms, "speedup": dense.ms / moe.ms}
        print(json.dumps(row), flush=True)


def main(argv: list[str] | None = None) -> None:
    """Parse arguments and run the requested command.

    Args:
        argv: command-line arguments (defaults to `sys.argv`)
    """
    parser = argparse.ArgumentParser(prog="smm", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p_train = sub.add_parser("train", help="train (or resume) a run from a YAML config")
    p_train.add_argument("config", type=Path)
    p_train.add_argument("--max-hours", type=float, help="stop and checkpoint after this long")
    p_status = sub.add_parser("status", help=f"exit {UNFINISHED} if a run is unfinished")
    p_status.add_argument("run", type=Path, help="run directory or its YAML config")
    p_restart = sub.add_parser(
        "restart", help="rewind a stopped run to its last checkpoint at half the learning rate"
    )
    p_restart.add_argument("run", type=Path, help="run directory or its YAML config")
    p_ref = sub.add_parser("reference", help="fit charge/spin-aware reference energies")
    p_ref.add_argument("train", type=Path, help="packed training dataset")
    p_ref.add_argument("out", type=Path, help="output JSON")
    p_sub = sub.add_parser("subset", help="write a source-stratified random subset")
    p_sub.add_argument("source", type=Path, help="packed dataset")
    p_sub.add_argument("out", type=Path, help="packed dataset directory to create")
    p_sub.add_argument("--n", type=int, required=True, help="molecules to keep")
    p_sub.add_argument("--seed", type=int, default=0)
    p_eval = sub.add_parser("eval", help="evaluate a checkpoint")
    p_eval.add_argument("config", type=Path)
    p_eval.add_argument("checkpoint", type=Path)
    p_eval.add_argument("--split", help="'train' or a validation set name (default: the first)")
    p_eval.add_argument(
        "--precision",
        type=Precision,
        choices=list(Precision),
        help="forward-pass precision (default: the run's validation precision)",
    )
    p_bench = sub.add_parser("bench", help="time training steps or inference (production size)")
    p_bench.add_argument("kind", choices=["train", "speedup"])
    p_bench.add_argument("--d", type=int, default=PRODUCTION.d)
    p_bench.add_argument("--experts", type=int, nargs="+", default=[PRODUCTION.experts])
    p_bench.add_argument("--ffn-mult", type=int, default=PRODUCTION.ffn_mult)
    p_bench.add_argument("--layers", type=int, default=PRODUCTION.layers)
    p_bench.add_argument("--heads", type=int, default=PRODUCTION.heads)
    p_bench.add_argument("--molecules", type=int, default=64)
    p_bench.add_argument("--atoms", type=int, default=128)
    p_bench.add_argument("--conservative", action="store_true")
    p_bench.add_argument("--precision", type=Precision, choices=list(Precision), default="bf16")
    p_bench.add_argument(
        "--cast",
        action="store_true",
        help="inference: cast the whole model to the precision instead of autocasting",
    )
    args = parser.parse_args(argv)
    match args.command:
        case "train":
            train(args.config, max_hours=args.max_hours)
        case "status":
            last = _run_dir(args.run) / LAST
            done = last.exists() and checkpoint.read_progress(last).done
            print("done" if done else "unfinished")
            raise SystemExit(0 if done else UNFINISHED)
        case "restart":
            run_dir = _run_dir(args.run)
            if not (run_dir / LAST).exists():
                raise SystemExit(f"no {LAST} in {run_dir}")
            (run_dir / RESTART).touch()
            print(f"the next job rewinds to step {checkpoint.read_progress(run_dir / LAST).step}")
        case "reference":
            fit_reference(PackedDataset(args.train)).save(args.out)
        case "subset":
            ds = PackedDataset(args.source)
            idx = stratified_subset(ds, args.n, args.seed)
            print(f"wrote {write_packed(args.out, (ds[int(i)] for i in idx))} molecules")
        case "bench":
            _bench(args)
        case "eval":
            print(
                json.dumps(
                    _eval(args.config, args.checkpoint, args.split, args.precision), indent=1
                )
            )
        case _:
            parser.error(f"unknown command {args.command}")
