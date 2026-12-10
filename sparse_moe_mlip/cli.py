"""Command-line interface: `smm train|status|restart|reference|subset|moefy|eval|merge|bench`."""

import argparse
import json
from pathlib import Path

from sparse_moe_mlip.bench.latency import BUDGETS, benchmark
from sparse_moe_mlip.data.packed import PackedDataset, stratified_subset, write_packed
from sparse_moe_mlip.data.reference import fit_reference
from sparse_moe_mlip.eval.full import evaluate_shard, merge_shards
from sparse_moe_mlip.model.precision import Precision
from sparse_moe_mlip.moefication import moefy
from sparse_moe_mlip.train import checkpoint
from sparse_moe_mlip.train.config import RunConfig
from sparse_moe_mlip.train.trainer import LAST, RESTART, train

# Exit code of `smm status` while a run is unfinished, so job scripts can resubmit.
UNFINISHED = 3


def _run_dir(run: Path) -> Path:
    return RunConfig.from_yaml(run).run.out_dir if run.is_file() else run


def _model_spec(spec: str) -> tuple[str, Path]:
    name, _, run_dir = spec.partition("=")
    if not run_dir:
        raise argparse.ArgumentTypeError(f"expected NAME=RUN_DIR, got {spec!r}")
    return name, Path(run_dir)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="smm", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="train (or resume) a run from a YAML config")
    p.add_argument("config", type=Path)
    p.add_argument("--max-hours", type=float, help="stop and checkpoint after this long")

    p = sub.add_parser("status", help=f"exit {UNFINISHED} if a run is unfinished")
    p.add_argument("run", type=Path, help="run directory or its YAML config")

    p = sub.add_parser(
        "restart", help="rewind a stopped run to its last checkpoint at half the learning rate"
    )
    p.add_argument("run", type=Path, help="run directory or its YAML config")

    p = sub.add_parser("reference", help="fit charge/spin-aware reference energies")
    p.add_argument("train", type=Path, help="packed training dataset")
    p.add_argument("out", type=Path, help="output JSON")

    p = sub.add_parser("subset", help="write a source-stratified random subset")
    p.add_argument("source", type=Path, help="packed dataset")
    p.add_argument("out", type=Path, help="packed dataset directory to create")
    p.add_argument("--n", type=int, required=True, help="molecules to keep")
    p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("moefy", help="convert a trained dense model into an MoE model")
    p.add_argument("dense_config", type=Path)
    p.add_argument("dense_checkpoint", type=Path)
    p.add_argument("moe_config", type=Path, help="config of the MoE run to initialize")
    p.add_argument("out", type=Path, help="converted checkpoint to write")
    p.add_argument("--molecules", type=int, default=8192, help="calibration molecules")
    p.add_argument("--cap", type=int, default=40_000, help="calibration atoms per element group")

    p = sub.add_parser("eval", help="evaluate a checkpoint on (one shard of) a validation set")
    p.add_argument("config", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("val", type=Path, help="packed validation set")
    p.add_argument("out_dir", type=Path)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--precision", type=Precision, choices=list(Precision), default="fp32")
    p.add_argument("--batch-size", type=int, help="molecules per batch")

    p = sub.add_parser("merge", help="combine evaluation shards into result.json")
    p.add_argument("out_dir", type=Path)

    p = sub.add_parser("bench", help="time inference per atom on validation molecules")
    p.add_argument("val", type=Path, help="packed validation set")
    p.add_argument("out", type=Path, help="output JSON")
    p.add_argument(
        "models", type=_model_spec, nargs="+", help="NAME=RUN_DIR (config.yaml, best.pt)"
    )
    p.add_argument("--molecules", type=int, default=4096)
    p.add_argument("--budgets", type=int, nargs="+", default=list(BUDGETS))
    p.add_argument("--precision", type=Precision, choices=list(Precision), default="tf32")
    p.add_argument("--repeats", type=int, default=3)
    return parser


def main(argv: list[str] | None = None) -> None:
    """Parse arguments and run the requested command.

    Args:
        argv: command-line arguments (defaults to `sys.argv`)
    """
    args = _parser().parse_args(argv)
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
        case "moefy":
            out = moefy(
                args.dense_config,
                args.dense_checkpoint,
                args.moe_config,
                args.out,
                molecules=args.molecules,
                cap=args.cap,
            )
            print(f"wrote {out}")
        case "eval":
            evaluate_shard(
                args.config,
                args.checkpoint,
                args.val,
                args.out_dir,
                shard=args.shard,
                shards=args.shards,
                precision=args.precision,
                batch_size=args.batch_size,
            )
            if args.shards == 1:
                print(json.dumps(merge_shards(args.out_dir), indent=1))
        case "merge":
            print(json.dumps(merge_shards(args.out_dir), indent=1))
        case "bench":
            result = benchmark(
                args.val,
                dict(args.models),
                molecules=args.molecules,
                budgets=tuple(args.budgets),
                precision=args.precision,
                repeats=args.repeats,
            )
            args.out.write_text(json.dumps(result, indent=1))
