"""Convert OMol25 ASE-LMDB shards to the packed dataset format.

Reading `.aselmdb` files needs `ase` and `ase-db-backends`, installed in the `dev` environment.
"""

import argparse
import json
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
from ase_db_backends.aselmdb import LMDBDatabase

from sparse_moe_mlip.data.packed import UNKNOWN_SOURCE, Structure, write_packed


def _open(shard: Path) -> LMDBDatabase:
    return LMDBDatabase(shard, readonly=True, use_lock_file=False)


def read_shard(shard: Path, rows: Sequence[int] | None = None) -> Iterator[Structure]:
    """Read molecules from one ASE-LMDB shard.

    Charge, spin, and source subset (`data_id`) are read from each row's data, where OMol25
    stores them; molecules without them are taken to be neutral singlets of unknown source.

    Args:
        shard: `.aselmdb` file
        rows: positions in the shard's row order to read (all rows if None)

    Yields:
        Molecules in the requested order
    """
    db = _open(shard)
    for pos in range(len(db.ids)) if rows is None else rows:
        row = db.get(id=db.ids[pos])
        atoms = row.toatoms()
        data = row.data if isinstance(row.data, dict) else {}
        yield Structure(
            numbers=atoms.numbers.astype(np.uint8),
            positions=atoms.positions.astype(np.float32),
            forces=atoms.get_forces().astype(np.float32),
            energy=float(atoms.get_potential_energy()),
            charge=int(data.get("charge", 0)),
            spin=int(data.get("spin", 1)),
            source=str(data.get("data_id", UNKNOWN_SOURCE)),
        )


def convert_shards(shards: Sequence[Path], out: Path) -> int:
    """Convert every molecule of a list of shards, in shard order.

    Args:
        shards: `.aselmdb` files
        out: packed dataset directory to create

    Returns:
        Number of molecules written
    """
    return write_packed(out, (s for shard in shards for s in read_shard(shard)))


def convert_selection(shards: Sequence[Path], selection: np.ndarray, out: Path) -> int:
    """Convert a chosen subset of molecules, preserving the selection order.

    Global indices count molecules across `shards` in order, so index `i` is row
    `i - start(shard)` of the shard containing it.

    Args:
        shards: `.aselmdb` files in global order
        selection: global molecule indices to convert, in output order
        out: packed dataset directory to create

    Returns:
        Number of molecules written
    """
    sizes = [_open(s).count() for s in shards]
    bounds = np.concatenate([[0], np.cumsum(sizes)])
    shard_of = np.searchsorted(bounds, selection, side="right") - 1
    by_position: dict[int, Structure] = {}
    for k in np.unique(shard_of):
        positions = np.flatnonzero(shard_of == k)
        rows = (selection[positions] - bounds[k]).tolist()
        for p, s in zip(positions, read_shard(shards[k], rows), strict=True):
            by_position[int(p)] = s
    return write_packed(out, (by_position[p] for p in range(len(selection))))


def main(argv: list[str] | None = None) -> None:
    """Convert shards from the command line (`smm-convert`).

    Args:
        argv: command-line arguments (defaults to `sys.argv`)
    """
    parser = argparse.ArgumentParser(prog="smm-convert", description=__doc__)
    parser.add_argument("shards", type=Path, help="directory of .aselmdb shards")
    parser.add_argument("out", type=Path, help="packed dataset directory to create")
    parser.add_argument(
        "--selection", type=Path, help=".npy of global molecule indices to convert, in order"
    )
    parser.add_argument(
        "--order", type=Path, help="JSON list of shard file names giving the global order"
    )
    args = parser.parse_args(argv)
    if args.order is not None:
        shards = [args.shards / name for name in json.loads(args.order.read_text())]
    else:
        shards = sorted(args.shards.glob("*.aselmdb"))
    if args.selection is None:
        n = convert_shards(shards, args.out)
    else:
        n = convert_selection(shards, np.load(args.selection), args.out)
    print(f"wrote {n} molecules to {args.out}")
