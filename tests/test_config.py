"""Tests for run configurations."""

from pathlib import Path

from pytest import MonkeyPatch, mark

from sparse_moe_mlip.train.config import RunConfig

CONFIGS = sorted((Path(__file__).parents[1] / "configs").glob("*.yaml"))


@mark.parametrize("path", CONFIGS, ids=[p.stem for p in CONFIGS])
def test_shipped_configs_validate(path: Path, monkeypatch: MonkeyPatch) -> None:
    """Every config in `configs/` validates and expands its data and run paths."""
    monkeypatch.setenv("SMM_DATA", "/data")
    monkeypatch.setenv("SMM_RUNS", "/runs")
    cfg = RunConfig.from_yaml(path)
    assert cfg.data.train.is_relative_to("/data")
    assert cfg.run.out_dir == Path("/runs") / path.stem
