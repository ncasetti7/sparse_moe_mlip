"""Tests for run configurations."""

from pathlib import Path

from pydantic import ValidationError
from pytest import MonkeyPatch, mark, raises

from sparse_moe_mlip.model import ModelConfig, Routing
from sparse_moe_mlip.train.config import ModelSection, RunConfig

CONFIG_DIR = Path(__file__).parents[1] / "configs"
CONFIGS = sorted(CONFIG_DIR.rglob("*.yaml"))


@mark.parametrize("path", CONFIGS, ids=[str(p.relative_to(CONFIG_DIR)) for p in CONFIGS])
def test_shipped_configs_validate(path: Path, monkeypatch: MonkeyPatch) -> None:
    """Every config in `configs/` validates and expands its data and run paths."""
    monkeypatch.setenv("SMM_DATA", "/data")
    monkeypatch.setenv("SMM_RUNS", "/runs")
    cfg = RunConfig.from_yaml(path)
    assert cfg.data.train.is_relative_to("/data")
    assert cfg.run.out_dir.is_relative_to("/runs")
    cfg.model.build()


def test_model_section_builds_model_config() -> None:
    """The model section maps one to one onto the model's configuration."""
    section = ModelSection(d=96, heads=4, layers=3, experts=8, ffn_mult=2, routing="loss_free")
    assert section.build() == ModelConfig(96, 4, 3, 8, 2, Routing.LOSS_FREE)


@mark.parametrize(
    ("section", "key"),
    [
        ("model", "block"),
        ("model", "qk_norm"),
        ("data", "rotate"),
        ("optim", "optimizer"),
        ("optim", "decay_fraction"),
        ("run", "precision"),
        ("run", "init_optimizer"),
    ],
)
def test_removed_options_are_rejected(section: str, key: str, tmp_path: Path) -> None:
    """Options the paper never varied are gone, and old configs naming them fail loudly."""
    raw: dict[str, dict[str, object]] = {
        "data": {"train": str(tmp_path), "val": {"v": str(tmp_path)}},
        "run": {"out_dir": str(tmp_path)},
    }
    RunConfig.model_validate(raw)
    raw.setdefault(section, {})[key] = 1
    with raises(ValidationError):
        RunConfig.model_validate(raw)


def test_yaml_round_trip(tmp_path: Path) -> None:
    """Writing a configuration and reading it back gives the same configuration."""
    cfg = RunConfig.model_validate(
        {
            "model": {"d": 48, "heads": 2, "experts": 4, "routing": "loss_free"},
            "data": {"train": tmp_path / "t", "val": {"a": tmp_path / "a", "b": tmp_path / "b"}},
            "optim": {"schedule": "plateau"},
            "run": {"out_dir": tmp_path / "run"},
        }
    )
    cfg.to_yaml(tmp_path / "c.yaml")
    assert RunConfig.from_yaml(tmp_path / "c.yaml") == cfg
    assert cfg.data.primary_val == "a"
