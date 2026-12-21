from pathlib import Path

import pytest

from intentguard.config import Config

CONFIGS = sorted(Path(__file__).resolve().parents[1].joinpath("configs").glob("*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_shipped_configs_are_valid(path):
    cfg = Config.from_yaml(path)
    assert cfg.run_name == path.stem


def test_unknown_keys_are_rejected(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("learning_rat: 0.1\n")
    with pytest.raises(ValueError, match="unknown config keys"):
        Config.from_yaml(p)


def test_invalid_method_is_rejected():
    with pytest.raises(ValueError):
        Config(method="prefix").validate()
