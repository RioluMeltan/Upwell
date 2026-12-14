"""Config layers: defaults → upwell.toml → UPWELL_* → flags, with the source named."""

from __future__ import annotations

import pytest

from upwell.config import Config
from upwell.domain.core.errors import ConfigError


def test_defaults_are_available_without_a_file(tmp_path) -> None:
    config = Config.load(tmp_path)
    assert config.get("data.root") == "data"
    assert config.get("agent.max_workers") == 4
    assert config.explain("costs.spread_bps")["source"] == "default"


def test_toml_overrides_defaults_and_flattening_works(tmp_path) -> None:
    (tmp_path / "upwell.toml").write_text(
        "[agent]\nmax_workers = 2\n\n[costs]\nspread_bps = 3.5\n",
        encoding="utf-8",
    )
    config = Config.load(tmp_path)
    assert config.get("agent.max_workers") == 2
    assert config.get("costs.spread_bps") == 3.5
    explained = config.explain("agent.max_workers")
    assert explained == {"key": "agent.max_workers", "value": 2, "source": "upwell.toml"}


def test_environment_beats_toml(tmp_path, monkeypatch) -> None:
    (tmp_path / "upwell.toml").write_text("[agent]\nmax_workers = 2\n", encoding="utf-8")
    monkeypatch.setenv("UPWELL_MAX_WORKERS", "3")
    config = Config.load(tmp_path)
    assert config.get("agent.max_workers") == 3
    assert config.explain("agent.max_workers")["source"] == "UPWELL_MAX_WORKERS"


def test_bool_and_float_environment_values_are_coerced(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("UPWELL_PLATE_GRAPHIC", "false")
    monkeypatch.setenv("UPWELL_SPREAD_BPS", "2.5")
    config = Config.load(tmp_path)
    assert config.get("ui.plate.graphic") is False
    assert config.get("costs.spread_bps") == 2.5


def test_flags_beat_everything(tmp_path) -> None:
    config = Config.load(tmp_path).with_flag("agent.max_workers", 8)
    assert config.get("agent.max_workers") == 8
    assert config.explain("agent.max_workers")["source"] == "flag"


def test_unknown_keys_raise_config_error(tmp_path) -> None:
    with pytest.raises(ConfigError):
        Config.load(tmp_path).get("nope.nothing")
    with pytest.raises(ConfigError):
        Config.load(tmp_path).explain("nope.nothing")


def test_as_dict_is_flat(tmp_path) -> None:
    values = Config.load(tmp_path).as_dict()
    assert "costs.spread_bps" in values
    assert all("." in key for key in values)
