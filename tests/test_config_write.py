"""Config can write its overrides back as sectioned TOML."""

from __future__ import annotations

from upwell.config import Config


def test_save_keeps_only_overrides_and_round_trips(tmp_path) -> None:
    config = (
        Config.load(tmp_path, env={})
        .with_value("model.provider", "ollama")
        .with_value("model.name", "llama3.2")
    )
    path = config.save(tmp_path)
    text = path.read_text(encoding="utf-8")
    assert "[model]" in text
    assert 'provider = "ollama"' in text
    assert "[agent]" not in text  # defaults are not written

    reloaded = Config.load(tmp_path, env={})
    assert reloaded.get("model.provider") == "ollama"
    assert reloaded.get("model.name") == "llama3.2"
    assert reloaded.explain("model.provider")["source"] == "upwell.toml"


def test_environment_values_are_not_persisted(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("UPWELL_MODEL_PROVIDER", "groq")
    config = Config.load(tmp_path)
    config.save(tmp_path)
    assert "provider" not in (tmp_path / "upwell.toml").read_text(encoding="utf-8")
