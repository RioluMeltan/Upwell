"""Provider presets are metadata; any OpenAI-compatible endpoint can be custom."""

from __future__ import annotations

import pytest

from upwell.agent.providers import PRESETS, get_preset, preset_choices
from upwell.config import Config
from upwell.domain.core.errors import ConfigError


def test_hosted_and_local_presets_exist() -> None:
    for provider in ("openai", "deepseek", "groq", "mistral", "openrouter", "ollama", "custom"):
        assert provider in PRESETS
    assert PRESETS["ollama"].requires_key is False
    assert PRESETS["openai"].requires_key is True
    assert len(preset_choices()) == len(PRESETS)


def test_unknown_provider_names_the_known_ones() -> None:
    with pytest.raises(ConfigError, match="openai"):
        get_preset("nope")


def test_settings_come_from_the_preset(tmp_path) -> None:
    from upwell.agent.llm import ModelSettings

    settings = ModelSettings.from_config(Config.load(tmp_path, env={}))
    assert settings.provider == "openai"
    assert settings.model == "gpt-4o-mini"
    assert settings.base_url == "https://api.openai.com/v1"
    assert settings.api_key_env == "OPENAI_API_KEY"
    assert settings.requires_key is True


def test_custom_provider_needs_a_base_url(tmp_path) -> None:
    from upwell.agent.llm import ModelSettings

    config = Config.load(tmp_path, env={}).with_value("model.provider", "custom")
    with pytest.raises(ConfigError, match="base_url"):
        ModelSettings.from_config(config)

    configured = config.with_value("model.base_url", "http://localhost:8080/v1").with_value(
        "model.name", "my-model"
    )
    settings = ModelSettings.from_config(configured)
    assert settings.base_url == "http://localhost:8080/v1"
    assert settings.model == "my-model"
    assert settings.requires_key is False
