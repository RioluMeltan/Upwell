"""Model provider presets. All but Anthropic's native API speak OpenAI chat.

A preset is only metadata: base URL, default model and the env var that holds
the key. The user can add any OpenAI-compatible endpoint as ``custom``.
"""

from __future__ import annotations

from dataclasses import dataclass

from upwell.domain.core.errors import ConfigError


@dataclass(frozen=True, slots=True)
class ProviderPreset:
    id: str
    label: str
    base_url: str | None
    api_key_env: str | None
    default_model: str
    requires_key: bool = True
    local: bool = False


PRESETS: dict[str, ProviderPreset] = {
    "openai": ProviderPreset(
        "openai", "OpenAI", "https://api.openai.com/v1", "OPENAI_API_KEY", "gpt-4o-mini"
    ),
    "deepseek": ProviderPreset(
        "deepseek", "DeepSeek", "https://api.deepseek.com/v1", "DEEPSEEK_API_KEY", "deepseek-chat"
    ),
    "groq": ProviderPreset(
        "groq",
        "Groq",
        "https://api.groq.com/openai/v1",
        "GROQ_API_KEY",
        "llama-3.3-70b-versatile",
    ),
    "mistral": ProviderPreset(
        "mistral",
        "Mistral",
        "https://api.mistral.ai/v1",
        "MISTRAL_API_KEY",
        "mistral-large-latest",
    ),
    "openrouter": ProviderPreset(
        "openrouter",
        "OpenRouter",
        "https://openrouter.ai/api/v1",
        "OPENROUTER_API_KEY",
        "openai/gpt-4o-mini",
    ),
    "together": ProviderPreset(
        "together",
        "Together",
        "https://api.together.xyz/v1",
        "TOGETHER_API_KEY",
        "meta-llama/Llama-3.3-70B-Instruct-Turbo",
    ),
    "ollama": ProviderPreset(
        "ollama",
        "Ollama (local)",
        "http://localhost:11434/v1",
        None,
        "llama3.2",
        requires_key=False,
        local=True,
    ),
    "lmstudio": ProviderPreset(
        "lmstudio",
        "LM Studio (local)",
        "http://localhost:1234/v1",
        None,
        "local-model",
        requires_key=False,
        local=True,
    ),
    "custom": ProviderPreset(
        "custom",
        "Custom OpenAI-compatible",
        None,
        None,
        "",
        requires_key=False,
    ),
}


def get_preset(provider: str) -> ProviderPreset:
    try:
        return PRESETS[provider]
    except KeyError as exc:
        known = ", ".join(sorted(PRESETS))
        raise ConfigError(f"unknown model provider {provider!r}; known: {known}") from exc


def preset_choices() -> list[tuple[str, str]]:
    """(label, id) pairs for a Select widget; local endpoints first."""
    return [(preset.label, preset.id) for preset in PRESETS.values()]
