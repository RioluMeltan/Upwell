"""Layered config: defaults → upwell.toml → UPWELL_* → flags, with the source named."""

from __future__ import annotations

import json
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from upwell.domain.core.errors import ConfigError

DEFAULTS: dict[str, Any] = {
    "data.root": "data",
    "runs.root": "runs",
    "demo.seed": 8123,
    "agent.model": "deepseek-v3",
    "agent.max_workers": 4,
    "agent.max_turns": 8,
    "model.provider": "openai",
    "model.name": "gpt-4o-mini",
    "model.base_url": "",
    "model.api_key_env": "",
    "model.temperature": 0.2,
    "model.max_tokens": 1200,
    "model.plan_model": "",
    "model.summary_model": "",
    "model.score_model": "",
    "data.feed": "demo",
    "data.binance_base_url": "https://data-api.binance.vision",
    "sources.sec_user_agent": "",
    "rag.root": "rag",
    "tools.enabled": ["bars", "calendar", "artifact", "exec", "backtest", "delegate"],
    "costs.commission_bps": 0.5,
    "costs.spread_bps": 1.0,
    "costs.slippage": "sqrt_impact",
    "costs.impact_coef": 0.1,
    "costs.borrow_bps_pa": 0.0,
    "costs.financing_bps_pa": 0.0,
    "costs.min_ticket": 0.0,
    "ui.plate.graphic": True,
    "ui.theme": "amber",
    "ui.animations": True,
}

ENV_KEYS: dict[str, str] = {
    "UPWELL_DATA_ROOT": "data.root",
    "UPWELL_RUNS_ROOT": "runs.root",
    "UPWELL_MODEL": "agent.model",
    "UPWELL_MAX_WORKERS": "agent.max_workers",
    "UPWELL_MODEL_PROVIDER": "model.provider",
    "UPWELL_MODEL_NAME": "model.name",
    "UPWELL_MODEL_BASE_URL": "model.base_url",
    "UPWELL_MODEL_API_KEY_ENV": "model.api_key_env",
    "UPWELL_FEED": "data.feed",
    "UPWELL_RAG_ROOT": "rag.root",
    "UPWELL_THEME": "ui.theme",
    "UPWELL_ANIMATIONS": "ui.animations",
    "UPWELL_PLATE_GRAPHIC": "ui.plate.graphic",
    "UPWELL_SPREAD_BPS": "costs.spread_bps",
    "UPWELL_COMMISSION_BPS": "costs.commission_bps",
}


@dataclass(frozen=True, slots=True)
class Value:
    key: str
    value: Any
    source: str


def _flatten(table: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in table.items():
        full = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(_flatten(value, f"{full}."))
        else:
            flat[full] = value
    return flat


def _coerce(raw: str, default: Any) -> Any:
    if isinstance(default, bool):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(default, int) and not isinstance(default, bool):
        return int(raw)
    if isinstance(default, float):
        return float(raw)
    return raw


def saved_overrides(root: str | Path = ".") -> dict[str, Any]:
    """Raw keys written in upwell.toml, regardless of whether env overrides them."""
    path = Path(root) / "upwell.toml"
    if not path.exists():
        return {}
    with path.open("rb") as handle:
        return _flatten(tomllib.load(handle))


def remove_saved_override(key: str, root: str | Path = ".") -> Config:
    """Delete one saved override; other keys stay. Missing file is fine."""
    raw = saved_overrides(root)
    raw.pop(key, None)
    path = Path(root) / "upwell.toml"
    if raw:
        path.write_text(dumps_toml(raw), encoding="utf-8")
    elif path.exists():
        path.unlink()
    return Config.load(root)


def _toml_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml_scalar(item) for item in value) + "]"
    return json.dumps(str(value))


def dumps_toml(flat: dict[str, Any]) -> str:
    """Serialize flat dotted keys back into sectioned TOML (the config file's shape)."""
    loose: list[tuple[str, Any]] = []
    sections: dict[str, list[tuple[str, Any]]] = {}
    for key, value in flat.items():
        if "." in key:
            section, _, leaf = key.partition(".")
            sections.setdefault(section, []).append((leaf, value))
        else:
            loose.append((key, value))
    lines = [f"{key} = {_toml_scalar(value)}" for key, value in sorted(loose)]
    if loose and sections:
        lines.append("")
    for index, (section, items) in enumerate(sorted(sections.items())):
        lines.append(f"[{section}]")
        lines.extend(f"{key} = {_toml_scalar(value)}" for key, value in sorted(items))
        if index < len(sections) - 1:
            lines.append("")
    return "\n".join(lines) + "\n"


class Config:
    """A flat key/value view with the layer that won recorded per key."""

    def __init__(self, values: dict[str, Value]) -> None:
        self._values = values

    @classmethod
    def load(cls, root: str | Path = ".", env: dict[str, str] | None = None) -> Config:
        values = {key: Value(key, value, "default") for key, value in DEFAULTS.items()}
        path = Path(root) / "upwell.toml"
        if path.exists():
            with path.open("rb") as handle:
                for key, value in _flatten(tomllib.load(handle)).items():
                    if key in DEFAULTS:
                        values[key] = Value(key, value, "upwell.toml")
        environment = env if env is not None else os.environ
        for variable, key in ENV_KEYS.items():
            if variable in environment and key in DEFAULTS:
                values[key] = Value(key, _coerce(environment[variable], DEFAULTS[key]), variable)
        return cls(values)

    def _value(self, key: str) -> Value:
        try:
            return self._values[key]
        except KeyError as exc:
            raise ConfigError(f"unknown config key: {key}") from exc

    def get(self, key: str) -> Any:
        return self._value(key).value

    def explain(self, key: str) -> dict[str, Any]:
        value = self._value(key)
        return {"key": value.key, "value": value.value, "source": value.source}

    def as_dict(self) -> dict[str, Any]:
        return {key: value.value for key, value in self._values.items()}

    def with_flag(self, key: str, value: Any) -> Config:
        self._value(key)
        updated = dict(self._values)
        updated[key] = Value(key, value, "flag")
        return Config(updated)

    def with_value(self, key: str, value: Any, *, source: str = "upwell.toml") -> Config:
        self._value(key)
        updated = dict(self._values)
        updated[key] = Value(key, value, source)
        return Config(updated)

    def overrides(self) -> dict[str, Any]:
        """Only values the user wrote into ``upwell.toml`` are persisted back."""
        return {
            key: value.value for key, value in self._values.items() if value.source == "upwell.toml"
        }

    def save(self, root: str | Path = ".") -> Path:
        path = Path(root) / "upwell.toml"
        path.write_text(dumps_toml(self.overrides()), encoding="utf-8")
        return path
