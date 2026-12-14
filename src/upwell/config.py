"""Layered config: defaults → upwell.toml → UPWELL_* → flags, with the source named."""

from __future__ import annotations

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
}

ENV_KEYS: dict[str, str] = {
    "UPWELL_DATA_ROOT": "data.root",
    "UPWELL_RUNS_ROOT": "runs.root",
    "UPWELL_MODEL": "agent.model",
    "UPWELL_MAX_WORKERS": "agent.max_workers",
    "UPWELL_THEME": "ui.theme",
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
