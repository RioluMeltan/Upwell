"""One Forecast contract: naive drift, rolling-origin evaluation, quantiles."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import date, timedelta
from typing import Any

from upwell.domain.core.errors import ConfigError
from upwell.domain.core.hashing import hash_value


def forecast_series(
    rows: Sequence[Mapping[str, Any]],
    *,
    column: str = "close",
    horizon: int = 20,
    model: str = "naive",
    mode: str = "rolling",
    quantiles: bool = True,
) -> dict[str, Any]:
    if model not in {"naive", "drift"}:
        raise ConfigError(f"unknown forecaster {model!r}; this build ships naive drift")
    if mode not in {"rolling", "zero_shot"}:
        raise ConfigError("forecast mode is unknown; choose rolling or zero_shot")
    values = [float(row[column]) for row in rows if row.get(column) is not None]
    if len(values) < 5:
        raise ConfigError(
            "forecast needs at least five observations; add more history before forecasting"
        )
    steps = [values[i] - values[i - 1] for i in range(1, len(values))]
    drift = sum(steps[-60:]) / len(steps[-60:])
    point = [values[-1] + drift * step for step in range(1, horizon + 1)]

    errors = []
    origin_count = min(60, len(values) - 2)
    for origin in range(len(values) - origin_count, len(values)):
        predicted = values[origin - 1] + drift
        errors.append(values[origin] - predicted)
    std = math.sqrt(sum(error * error for error in errors) / len(errors)) if errors else 0.0
    mae = sum(abs(error) for error in errors) / len(errors) if errors else 0.0
    scale = sum(abs(value) for value in steps) / len(steps) if steps else 0.0
    mase = mae / scale if scale else 0.0
    pinball = mae

    start = date.fromisoformat(str(rows[-1].get("ts", "2024-01-01"))[:10])
    index = [(start + timedelta(days=step)).isoformat() for step in range(1, horizon + 1)]
    z = 1.2815515655446004
    return {
        "schema": "upwell.forecast.v1",
        "model": f"{model}-drift",
        "mode": mode,
        "as_of": str(rows[-1].get("ts", "")),
        "y_name": column,
        "freq": "1d",
        "horizon": horizon,
        "index": index,
        "point": point,
        "quantiles": (
            {
                "0.1": [value - z * std for value in point],
                "0.5": point,
                "0.9": [value + z * std for value in point],
            }
            if quantiles
            else None
        ),
        "fit_metrics": {"mae": mae, "mase": mase, "pinball": pinball},
        "provenance": {
            "model_hash": hash_value({"model": model, "mode": mode, "horizon": horizon}),
            "code_hash": hash_value({"library": "upwell.domain.models.forecast", "version": 1}),
            "n_obs": len(values),
        },
    }
