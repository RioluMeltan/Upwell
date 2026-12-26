"""Risk metrics: one definition each for VaR/CVaR, Kelly and stress scenarios.

Losses are reported as positive fractions of portfolio value (a VaR of 0.05 is a
5% loss). Historical and parametric methods use the same confidence convention.
No framework or numpy imports are needed here.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from typing import Any

_SQRT_TWO_PI = math.sqrt(2.0 * math.pi)


def _clean(returns: Sequence[float]) -> list[float]:
    values: list[float] = []
    for value in returns:
        number = float(value)
        if math.isfinite(number):
            values.append(number)
    if not values:
        raise ValueError("returns have no finite observations; pass at least one finite return")
    return values


def _validate_confidence(confidence: float) -> float:
    value = float(confidence)
    if not math.isfinite(value) or not 0.0 < value < 1.0:
        raise ValueError(
            "confidence is outside (0, 1); pass a value greater than 0 and less than 1"
        )
    return value


def _validate_horizon(horizon: float) -> int:
    if not math.isfinite(horizon) or horizon < 1:
        raise ValueError("horizon is below 1; pass an integer of at least 1")
    return int(horizon)


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolated empirical quantile (numpy's default type 7)."""
    n = len(sorted_values)
    if n == 1:
        return float(sorted_values[0])
    position = (n - 1) * q
    low = int(math.floor(position))
    high = int(math.ceil(position))
    if low == high:
        return float(sorted_values[low])
    weight = position - low
    return float(sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight)


def _scale_to_horizon(values: Sequence[float], horizon: int) -> list[float]:
    if horizon == 1:
        return list(values)
    mean = statistics.fmean(values)
    root = math.sqrt(float(horizon))
    return [mean * horizon + (value - mean) * root for value in values]


def var_cvar(
    returns: Sequence[float],
    *,
    confidence: float = 0.95,
    method: str = "historical",
    horizon: int = 1,
) -> dict[str, Any]:
    """Value-at-Risk and expected shortfall (CVaR), positive loss convention."""
    conf = _validate_confidence(confidence)
    steps = _validate_horizon(float(horizon))
    if method not in {"historical", "parametric"}:
        raise ValueError("risk method is unknown; choose 'historical' or 'parametric'")
    values = _clean(returns)
    mean = statistics.fmean(values)
    stdev = statistics.stdev(values) if len(values) > 1 else 0.0

    if method == "parametric":
        if len(values) < 2:
            raise ValueError(
                "parametric VaR/CVaR needs at least two returns; add more observations"
            )
        normal = statistics.NormalDist()
        z = normal.inv_cdf(conf)
        mu_h = mean * steps
        sigma_h = stdev * math.sqrt(float(steps))
        var_loss = z * sigma_h - mu_h
        density = math.exp(-0.5 * z * z) / _SQRT_TWO_PI
        cvar_loss = sigma_h * density / (1.0 - conf) - mu_h
    else:
        scaled = _scale_to_horizon(values, steps)
        ordered = sorted(scaled)
        threshold = _quantile(ordered, 1.0 - conf)
        var_loss = -threshold
        tail = [value for value in scaled if value <= threshold + 1e-15]
        cvar_loss = -statistics.fmean(tail) if tail else -threshold

    return {
        "var": float(var_loss),
        "cvar": float(cvar_loss),
        "confidence": conf,
        "method": method,
        "horizon": steps,
        "n_obs": len(values),
        "mean": float(mean),
        "volatility": float(stdev),
    }


def var(
    returns: Sequence[float],
    *,
    confidence: float = 0.95,
    method: str = "historical",
    horizon: int = 1,
) -> float:
    """Value-at-Risk as a positive loss fraction."""
    return float(var_cvar(returns, confidence=confidence, method=method, horizon=horizon)["var"])


def cvar(
    returns: Sequence[float],
    *,
    confidence: float = 0.95,
    method: str = "historical",
    horizon: int = 1,
) -> float:
    """Conditional VaR (expected shortfall) as a positive loss fraction."""
    return float(var_cvar(returns, confidence=confidence, method=method, horizon=horizon)["cvar"])


def kelly_fraction(returns: Sequence[float], *, risk_free: float = 0.0) -> float:
    """Full Kelly fraction: mean excess return divided by return variance.

    Returns are per-period simple returns and ``risk_free`` is the matching
    per-period rate. A degenerate (zero-variance) sample has no sizeable edge,
    so the fraction is 0.0.
    """
    values = _clean(returns)
    mean_excess = statistics.fmean(values) - float(risk_free)
    variance = statistics.pvariance(values)
    if variance <= 1e-18:
        return 0.0
    fraction = mean_excess / variance
    if not math.isfinite(fraction):
        raise ValueError(
            "kelly fraction is not finite; check the return inputs for NaN or infinity"
        )
    return float(fraction)


def kelly(returns: Sequence[float], *, risk_free: float = 0.0) -> dict[str, float]:
    """Kelly fraction, half-Kelly and the local expected log-growth rate."""
    values = _clean(returns)
    mean_excess = statistics.fmean(values) - float(risk_free)
    variance = statistics.pvariance(values)
    fraction = kelly_fraction(values, risk_free=risk_free)
    half = 0.5 * fraction

    def growth(f: float) -> float:
        return float(mean_excess * f - 0.5 * variance * f * f)

    return {
        "fraction": float(fraction),
        "half_fraction": float(half),
        "expected_growth": growth(fraction),
        "expected_growth_half": growth(half),
        "mean_excess": float(mean_excess),
        "variance": float(variance),
    }


def _normalise_weights(
    weights: Mapping[str, float] | Sequence[float],
    assets: Sequence[str] | None,
) -> dict[str, float]:
    if isinstance(weights, Mapping):
        if not weights:
            raise ValueError("weights are empty; pass at least one asset weight")
        out: dict[str, float] = {}
        for symbol, value in weights.items():
            number = float(value)
            if not math.isfinite(number):
                raise ValueError(f"weight for {symbol!r} must be finite")
            out[str(symbol)] = number
        return out
    if assets is None:
        raise ValueError(
            "risk weights are positional but no asset names were given; "
            "pass assets in the same order"
        )
    names = [str(asset) for asset in assets]
    if len(names) != len(weights):
        raise ValueError("weights length does not match the asset list; pass one weight per asset")
    out = {}
    for name, value in zip(names, weights, strict=True):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"weight for {name!r} must be finite")
        out[name] = number
    if not out:
        raise ValueError("weights are empty; pass at least one asset weight")
    return out


def _normalise_betas(
    factor_betas: Mapping[str, Any] | None,
    held_assets: Sequence[str],
) -> dict[str, dict[str, float]]:
    if factor_betas is None:
        return {}
    if not isinstance(factor_betas, Mapping):
        raise ValueError("factor_betas has the wrong shape; use {asset: {factor: beta}}")
    held = set(held_assets)
    mappings = all(isinstance(value, Mapping) for value in factor_betas.values())
    if not mappings:
        raise ValueError("factor_betas entry is not a mapping; map each asset to {factor: beta}")
    outer_keys = set(str(key) for key in factor_betas)
    inner_keys: set[str] = set()
    for value in factor_betas.values():
        for inner in value:
            inner_keys.add(str(inner))
    transpose = bool(outer_keys) and not (outer_keys & held) and bool(inner_keys & held)
    out: dict[str, dict[str, float]] = {}
    if transpose:
        for factor, by_asset in factor_betas.items():
            if not isinstance(by_asset, Mapping):
                raise ValueError("factor_betas has the wrong shape; use {asset: {factor: beta}}")
            for asset, beta in by_asset.items():
                number = float(beta)
                if not math.isfinite(number):
                    raise ValueError(
                        "factor betas contain NaN or infinity; pass finite numeric exposures"
                    )
                out.setdefault(str(asset), {})[str(factor)] = number
    else:
        for asset, by_factor in factor_betas.items():
            if not isinstance(by_factor, Mapping):
                raise ValueError("factor_betas has the wrong shape; use {asset: {factor: beta}}")
            row: dict[str, float] = {}
            for factor, beta in by_factor.items():
                number = float(beta)
                if not math.isfinite(number):
                    raise ValueError(
                        "factor betas contain NaN or infinity; pass finite numeric exposures"
                    )
                row[str(factor)] = number
            out[str(asset)] = row
    return out


def _scenario_input(
    name: str,
    spec: Any,
) -> tuple[dict[str, float], dict[str, float]]:
    if not isinstance(spec, Mapping):
        raise ValueError(f"scenario {name!r} must be a mapping")
    special = {"shocks", "asset_shocks", "factor_shocks"}
    if any(key in spec for key in special):
        raw_asset = spec.get("asset_shocks", spec.get("shocks", {})) or {}
        raw_factor = spec.get("factor_shocks", {}) or {}
    else:
        raw_asset = spec
        raw_factor = {}
    if not isinstance(raw_asset, Mapping) or not isinstance(raw_factor, Mapping):
        raise ValueError(f"scenario {name!r} shocks must be mappings")
    asset_shocks: dict[str, float] = {}
    for asset, shock in raw_asset.items():
        number = float(shock)
        if not math.isfinite(number):
            raise ValueError(f"scenario {name!r} has a non-finite shock")
        asset_shocks[str(asset)] = number
    factor_shocks: dict[str, float] = {}
    for factor, shock in raw_factor.items():
        number = float(shock)
        if not math.isfinite(number):
            raise ValueError(f"scenario {name!r} has a non-finite factor shock")
        factor_shocks[str(factor)] = number
    return asset_shocks, factor_shocks


def stress_test(
    weights: Mapping[str, float] | Sequence[float],
    scenarios: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    assets: Sequence[str] | None = None,
    factor_betas: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply asset and factor shocks to a portfolio using factor betas."""
    book = _normalise_weights(weights, assets)
    symbols = list(book.keys())
    betas = _normalise_betas(factor_betas, symbols)

    raw_scenarios: list[tuple[str, Any]] = []
    if isinstance(scenarios, Mapping):
        raw_scenarios = [(str(name), spec) for name, spec in scenarios.items()]
    elif isinstance(scenarios, Sequence) and not isinstance(scenarios, (str, bytes)):
        for index, item in enumerate(scenarios):
            if not isinstance(item, Mapping):
                raise ValueError(f"scenario {index} must be a mapping")
            if "name" not in item:
                raise ValueError(f"scenario {index} is missing a name")
            rest = {key: value for key, value in item.items() if key != "name"}
            raw_scenarios.append((str(item["name"]), rest))
    else:
        raise ValueError("scenarios have the wrong type; pass a scenario mapping or a list of them")

    factors: set[str] = set()
    for by_factor in betas.values():
        factors.update(by_factor)

    exposures: dict[str, float] = {}
    for factor in sorted(factors):
        exposures[factor] = float(
            sum(book.get(asset, 0.0) * betas.get(asset, {}).get(factor, 0.0) for asset in symbols)
        )

    rows: list[dict[str, Any]] = []
    for name, spec in raw_scenarios:
        asset_shocks, factor_shocks = _scenario_input(name, spec)
        factors.update(factor_shocks)
        shocks: dict[str, float] = {}
        contributions: dict[str, float] = {}
        for asset in symbols:
            direct = asset_shocks.get(asset, 0.0)
            beta_effect = sum(
                beta * factor_shocks.get(factor, 0.0)
                for factor, beta in betas.get(asset, {}).items()
            )
            asset_shock = direct + beta_effect
            shocks[asset] = float(asset_shock)
            contributions[asset] = float(book[asset] * asset_shock)
        pnl = float(sum(contributions.values()))
        rows.append(
            {
                "name": name,
                "pnl": pnl,
                "shocks": shocks,
                "contributions": contributions,
            }
        )

    for factor in sorted(factors):
        exposures.setdefault(factor, 0.0)

    worst = min(rows, key=lambda row: row["pnl"]) if rows else None
    best = max(rows, key=lambda row: row["pnl"]) if rows else None
    return {
        "scenarios": rows,
        "factor_exposures": exposures,
        "worst": None if worst is None else {"name": worst["name"], "pnl": worst["pnl"]},
        "best": None if best is None else {"name": best["name"], "pnl": best["pnl"]},
        "gross_exposure": float(sum(abs(value) for value in book.values())),
        "net_exposure": float(sum(book.values())),
    }
