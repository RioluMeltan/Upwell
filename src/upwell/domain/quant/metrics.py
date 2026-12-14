"""Quant metrics, one implementation each. Annualisation is a parameter.

Every function takes a sequence of per-period simple returns and the venue's
periods-per-year (252 equities, 365 crypto). Nothing here reads a clock or a
data source; that is what makes the maths testable without a network.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from typing import Any


def _clean(values: Sequence[float]) -> list[float]:
    return [float(value) for value in values if value is not None and math.isfinite(float(value))]


def equity_curve(returns: Sequence[float]) -> list[float]:
    """Start at 1.0, then compound each return. Length is len(returns) + 1."""
    curve = [1.0]
    for value in _clean(returns):
        curve.append(curve[-1] * (1.0 + value))
    return curve


def total_return(returns: Sequence[float]) -> float:
    curve = equity_curve(returns)
    return curve[-1] - 1.0


def cagr(returns: Sequence[float], periods_per_year: int) -> float | None:
    values = _clean(returns)
    if not values or periods_per_year <= 0:
        return None
    final = equity_curve(values)[-1]
    if final <= 0:
        return -1.0
    return float(final ** (periods_per_year / len(values)) - 1.0)


def vol_ann(returns: Sequence[float], periods_per_year: int) -> float | None:
    values = _clean(returns)
    if len(values) < 2:
        return None
    return statistics.stdev(values) * math.sqrt(periods_per_year)


def sharpe(
    returns: Sequence[float],
    periods_per_year: int,
    risk_free: float = 0.0,
) -> float | None:
    values = _clean(returns)
    if len(values) < 2:
        return None
    deviation = statistics.stdev(values)
    if deviation == 0:
        return None
    excess = statistics.fmean(values) - risk_free / periods_per_year
    return (excess / deviation) * math.sqrt(periods_per_year)


def sortino(
    returns: Sequence[float],
    periods_per_year: int,
    target: float = 0.0,
) -> float | None:
    values = _clean(returns)
    if not values:
        return None
    downside = [min(value - target, 0.0) for value in values]
    deviation = math.sqrt(sum(value * value for value in downside) / len(downside))
    if deviation == 0:
        return None
    excess = statistics.fmean(values) - target
    return (excess / deviation) * math.sqrt(periods_per_year)


def max_drawdown(returns: Sequence[float]) -> float:
    curve = equity_curve(returns)
    peak = curve[0]
    worst = 0.0
    for value in curve:
        peak = max(peak, value)
        worst = min(worst, value / peak - 1.0)
    return worst


def max_drawdown_days(returns: Sequence[float]) -> int:
    curve = equity_curve(returns)
    peak = curve[0]
    longest = 0
    current = 0
    for value in curve:
        if value >= peak:
            peak = value
            current = 0
        else:
            current += 1
            longest = max(longest, current)
    return longest


def calmar(returns: Sequence[float], periods_per_year: int) -> float | None:
    drawdown = max_drawdown(returns)
    growth = cagr(returns, periods_per_year)
    if growth is None or drawdown >= 0:
        return None
    return growth / abs(drawdown)


def hit_rate(returns: Sequence[float]) -> float | None:
    values = _clean(returns)
    if not values:
        return None
    return sum(1 for value in values if value > 0) / len(values)


def turnover_ann(turnover: Sequence[float], periods_per_year: int) -> float:
    values = _clean(turnover)
    if not values:
        return 0.0
    return statistics.fmean(values) * periods_per_year


def _skew(values: Sequence[float]) -> float:
    if len(values) < 3:
        return 0.0
    mean = statistics.fmean(values)
    deviation = statistics.pstdev(values)
    if deviation == 0:
        return 0.0
    return sum(((value - mean) / deviation) ** 3 for value in values) / len(values)


def _kurtosis(values: Sequence[float]) -> float:
    """Excess kurtosis (Fisher); 0 for a normal sample."""
    if len(values) < 4:
        return 0.0
    mean = statistics.fmean(values)
    deviation = statistics.pstdev(values)
    if deviation == 0:
        return 0.0
    return sum(((value - mean) / deviation) ** 4 for value in values) / len(values) - 3.0


def psr(returns: Sequence[float], periods_per_year: int) -> float | None:
    """Probabilistic Sharpe Ratio (Bailey & López de Prado), as a probability."""
    values = _clean(returns)
    if len(values) < 4:
        return None
    deviation = statistics.stdev(values)
    if deviation == 0:
        return None
    ratio = statistics.fmean(values) / deviation
    skew = _skew(values)
    raw_kurtosis = _kurtosis(values) + 3.0
    variance = 1.0 - skew * ratio + ((raw_kurtosis - 1.0) / 4.0) * ratio * ratio
    if variance <= 0:
        return None
    z = ratio * math.sqrt(len(values) - 1) / math.sqrt(variance)
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


_EULER = 0.5772156649015329


def deflated_sharpe(
    returns: Sequence[float],
    n_trials: int,
    periods_per_year: int = 252,
) -> float | None:
    """Deflated Sharpe (Bailey & López de Prado): PSR against the best of N trials.

    ``n_trials`` is the number of configurations tried before the winner. With
    one trial the benchmark is zero and this equals the PSR.
    """
    values = _clean(returns)
    if len(values) < 4 or n_trials < 1:
        return None
    deviation = statistics.stdev(values)
    if deviation == 0:
        return None
    ratio = statistics.fmean(values) / deviation
    if n_trials == 1:
        expected_max = 0.0
    else:
        normal = statistics.NormalDist()
        # Expected maximum of N null Sharpe estimates is in units of the
        # per-period SR's standard error, 1/sqrt(T-1).
        benchmark = (1.0 - _EULER) * normal.inv_cdf(1.0 - 1.0 / n_trials) + _EULER * (
            normal.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
        )
        expected_max = benchmark / math.sqrt(len(values) - 1)
    skew = _skew(values)
    raw_kurtosis = _kurtosis(values) + 3.0
    variance = 1.0 - skew * ratio + ((raw_kurtosis - 1.0) / 4.0) * ratio * ratio
    if variance <= 0:
        return None
    z = (ratio - expected_max) * math.sqrt(len(values) - 1) / math.sqrt(variance)
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def summarise(
    returns: Sequence[float],
    periods_per_year: int,
    *,
    turnover: Sequence[float] | None = None,
    cost_returns: Sequence[float] | None = None,
    n_trials: int = 1,
) -> dict[str, Any]:
    values = _clean(returns)
    drawdown = max_drawdown(values)
    growth = cagr(values, periods_per_year)
    cost_drag = 0.0
    if cost_returns:
        costs = _clean(cost_returns)
        if costs:
            cost_drag = -sum(costs) * periods_per_year / len(costs)
    return {
        "total_return": total_return(values),
        "cagr": growth,
        "vol_ann": vol_ann(values, periods_per_year),
        "sharpe": sharpe(values, periods_per_year),
        "sortino": sortino(values, periods_per_year),
        "calmar": growth / abs(drawdown) if growth is not None and drawdown < 0 else None,
        "max_dd": drawdown,
        "max_dd_days": max_drawdown_days(values),
        "hit_rate": hit_rate(values),
        "turnover_ann": turnover_ann(turnover or [], periods_per_year),
        "cost_drag_ann": cost_drag,
        "psr": psr(values, periods_per_year),
        "dsr": deflated_sharpe(values, n_trials, periods_per_year) if n_trials > 1 else None,
        "n_trials": n_trials,
    }
