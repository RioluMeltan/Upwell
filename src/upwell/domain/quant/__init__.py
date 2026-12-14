"""Quant definitions: metrics and the cost model. No framework imports."""

from __future__ import annotations

from .costs import CostModel
from .metrics import (
    cagr,
    calmar,
    equity_curve,
    hit_rate,
    max_drawdown,
    max_drawdown_days,
    psr,
    sharpe,
    sortino,
    summarise,
    total_return,
    turnover_ann,
    vol_ann,
)

__all__ = [
    "CostModel",
    "cagr",
    "calmar",
    "equity_curve",
    "hit_rate",
    "max_drawdown",
    "max_drawdown_days",
    "psr",
    "sharpe",
    "sortino",
    "summarise",
    "total_return",
    "turnover_ann",
    "vol_ann",
]
