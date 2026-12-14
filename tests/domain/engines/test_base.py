"""One fill model: reference price, costs and liquidity rejections."""

from __future__ import annotations

import pytest

from upwell.domain.engines.base import ExecutionModel, Fill, Order, Rejection
from upwell.domain.quant.costs import CostModel


def test_next_open_fill_pays_costs_on_the_buy() -> None:
    model = ExecutionModel(CostModel(commission_bps=100), fill="next_open")
    bar = {"open": 100.0, "high": 102.0, "low": 99.0, "close": 101.0, "volume": 10_000}
    fill = model.fill_order(Order("eq_us_X", "buy", 1.0, "2024-01-01"), bar, adv=10_000)
    assert isinstance(fill, Fill)
    assert fill.price == pytest.approx(101.0)
    assert fill.cost == pytest.approx(1.0)


def test_a_sell_fills_below_the_reference() -> None:
    model = ExecutionModel(CostModel(commission_bps=100))
    bar = {"open": 100.0, "close": 100.0, "volume": 1000}
    fill = model.fill_order(Order("eq_us_X", "sell", 1.0, "2024-01-01"), bar, adv=1000)
    assert isinstance(fill, Fill)
    assert fill.price < 100.0


def test_participation_cap_rejects_a_large_order() -> None:
    model = ExecutionModel(participation_cap=0.05)
    bar = {"open": 100.0, "close": 100.0, "volume": 10}
    result = model.fill_order(Order("eq_us_X", "buy", 1.0, "2024-01-01"), bar, adv=10)
    assert isinstance(result, Rejection)
    assert result.reason == "participation cap"


def test_zero_liquidity_is_rejected() -> None:
    model = ExecutionModel()
    bar = {"open": 100.0, "close": 100.0}
    result = model.fill_order(Order("eq_us_X", "buy", 1.0, "2024-01-01"), bar, adv=0)
    assert isinstance(result, Rejection)
    assert result.reason == "no liquidity"
