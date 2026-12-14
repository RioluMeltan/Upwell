"""Costs are a model: commission, spread, slippage, impact, carry — separately."""

from __future__ import annotations

import pytest

from upwell.domain.quant.costs import CostModel


def test_commission_only_is_paid_on_a_buy() -> None:
    model = CostModel(commission_bps=100)
    assert model.fill_price("buy", 100.0, notional=1_000.0) == pytest.approx(101.0)


def test_a_sell_receives_less() -> None:
    model = CostModel(commission_bps=100)
    assert model.fill_price("sell", 100.0, notional=1_000.0) == pytest.approx(99.0)


def test_half_the_spread_is_crossed() -> None:
    model = CostModel(spread_bps=100)
    assert model.fill_price("buy", 100.0, notional=1_000.0) == pytest.approx(100.5)


def test_sqrt_impact_scales_with_participation() -> None:
    model = CostModel(slippage="sqrt_impact", impact_coef=0.1)
    # 1% of ADV -> 0.1 * sqrt(0.01) * 10_000 = 100 bps
    assert model.cost_bps("buy", notional=10_000.0, adv=1_000_000.0) == pytest.approx(100.0)


def test_linear_impact_scales_with_participation() -> None:
    model = CostModel(slippage="linear", impact_coef=0.1)
    # 1% of ADV -> 0.1 * 0.01 * 10_000 = 10 bps
    assert model.cost_bps("buy", notional=10_000.0, adv=1_000_000.0) == pytest.approx(10.0)


def test_no_impact_model_means_no_impact() -> None:
    model = CostModel(slippage="none", impact_coef=10.0)
    assert model.cost_bps("buy", notional=10_000.0, adv=1_000.0) == 0.0


def test_carry_accrues_with_days() -> None:
    model = CostModel(borrow_bps_pa=365)
    assert model.accrual(notional=10_000.0, days=1) == pytest.approx(1.0)
    assert model.accrual(notional=10_000.0, days=10) == pytest.approx(10.0)


def test_summary_round_trips_into_a_result() -> None:
    summary = CostModel(spread_bps=2.0).summary()
    assert summary["spread_bps"] == 2.0
    assert summary["slippage"] == "none"
    assert CostModel.from_dict(summary) == CostModel(spread_bps=2.0)


def test_min_ticket_is_reported() -> None:
    model = CostModel(min_ticket=100.0)
    assert model.summary()["min_ticket"] == 100.0
