"""Metrics are defined once, in one module, annualised by the venue's calendar."""

from __future__ import annotations

import math

import pytest

from upwell.domain.quant.metrics import (
    cagr,
    equity_curve,
    hit_rate,
    max_drawdown,
    psr,
    sharpe,
    sortino,
    summarise,
    total_return,
    vol_ann,
)

RETURNS = [0.01, -0.02, 0.03, 0.01, -0.01]


def test_total_return_compounds() -> None:
    assert total_return([0.1, 0.1]) == pytest.approx(0.21)


def test_equity_curve_starts_at_one() -> None:
    curve = equity_curve([0.1, -0.1])
    assert curve[0] == pytest.approx(1.0)
    assert curve[-1] == pytest.approx(0.99)


def test_max_drawdown_is_negative_for_a_loss() -> None:
    assert max_drawdown([0.1, -0.2, 0.05]) < 0


def test_annualisation_flows_through_every_metric() -> None:
    equity = vol_ann(RETURNS, 252)
    crypto = vol_ann(RETURNS, 365)
    assert equity is not None and crypto is not None
    assert crypto / equity == pytest.approx(math.sqrt(365 / 252))
    equity_sharpe = sharpe(RETURNS, 252)
    crypto_sharpe = sharpe(RETURNS, 365)
    assert equity_sharpe is not None and crypto_sharpe is not None
    assert crypto_sharpe / equity_sharpe == pytest.approx(math.sqrt(365 / 252))


def test_zero_variance_returns_no_sharpe() -> None:
    assert sharpe([0.01] * 100, 252) is None
    assert sortino([0.01] * 100, 252) is None


def test_sortino_ignores_upside_volatility() -> None:
    assert sortino([0.01, 0.01, -0.01], 252) > 0


def test_hit_rate_counts_positive_periods() -> None:
    assert hit_rate([0.01, 0.0, -0.01, 0.02]) == pytest.approx(0.5)


def test_cagr_is_zero_for_flat_returns() -> None:
    assert cagr([0.0] * 252, 252) == pytest.approx(0.0)


def test_psr_is_a_probability() -> None:
    value = psr(RETURNS, 252)
    assert value is not None
    assert 0.0 <= value <= 1.0


def test_summarise_carries_the_headline_numbers() -> None:
    metrics = summarise(RETURNS, 252, cost_returns=[0.001] * len(RETURNS))
    assert metrics["sharpe"] is not None
    assert metrics["n_trials"] == 1
    assert metrics["dsr"] is None
    assert metrics["cost_drag_ann"] == pytest.approx(-0.252)
    assert "cost_drag_ann" in metrics


def test_empty_returns_do_not_crash() -> None:
    assert total_return([]) == 0.0
    assert vol_ann([], 252) is None
    assert sharpe([], 252) is None
