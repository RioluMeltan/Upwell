"""Deflated Sharpe corrects for how many trials produced the winner."""

from __future__ import annotations

import math

import pytest

from upwell.domain.quant.metrics import deflated_sharpe, psr, summarise

RETURNS = [0.01, -0.02, 0.03, 0.01, -0.01, 0.02, 0.0, -0.015, 0.025, 0.012]


def test_one_trial_matches_the_psr() -> None:
    assert deflated_sharpe(RETURNS, n_trials=1, periods_per_year=252) == pytest.approx(
        psr(RETURNS, 252)
    )


def test_more_trials_deflate_more() -> None:
    values = [
        deflated_sharpe(RETURNS, n_trials=n, periods_per_year=252) for n in (2, 10, 100, 1000)
    ]
    assert all(value is not None for value in values)
    assert values == sorted(values, reverse=True)
    assert values[0] > values[-1]


def test_deflation_is_a_probability() -> None:
    value = deflated_sharpe(RETURNS, n_trials=50, periods_per_year=252)
    assert value is not None
    assert 0.0 <= value <= 1.0


def test_degenerate_inputs_return_none() -> None:
    assert deflated_sharpe([], n_trials=10, periods_per_year=252) is None
    assert deflated_sharpe([0.01] * 50, n_trials=10, periods_per_year=252) is None
    assert deflated_sharpe(RETURNS, n_trials=0, periods_per_year=252) is None


def test_a_long_strong_sample_survives_deflation() -> None:
    """A real edge over 1,000 bars is not erased by a six-trial grid."""
    returns = [0.006, 0.008] * 500
    value = deflated_sharpe(returns, n_trials=6, periods_per_year=252)
    assert value is not None
    assert value > 0.99


def test_summarise_carries_n_trials_and_dsr() -> None:
    single = summarise(RETURNS, 252)
    assert single["n_trials"] == 1
    assert single["dsr"] is None

    swept = summarise(RETURNS, 252, n_trials=64)
    assert swept["n_trials"] == 64
    assert swept["dsr"] is not None
    assert swept["dsr"] <= (psr(RETURNS, 252) or 0.0) + math.ulp(1.0)
