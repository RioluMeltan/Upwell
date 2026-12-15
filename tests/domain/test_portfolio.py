"""Portfolio construction and rebalancing with lots, drift bands and costs."""

from __future__ import annotations

import math

import pytest

from upwell.domain.core.errors import ConfigError
from upwell.domain.portfolio import PortfolioConstraints, optimize, rebalance
from upwell.domain.quant.costs import CostModel


def test_min_var_analytic_weights_and_constraints() -> None:
    cov = [[0.04, 0.01], [0.01, 0.09]]
    result = optimize(method="min_var", cov=cov, assets=["A", "B"])
    weights = result["weights"]
    # w proportional to Sigma^-1 1 -> [0.08, 0.03] -> [8/11, 3/11]
    assert weights["A"] == pytest.approx(8.0 / 11.0, abs=1e-6)
    assert weights["B"] == pytest.approx(3.0 / 11.0, abs=1e-6)
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-9)
    assert all(value >= -1e-10 for value in weights.values())
    ex_ante = result["ex_ante"]
    assert ex_ante["variance"] > 0.0
    assert ex_ante["volatility_ann"] == pytest.approx(ex_ante["volatility"] * math.sqrt(252.0))
    expected_variance = (8.0 / 11.0) ** 2 * 0.04 + 2 * (8.0 / 11.0) * (3.0 / 11.0) * 0.01
    expected_variance += (3.0 / 11.0) ** 2 * 0.09
    assert ex_ante["variance"] == pytest.approx(expected_variance, rel=1e-6)
    assert ex_ante["volatility_ann"] == pytest.approx(
        math.sqrt(expected_variance * 252.0), rel=1e-6
    )
    assert ex_ante["risk_contribution_pct"]["A"] + ex_ante["risk_contribution_pct"]["B"] == (
        pytest.approx(1.0, abs=1e-9)
    )

    capped = optimize(method="min_var", cov=cov, assets=["A", "B"], constraints={"max_weight": 0.5})
    assert capped["weights"]["A"] == pytest.approx(0.5, abs=1e-6)
    assert capped["weights"]["B"] == pytest.approx(0.5, abs=1e-6)

    dataclass_constraints = optimize(
        method="min_var",
        cov=cov,
        assets=["A", "B"],
        constraints=PortfolioConstraints(long_only=True, min_weight=0.5, max_weight=0.75),
    )
    assert dataclass_constraints["weights"]["A"] == pytest.approx(0.5, abs=1e-6)
    assert dataclass_constraints["weights"]["B"] == pytest.approx(0.5, abs=1e-6)


def test_max_sharpe_matches_tangency_portfolio() -> None:
    result = optimize(
        method="max_sharpe",
        cov=[[0.01, 0.0], [0.0, 0.04]],
        expected_returns={"A": 0.05, "B": 0.05},
        assets=["A", "B"],
    )
    weights = result["weights"]
    assert weights["A"] == pytest.approx(0.8, abs=1e-5)
    assert weights["B"] == pytest.approx(0.2, abs=1e-5)
    ex_ante = result["ex_ante"]
    assert ex_ante["expected_return"] == pytest.approx(0.05, abs=1e-8)
    assert ex_ante["variance"] == pytest.approx(0.008, abs=1e-7)
    assert ex_ante["volatility"] == pytest.approx(math.sqrt(0.008), abs=1e-7)
    assert ex_ante["sharpe"] == pytest.approx(0.05 / math.sqrt(0.008), rel=1e-6)
    assert ex_ante["expected_return_ann"] == pytest.approx(0.05 * 252)

    capped = optimize(
        method="max_sharpe",
        cov=[[0.01, 0.0], [0.0, 0.04]],
        expected_returns={"A": 0.05, "B": 0.05},
        assets=["A", "B"],
        constraints={"max_weight": 0.6},
    )
    assert capped["weights"]["A"] <= 0.6 + 1e-6
    assert sum(capped["weights"].values()) == pytest.approx(1.0, abs=1e-9)


def test_risk_parity_equalises_risk_contributions() -> None:
    diagonal = optimize(
        method="risk_parity",
        cov=[[0.01, 0.0], [0.0, 0.04]],
        assets=["A", "B"],
    )
    assert diagonal["weights"]["A"] == pytest.approx(2.0 / 3.0, abs=1e-6)
    assert diagonal["weights"]["B"] == pytest.approx(1.0 / 3.0, abs=1e-6)
    contributions = diagonal["ex_ante"]["risk_contribution"]
    assert contributions["A"] == pytest.approx(contributions["B"], rel=1e-6)
    assert diagonal["ex_ante"]["risk_contribution_pct"]["A"] == pytest.approx(0.5, abs=1e-6)

    correlated = optimize(
        method="risk_parity",
        cov=[[0.04, 0.01], [0.01, 0.09]],
        assets=["A", "B"],
    )
    rc = correlated["ex_ante"]["risk_contribution"]
    assert rc["A"] == pytest.approx(rc["B"], rel=1e-5)
    assert sum(correlated["weights"].values()) == pytest.approx(1.0, abs=1e-9)


def test_black_litterman_views_tilt_weights() -> None:
    cov = [[0.04, 0.0], [0.0, 0.04]]
    views = {"p": [[1.0, -1.0]], "q": [0.10], "omega": [[0.0001]]}
    result = optimize(
        method="black_litterman",
        cov=cov,
        assets=["A", "B"],
        market_weights={"A": 0.5, "B": 0.5},
        views=views,
    )
    assert result["weights"]["A"] > result["weights"]["B"]
    assert sum(result["weights"].values()) == pytest.approx(1.0, abs=1e-9)
    diagnostics = result["diagnostics"]
    assert diagnostics["n_views"] == 1
    assert diagnostics["prior_returns"]["A"] == pytest.approx(0.05)
    assert diagnostics["prior_returns"]["B"] == pytest.approx(0.05)
    assert diagnostics["posterior_returns"]["A"] > diagnostics["posterior_returns"]["B"]
    assert all(math.isfinite(value) for value in diagnostics["posterior_returns"].values())

    list_view = optimize(
        method="black_litterman",
        cov=cov,
        assets=["A", "B"],
        market_weights={"A": 0.5, "B": 0.5},
        views=[{"assets": {"A": 1.0, "B": -1.0}, "expected_return": 0.10, "confidence": 0.8}],
    )
    assert list_view["weights"]["A"] > list_view["weights"]["B"]
    assert list_view["diagnostics"]["n_views"] == 1

    no_views = optimize(
        method="black_litterman",
        cov=cov,
        assets=["A", "B"],
        market_weights={"A": 0.5, "B": 0.5},
    )
    assert no_views["diagnostics"]["n_views"] == 0
    assert no_views["weights"]["A"] == pytest.approx(0.5, abs=1e-4)
    assert no_views["weights"]["B"] == pytest.approx(0.5, abs=1e-4)


def test_optimize_moments_from_returns_and_input_errors() -> None:
    returns = {"A": [0.01, 0.02, -0.01, 0.0], "B": [0.0, -0.01, 0.02, 0.01]}
    result = optimize(returns, method="min_var")
    assert result["assets"] == ["A", "B"]
    assert sum(result["weights"].values()) == pytest.approx(1.0, abs=1e-9)
    assert result["ex_ante"]["expected_return_ann"] == pytest.approx(
        result["ex_ante"]["expected_return"] * 252
    )

    with pytest.raises(ConfigError, match="unknown optimize method"):
        optimize(cov=[[1.0]], assets=["A"], method="magic")
    with pytest.raises(ConfigError, match="unknown constraint"):
        optimize(cov=[[1.0]], assets=["A"], constraints={"leverage": 3.0})
    with pytest.raises(ValueError, match="infeasible"):
        optimize(
            cov=[[1.0, 0.0], [0.0, 1.0]],
            assets=["A", "B"],
            constraints={"max_weight": 0.3},
        )
    with pytest.raises(ValueError, match="positive semi-definite"):
        optimize(cov=[[1.0, 2.0], [2.0, 1.0]], assets=["A", "B"])
    with pytest.raises(ValueError, match="max_sharpe"):
        optimize(cov=[[0.0, 0.0], [0.0, 0.0]], assets=["A", "B"], method="max_sharpe")


def test_rebalance_produces_lot_rounded_trades_with_cost() -> None:
    result = rebalance(
        weights={"A": 0.5, "B": 0.3, "C": 0.2},
        positions={"A": 40, "B": 50, "C": 0},
        lots={"A": 1, "B": 5, "C": 10},
        drift_band=0.0,
        costs=CostModel(commission_bps=10, spread_bps=2),
        prices={"A": 10.0, "B": 20.0, "C": 5.0},
        equity=1000.0,
    )
    assert result["n_trades"] == 3
    trades = {trade["symbol"]: trade for trade in result["trades"]}
    assert trades["A"]["side"] == "buy"
    assert trades["A"]["qty"] == pytest.approx(10.0)
    assert trades["A"]["lots"] == pytest.approx(10.0)
    assert trades["B"]["side"] == "sell"
    assert trades["B"]["qty"] == pytest.approx(35.0)
    assert trades["B"]["lots"] == pytest.approx(7.0)
    assert trades["C"]["side"] == "buy"
    assert trades["C"]["qty"] == pytest.approx(40.0)
    assert trades["C"]["lots"] == pytest.approx(4.0)
    assert result["traded_notional"] == pytest.approx(1000.0)
    assert result["cost_bps"] == pytest.approx(11.0)
    assert result["estimated_cost"] == pytest.approx(1.1)
    assert sum(trade["estimated_cost"] for trade in result["trades"]) == pytest.approx(1.1)
    assert result["cost_model"]["commission_bps"] == 10.0


def test_rebalance_drift_band_and_position_formats() -> None:
    inside_band = rebalance(
        weights={"A": 0.5, "B": 0.5},
        positions={"A": 52, "B": 48},
        lots=1,
        drift_band=0.05,
        costs=CostModel(commission_bps=10),
        prices={"A": 10.0, "B": 10.0},
        equity=1000.0,
    )
    assert inside_band["trades"] == []
    assert inside_band["estimated_cost"] == 0.0
    assert inside_band["n_trades"] == 0

    outside_band = rebalance(
        weights={"A": 0.5, "B": 0.5},
        positions={"A": {"qty": 52, "price": 10.0}, "B": {"qty": 48, "price": 10.0}},
        lots=1,
        drift_band=0.01,
        costs=CostModel(commission_bps=10),
        equity=1000.0,
    )
    assert outside_band["n_trades"] == 2
    sides = {trade["symbol"]: trade["side"] for trade in outside_band["trades"]}
    assert sides == {"A": "sell", "B": "buy"}
    assert outside_band["estimated_cost"] == pytest.approx(0.04)


def test_rebalance_sqrt_impact_cost_and_dict_costs() -> None:
    result = rebalance(
        weights={"A": 1.0},
        positions={},
        lots=100,
        drift_band=0.0,
        costs={"slippage": "sqrt_impact", "impact_coef": 0.1},
        prices={"A": 10.0},
        equity=1000.0,
        adv={"A": 100_000.0},
    )
    assert result["n_trades"] == 1
    trade = result["trades"][0]
    assert trade["qty"] == pytest.approx(100.0)
    assert trade["lots"] == pytest.approx(1.0)
    assert trade["notional"] == pytest.approx(1000.0)
    # 1000 / 100000 = 1% participation -> 0.1 * sqrt(0.01) * 10_000 = 100 bps
    assert trade["cost_bps"] == pytest.approx(100.0)
    assert trade["estimated_cost"] == pytest.approx(10.0)
    assert result["estimated_cost"] == pytest.approx(10.0)


def test_rebalance_skips_below_min_ticket() -> None:
    result = rebalance(
        weights={"A": 0.01},
        positions={},
        lots=1,
        costs=CostModel(commission_bps=1, min_ticket=100.0),
        prices={"A": 10.0},
        equity=1000.0,
    )
    assert result["trades"] == []
    assert result["skipped"][0]["reason"] == "below_min_ticket"


def test_optimize_weights_rebalance_into_costed_trade_list() -> None:
    optimized = optimize(
        method="min_var",
        cov=[[0.04, 0.01], [0.01, 0.09]],
        assets=["A", "B"],
    )
    trades = rebalance(
        weights=optimized["weights"],
        positions={},
        lots=1,
        drift_band=0.02,
        costs=CostModel(commission_bps=5, spread_bps=1),
        prices={"A": 100.0, "B": 50.0},
        equity=100_000.0,
    )
    assert trades["n_trades"] > 0
    assert trades["estimated_cost"] > 0.0
    assert math.isfinite(trades["estimated_cost"])
    assert "cost_model" in trades
    assert "estimated_cost" in trades
