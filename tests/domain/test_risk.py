"""Risk block: VaR/CVaR, Kelly and factor-beta stress scenarios."""

from __future__ import annotations

import math

import pytest

from upwell.domain.quant.risk import cvar, kelly, kelly_fraction, stress_test, var, var_cvar


def test_historical_var_cvar_match_known_values() -> None:
    returns = [-0.02, 0.0, 0.02]
    result = var_cvar(returns, confidence=0.95, method="historical")
    # sorted [-0.02, 0, 0.02], 5% quantile = -0.018
    assert result["var"] == pytest.approx(0.018)
    assert result["cvar"] == pytest.approx(0.02)
    assert var(returns, confidence=0.95) == pytest.approx(0.018)
    assert cvar(returns, confidence=0.95) == pytest.approx(0.02)

    tail = [-0.10, -0.05, 0.00, 0.05, 0.10]
    assert var(tail, confidence=0.80) == pytest.approx(0.06)
    assert cvar(tail, confidence=0.80) == pytest.approx(0.10)


def test_parametric_var_cvar_match_known_values() -> None:
    returns = [-0.02, 0.0, 0.02]  # mean 0, sample stdev exactly 0.02
    result = var_cvar(returns, confidence=0.95, method="parametric")
    assert result["var"] == pytest.approx(0.03289707253902943, rel=1e-12)
    assert result["cvar"] == pytest.approx(0.04125425615014861, rel=1e-12)
    assert result["volatility"] == pytest.approx(0.02)

    scaled = var_cvar(returns, confidence=0.95, method="parametric", horizon=4)
    assert scaled["var"] == pytest.approx(result["var"] * 2.0, rel=1e-12)
    assert scaled["cvar"] == pytest.approx(result["cvar"] * 2.0, rel=1e-12)

    drift = [-0.01, 0.01, 0.03]  # mean 0.01, sample stdev 0.02
    with_mean = var_cvar(drift, confidence=0.95, method="parametric")
    assert with_mean["var"] == pytest.approx(result["var"] - 0.01, rel=1e-12)


def test_risk_outputs_are_finite_and_validate_inputs() -> None:
    returns = [0.01, -0.02, 0.015, -0.005, 0.0, 0.02, -0.01]
    for method in ("historical", "parametric"):
        result = var_cvar(returns, confidence=0.99, method=method, horizon=5)
        assert math.isfinite(result["var"])
        assert math.isfinite(result["cvar"])
        assert result["n_obs"] == len(returns)
        assert result["horizon"] == 5
    with pytest.raises(ValueError):
        var_cvar([], confidence=0.95)
    with pytest.raises(ValueError):
        var_cvar(returns, confidence=1.0)
    with pytest.raises(ValueError):
        var_cvar(returns, method="magic")
    with pytest.raises(ValueError):
        var_cvar(returns, horizon=0)
    with pytest.raises(ValueError):
        var_cvar([0.01], method="parametric")


def test_kelly_fraction_known_values() -> None:
    returns = [-0.1, 0.3]  # mean 0.1, population variance 0.04
    assert kelly_fraction(returns) == pytest.approx(2.5)
    assert kelly_fraction(returns, risk_free=0.02) == pytest.approx(2.0)

    summary = kelly(returns)
    assert summary["fraction"] == pytest.approx(2.5)
    assert summary["half_fraction"] == pytest.approx(1.25)
    assert summary["expected_growth"] == pytest.approx(0.125)
    assert summary["expected_growth_half"] == pytest.approx(0.1 * 1.25 - 0.5 * 0.04 * 1.25 * 1.25)
    assert all(math.isfinite(value) for value in summary.values())
    assert kelly_fraction([0.01, 0.01, 0.01]) == 0.0
    with pytest.raises(ValueError):
        kelly_fraction([])


def test_stress_scenarios_use_factor_betas_and_asset_shocks() -> None:
    weights = {"A": 0.6, "B": 0.4}
    betas = {
        "A": {"rates": 1.0, "oil": 0.5},
        "B": {"rates": 0.2, "oil": 1.0},
    }
    scenarios = [
        {"name": "rates_up", "factor_shocks": {"rates": 0.02}},
        {"name": "oil_down", "factor_shocks": {"oil": -0.10}},
        {"name": "crash", "asset_shocks": {"A": -0.2, "B": -0.1}},
        {"name": "combined", "asset_shocks": {"A": -0.05}, "factor_shocks": {"rates": 0.01}},
    ]
    result = stress_test(weights, scenarios, factor_betas=betas)
    exposures = result["factor_exposures"]
    assert exposures["rates"] == pytest.approx(0.68)
    assert exposures["oil"] == pytest.approx(0.70)

    rows = {row["name"]: row for row in result["scenarios"]}
    assert rows["rates_up"]["pnl"] == pytest.approx(0.68 * 0.02)
    assert rows["oil_down"]["pnl"] == pytest.approx(0.70 * -0.10)
    assert rows["crash"]["pnl"] == pytest.approx(0.6 * -0.2 + 0.4 * -0.1)
    assert rows["combined"]["pnl"] == pytest.approx(0.6 * (-0.05 + 1.0 * 0.01) + 0.4 * (0.2 * 0.01))
    assert result["worst"]["name"] == "crash"
    assert result["worst"]["pnl"] == pytest.approx(-0.16)
    assert result["best"]["name"] == "rates_up"
    assert result["gross_exposure"] == pytest.approx(1.0)
    assert result["net_exposure"] == pytest.approx(1.0)
    for row in result["scenarios"]:
        assert all(math.isfinite(value) for value in row["contributions"].values())
        assert math.isfinite(row["pnl"])


def test_stress_scenarios_mapping_and_transposed_betas() -> None:
    result = stress_test(
        weights=[0.5, 0.5],
        assets=["A", "B"],
        scenarios={
            "rates": {"factor_shocks": {"rates": 0.02}},
            "direct": {"asset_shocks": {"A": -0.04, "B": 0.0}},
        },
        factor_betas={"rates": {"A": 1.0, "B": 0.0}},
    )
    rows = {row["name"]: row for row in result["scenarios"]}
    assert result["factor_exposures"]["rates"] == pytest.approx(0.5)
    assert rows["rates"]["pnl"] == pytest.approx(0.5 * 1.0 * 0.02)
    assert rows["direct"]["pnl"] == pytest.approx(0.5 * -0.04)
    assert result["worst"]["name"] == "direct"

    with pytest.raises(ValueError):
        stress_test({"A": 1.0}, [{"shocks": {"A": -0.1}}])
    with pytest.raises(ValueError):
        stress_test({"A": 1.0}, {"x": {"A": float("nan")}})
