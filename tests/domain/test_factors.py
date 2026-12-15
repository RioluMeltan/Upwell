"""Factor DSL: safe compilation, cross-sectional evaluation, HAC and decay."""

from __future__ import annotations

import math
import random
from datetime import date, timedelta
from typing import Any

import pytest

from upwell.domain.core.errors import ConfigError
from upwell.domain.factors import (
    clear_registry,
    compile_factor,
    define_factor,
    evaluate_factor,
    factor_correlation,
    factor_eval,
    list_factors,
    show_factor,
)


def _zscore_row(row: list[float]) -> list[float]:
    mean = sum(row) / len(row)
    variance = sum((value - mean) ** 2 for value in row) / len(row)
    std = math.sqrt(variance) if variance > 0 else 1.0
    return [(value - mean) / std for value in row]


def _synthetic_panel() -> tuple[dict[str, Any], list[str]]:
    rng = random.Random(7)
    n_dates, n_assets = 90, 6
    dates = [(date(2024, 1, 1) + timedelta(days=t)).isoformat() for t in range(n_dates)]
    signal = [[rng.gauss(0.0, 1.0) for _ in range(n_assets)] for _ in range(n_dates)]
    noise = [[rng.gauss(0.0, 0.35) for _ in range(n_assets)] for _ in range(n_dates)]
    close = [[100.0 + 10.0 * i for i in range(n_assets)] for _ in range(n_dates)]
    for t in range(n_dates - 1):
        z = _zscore_row(signal[t])
        for i in range(n_assets):
            next_return = 0.01 * z[i] + 0.002 * noise[t][i]
            close[t + 1][i] = close[t][i] * (1.0 + next_return)
    volume = [[rng.uniform(1e5, 2e5) for _ in range(n_assets)] for _ in range(n_dates)]
    panel = {"signal": signal, "close": close, "volume": volume}
    return panel, dates


def setup_function() -> None:
    clear_registry()


def test_define_list_show_and_hashable_id() -> None:
    first = define_factor("mom5", "ts_delta(close, 5) / delay(close, 5)", fields=["close"])
    assert first.factor_id.startswith("fac_")
    assert len(first.hash) == 64
    assert first.fields == ("close",)
    assert hash(first) == hash(first)

    again = define_factor("mom5", "ts_delta(close, 5) / delay(close, 5)", fields=["close"])
    assert again.factor_id == first.factor_id
    assert again.hash == first.hash

    alias = compile_factor("ts_delta(close, 5) / delay(close, 5)")
    assert alias.factor_id == first.factor_id
    assert alias.hash == first.hash

    rows = list_factors()
    assert [row["name"] for row in rows] == ["mom5"]
    assert show_factor("mom5")["factor_id"] == first.factor_id
    assert show_factor(first.factor_id)["expr"] == first.expr

    with pytest.raises(ConfigError, match="already defined"):
        define_factor("mom5", "close / delay(close, 1)")
    with pytest.raises(ConfigError, match="unknown factor"):
        show_factor("missing")


def test_evaluate_arithmetic_cross_sectional_and_time_series() -> None:
    panel = {
        "close": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        "volume": [[2.0, 2.0, 2.0], [1.0, 1.0, 1.0]],
    }
    arithmetic = evaluate_factor("2 * close + 1", panel)
    assert arithmetic == [[3.0, 5.0, 7.0], [9.0, 11.0, 13.0]]

    ranked = evaluate_factor("rank(close)", panel)
    assert ranked is not None
    assert ranked[0] == pytest.approx([1.0 / 3.0, 2.0 / 3.0, 1.0])

    zscored = evaluate_factor("zscore(close)", panel)
    assert zscored is not None
    assert zscored[0] == pytest.approx([-math.sqrt(1.5), 0.0, math.sqrt(1.5)])

    mean_two = evaluate_factor("ts_mean(close, 2)", panel)
    assert mean_two[0] == [None, None, None]
    assert mean_two[1] == pytest.approx([2.5, 3.5, 4.5])

    delayed = evaluate_factor("delay(close, 1)", panel)
    assert delayed[1] == pytest.approx([1.0, 2.0, 3.0])

    delta = evaluate_factor("ts_delta(close, 1)", panel)
    assert delta[1] == pytest.approx([3.0, 3.0, 3.0])

    combined = evaluate_factor("close / delay(close, 1) - 1", panel)
    assert combined is not None
    assert combined[1] == pytest.approx([3.0, 1.5, 1.0])

    clipped = evaluate_factor("clip(close, 2, 5)", panel)
    assert clipped == [[2.0, 2.0, 3.0], [4.0, 5.0, 5.0]]


@pytest.mark.parametrize(
    "expr",
    [
        "__import__('os').system('echo pwned')",
        "close.__class__",
        "(lambda x: x)(close)",
        "close[0]",
        "open('secrets.txt')",
        "'literal'",
        "close ** 2",
        "close % 2",
        "close + 1; import os",
        "ts_mean(close, -1)",
        "ts_mean(close, 1.5)",
        "mystery(close)",
        "rank(close, 2)",
        "",
    ],
)
def test_dsl_rejects_injection_and_unsafe_syntax(expr: str) -> None:
    with pytest.raises(ConfigError):
        compile_factor(expr, fields=["close"])


def test_dsl_rejects_unknown_names_at_define_and_evaluate() -> None:
    with pytest.raises(ConfigError, match="unknown field"):
        compile_factor("close + mystery", fields=["close"])
    factor = compile_factor("close + mystery")
    with pytest.raises(ConfigError, match="unknown field"):
        evaluate_factor(factor, {"close": [[1.0, 2.0], [3.0, 4.0]]})
    with pytest.raises(ConfigError, match="reserved function"):
        compile_factor("rank")


def test_factor_eval_rank_ic_hac_decay_and_turnover() -> None:
    factor = define_factor("signal_rank", "rank(signal) + 0.1 * zscore(signal)")
    panel, dates = _synthetic_panel()
    result = factor_eval(factor, panel, horizon=1, groups=5, dates=dates)

    assert result["factor"]["name"] == "signal_rank"
    assert result["factor"]["factor_id"] == factor.factor_id
    assert result["n_periods"] >= 80
    assert result["rank_ic"] is not None and result["rank_ic"] > 0.5
    assert result["ic"] is not None and result["ic"] > 0.5
    assert result["icir"] is not None and result["icir"] > 0.0
    assert result["hac_t"] is not None and result["hac_t"] > 3.0
    assert result["hac_se"] is not None and result["hac_se"] > 0.0
    assert result["hac_lags"] >= 0

    decay = result["decay"]
    assert {"1", "2", "3", "5"}.issubset(decay)
    assert decay["1"] is not None and decay["5"] is not None
    assert decay["1"] > 0.0
    assert decay["1"] > decay["5"]

    assert result["turnover"] is not None
    assert 0.0 <= result["turnover"] <= 1.0
    assert set(result["turnover_by_group"]) == {"0", "1", "2", "3", "4"}
    assert all(value is not None for value in result["turnover_by_group"].values())
    assert all(
        0.0 <= value <= 1.0 for value in result["turnover_by_group"].values() if value is not None
    )

    structured = {"fields": panel, "dates": dates}
    from_structured = factor_eval(factor, structured, horizon=1, groups=5)
    assert from_structured["rank_ic"] == pytest.approx(result["rank_ic"])
    assert from_structured["hac_t"] == pytest.approx(result["hac_t"])

    earlier = factor_eval(factor, panel, horizon=1, groups=3, dates=dates, as_of=dates[9])
    assert earlier["n_periods"] < result["n_periods"]
    assert earlier["n_periods"] <= 10
    assert set(earlier["turnover_by_group"]) == {"0", "1", "2"}
    assert earlier["hac_t"] is not None and math.isfinite(earlier["hac_t"])


def test_factor_eval_as_of_point_in_time_and_input_errors() -> None:
    panel, dates = _synthetic_panel()
    factor = define_factor("signal_rank", "rank(signal)")
    with pytest.raises(ConfigError, match="dates"):
        factor_eval(factor, panel, as_of=dates[-1])
    with pytest.raises(ConfigError, match="forward_returns"):
        factor_eval(factor, {"signal": panel["signal"]})

    forward = [[0.0] * 6 for _ in range(len(dates))]
    result = factor_eval(
        factor,
        {"signal": panel["signal"]},
        forward_returns=forward,
        dates=dates,
        hac_lags=2,
        decay_horizons=[1],
    )
    assert result["n_periods"] == 0
    assert result["rank_ic"] is None
    assert result["hac_t"] is None
    assert result["hac_lags"] == 0

    with pytest.raises(ConfigError):
        factor_eval(factor, panel, groups=1)
    with pytest.raises(ConfigError):
        factor_eval(factor, panel, horizon=0)


def test_factor_correlation_and_cross_correlation_dedupe() -> None:
    panel, dates = _synthetic_panel()
    a = define_factor("rank_signal", "rank(signal)")
    b = define_factor("z_signal", "zscore(signal)")
    correlation = factor_correlation(a, b, panel, dates=dates)
    assert correlation is not None and correlation > 0.9

    result = factor_eval(
        a,
        panel,
        dates=dates,
        other_factors={"z_signal": b},
    )
    assert result["cross_correlation"]["z_signal"] is not None
    assert result["cross_correlation"]["z_signal"] > 0.9
