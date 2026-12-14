"""The vector engine: one strategy in, one ``Result`` out, deterministic hashes."""

from __future__ import annotations

import math

import pytest

from upwell.domain.core.artifact import ArtifactStore
from upwell.domain.core.tables import read_table_rows
from upwell.domain.engines.vector import vector_backtest
from upwell.domain.quant.costs import CostModel


def bars(closes: list[float], *, symbol: str = "eq_us_SPY") -> list[dict]:
    return [
        {"instrument_id": symbol, "ts": f"2024-01-{index + 1:02d}", "open": close, "close": close}
        for index, close in enumerate(closes)
    ]


TREND = [100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111]
CHOP = [100, 101, 100, 101, 100, 101, 100, 101, 100, 101, 100, 101]


def run(tmp_path, rows, **overrides):
    store = ArtifactStore("run_91ab", root=tmp_path)
    options = {
        "store": store,
        "strategy": "momentum",
        "params": {"lookback": 2},
        "costs": CostModel(),
        "annualisation": 252,
        "seed": 8123,
        "data_hash": "d1",
    }
    options.update(overrides)
    return vector_backtest(rows, **options), store


def test_result_is_one_envelope_with_three_artifact_handles(tmp_path) -> None:
    result, store = run(tmp_path, bars(TREND))
    assert result.schema == "upwell.result.v1"
    assert result.run_id == "run_91ab"
    assert result.data_hash == "d1"
    assert result.strategy["name"] == "momentum"
    assert result.spec["annualisation"] == 252
    for artifact_id in (result.equity, result.trades, result.positions):
        assert store.get(artifact_id).kind == "table"
    equity_rows = read_table_rows(store, result.equity)
    assert len(equity_rows) == len(TREND)
    assert equity_rows[0]["equity"] == pytest.approx(1.0)


def test_a_trending_series_makes_money_and_a_chop_series_loses_or_flatlines(tmp_path) -> None:
    trend, _ = run(tmp_path / "a", bars(TREND))
    chop, _ = run(tmp_path / "b", bars(CHOP))
    assert trend.metrics["total_return"] > 0
    assert trend.metrics["total_return"] > chop.metrics["total_return"]


def test_costs_reduce_the_result(tmp_path) -> None:
    free, _ = run(tmp_path / "a", bars(TREND), costs=CostModel())
    paid, _ = run(
        tmp_path / "b",
        bars(TREND),
        costs=CostModel(commission_bps=10, spread_bps=10),
    )
    assert paid.metrics["total_return"] < free.metrics["total_return"]
    assert paid.metrics["cost_drag_ann"] < 0


def test_annualisation_is_recorded_and_changes_vol(tmp_path) -> None:
    equity, _ = run(tmp_path / "a", bars(TREND), annualisation=252)
    crypto, _ = run(tmp_path / "b", bars(TREND), annualisation=365)
    assert crypto.spec["annualisation"] == 365
    assert equity.metrics["vol_ann"] is not None and crypto.metrics["vol_ann"] is not None
    assert crypto.metrics["vol_ann"] / equity.metrics["vol_ann"] == pytest.approx(
        math.sqrt(365 / 252)
    )


def test_the_same_inputs_produce_the_same_artifact_hashes(tmp_path) -> None:
    first, first_store = run(tmp_path / "a", bars(TREND))
    second, second_store = run(tmp_path / "b", bars(TREND))
    assert first_store.get(first.equity).sha256 == second_store.get(second.equity).sha256
    assert first_store.get(first.trades).sha256 == second_store.get(second.trades).sha256
    assert first.metrics == second.metrics


def test_insufficient_history_warns_instead_of_crashing(tmp_path) -> None:
    result, _ = run(tmp_path, bars([100, 101]), params={"lookback": 20})
    assert result.warnings


def test_a_position_change_is_a_trade(tmp_path) -> None:
    result, store = run(tmp_path, bars(TREND), params={"lookback": 1})
    trades = read_table_rows(store, result.trades)
    assert trades
    assert trades[0]["side"] == "buy"
    assert trades[-1]["side"] == "sell"
    assert all(trade["instrument_id"] == "eq_us_SPY" for trade in trades)


def test_buy_and_hold_is_a_strategy_too(tmp_path) -> None:
    result, _ = run(tmp_path, bars(TREND), strategy="buy_and_hold", params={})
    assert result.strategy["name"] == "buy_and_hold"
    assert result.metrics["n_trades"] == 1


def test_unknown_strategy_is_refused(tmp_path) -> None:
    with pytest.raises(ValueError, match="strategy"):
        run(tmp_path, bars(TREND), strategy="magic")


def test_multiple_instruments_are_equal_weighted(tmp_path) -> None:
    rows = bars(TREND, symbol="eq_us_AAA") + bars(TREND, symbol="eq_us_BBB")
    result, store = run(tmp_path, rows)
    positions = read_table_rows(store, result.positions)
    weights = {row["weight"] for row in positions if row["ts"] == "2024-01-12"}
    assert weights == {0.5}
