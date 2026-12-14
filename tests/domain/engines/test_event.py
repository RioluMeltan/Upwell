"""The event engine runs on a DataView per decision bar and structurally rejects leaks."""

from __future__ import annotations

import pytest

from upwell.domain.core.artifact import ArtifactStore
from upwell.domain.core.errors import LookAheadError
from upwell.domain.core.tables import read_table_rows
from upwell.domain.engines.event import event_backtest
from upwell.domain.quant.costs import CostModel

TREND = [100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113]


def bars(closes: list[float], volume: float = 10_000.0) -> list[dict]:
    return [
        {
            "instrument_id": "eq_us_SPY",
            "ts": f"2024-01-{index + 1:02d}",
            "open": close,
            "high": close,
            "low": close,
            "close": close,
            "volume": volume,
        }
        for index, close in enumerate(closes)
    ]


def run(tmp_path, strategy: str = "momentum", **overrides):
    store = ArtifactStore("run_event", root=tmp_path)
    options = {
        "store": store,
        "strategy": strategy,
        "params": {"lookback": 2},
        "costs": CostModel(),
        "annualisation": 252,
        "data_hash": "d1",
    }
    options.update(overrides)
    return event_backtest(bars(TREND), **options), store


def test_event_backtest_returns_one_result_and_artifacts(tmp_path) -> None:
    result, store = run(tmp_path)
    assert result.spec["engine"] == "event"
    assert result.metrics["n_trades"] >= 1
    equity = read_table_rows(store, result.equity)
    assert len(equity) == len(TREND)
    assert equity[0]["equity"] == pytest.approx(1.0)


def test_a_trending_series_earns_a_positive_return(tmp_path) -> None:
    result, _ = run(tmp_path)
    assert result.metrics["total_return"] > 0


def test_the_leaky_strategy_is_rejected_by_the_dataview_guard(tmp_path) -> None:
    with pytest.raises(LookAheadError):
        run(tmp_path, strategy="momentum_next_close")


def test_a_rejected_fill_leaves_the_position_unchanged(tmp_path) -> None:
    store = ArtifactStore("run_event", root=tmp_path)
    result = event_backtest(
        bars(TREND, volume=10.0),
        store=store,
        strategy="momentum",
        params={"lookback": 2, "participation_cap": 0.05},
        costs=CostModel(),
        annualisation=252,
        data_hash="d1",
    )
    assert result.metrics["n_trades"] == 0
    assert result.warnings
    assert "participation cap" in result.warnings[0]
