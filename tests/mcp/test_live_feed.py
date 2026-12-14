"""The toolbox can switch to the live Binance feed without a key."""

from __future__ import annotations

from datetime import UTC, datetime

from upwell.domain.core.clock import FixedClock
from upwell.mcp.toolbox import Toolbox


def klines(days: int = 3) -> list[list[object]]:
    start = int(datetime(2024, 1, 1, tzinfo=UTC).timestamp() * 1000)
    return [
        [
            start + index * 86_400_000,
            "100.0",
            "110.0",
            "90.0",
            str(100.0 + index),
            "12.5",
            start + (index + 1) * 86_400_000 - 1,
            "0",
            0,
            "0",
            "0",
            "0",
        ]
        for index in range(days)
    ]


def test_live_binance_bars_and_backtest(tmp_path) -> None:
    toolbox = Toolbox(tmp_path, clock=FixedClock(datetime(2026, 12, 14, 9, 0, tzinfo=UTC)))
    toolbox.open_run("live")
    assert toolbox._binance is not None
    calls: list[str] = []

    def fetch(url: str, params: dict):
        calls.append(params["symbol"])
        return klines()

    toolbox._binance.fetch = fetch
    handle = toolbox.bars(
        ["BTCUSDT"],
        "2024-01-01",
        "2024-01-03",
        "2024-01-03T23:59:59Z",
        feed="binance",
    )
    assert handle["rows"] == 3
    assert handle["provenance"]["args"]["source"] == "binance"
    assert calls == ["BTCUSDT"]

    toolbox.bars(
        ["BTCUSDT"],
        "2024-01-01",
        "2024-01-03",
        "2024-01-03T23:59:59Z",
        feed="binance",
    )
    assert calls == ["BTCUSDT"]  # cached

    result = toolbox.backtest(handle["id"], params={"lookback": 1})["result"]
    assert result["spec"]["annualisation"] == 365


def test_unknown_feed_names_what_is_available(tmp_path) -> None:
    import pytest

    from upwell.domain.core.errors import ConfigError

    toolbox = Toolbox(tmp_path, clock=FixedClock(datetime(2026, 12, 14, 9, 0, tzinfo=UTC)))
    toolbox.open_run("live")
    with pytest.raises(ConfigError, match="demo and binance"):
        toolbox.bars(["SPY"], "2024-01-01", "2024-01-03", "2024-01-03", feed="alpaca")
