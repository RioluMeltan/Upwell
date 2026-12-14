"""Publication lag changes the result; the lag-0 and lag-1 runs are both valid."""

from __future__ import annotations

from upwell.domain.core.artifact import ArtifactStore
from upwell.domain.engines.news import news_backtest
from upwell.domain.quant.costs import CostModel

DATES = [f"2024-01-{day:02d}" for day in range(2, 22)]
CLOSES = [
    100,
    101,
    102,
    103,
    104,
    103,
    102,
    103,
    104,
    105,
    106,
    105,
    104,
    105,
    106,
    107,
    106,
    105,
    106,
    107,
]


def bars() -> list[dict]:
    return [
        {
            "instrument_id": "eq_us_SPY",
            "ts": date,
            "open": close,
            "high": close,
            "low": close,
            "close": close,
            "volume": 1_000_000.0,
        }
        for date, close in zip(DATES, CLOSES, strict=True)
    ]


def scores() -> list[dict]:
    out = []
    for index, date in enumerate(DATES):
        out.append(
            {
                "published_at": f"{date}T23:00:00.000000Z",
                "score": 1.0 if index % 4 in {0, 1} else -1.0,
            }
        )
    return out


def run(tmp_path, lag: int):
    store = ArtifactStore("run_news", root=tmp_path / f"lag{lag}")
    return news_backtest(
        bars(),
        scores(),
        store=store,
        lag_sessions=lag,
        costs=CostModel(),
        annualisation=252,
        data_hash="d1",
    )


def test_lag_zero_and_lag_one_produce_different_results(tmp_path) -> None:
    without = run(tmp_path, 0)
    with_lag = run(tmp_path, 1)
    assert without.spec["lag_sessions"] == 0
    assert with_lag.spec["lag_sessions"] == 1
    assert without.metrics["total_return"] != with_lag.metrics["total_return"]


def test_news_result_is_one_envelope_with_trades(tmp_path) -> None:
    result = run(tmp_path, 1)
    assert result.schema == "upwell.result.v1"
    assert result.strategy["name"] == "news_signal"
    assert result.metrics["n_trades"] >= 1
