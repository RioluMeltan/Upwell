"""Binance public bars: zero key, cached-first, injected fetcher for offline tests."""

from __future__ import annotations

import os
from datetime import UTC, datetime

import pytest

from upwell.domain.core.artifact import ArtifactStore
from upwell.domain.core.errors import ConfigError, LookAheadError
from upwell.domain.core.tables import read_table_rows
from upwell.domain.data.instruments import InstrumentMaster
from upwell.domain.data.sources.binance import BinanceSource
from upwell.domain.data.store import LakeStore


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


def make_source(tmp_path, payload=None):
    calls: list[tuple[str, dict]] = []

    def fetch(url: str, params: dict):
        calls.append((url, params))
        return klines() if payload is None else payload

    lake = LakeStore(tmp_path / "data")
    master = InstrumentMaster()
    store = ArtifactStore("run_bin", root=tmp_path)
    source = BinanceSource(lake, master, store, fetch=fetch)
    return source, master, store, calls


def test_binance_pairs_resolve_to_instruments(tmp_path) -> None:
    source, master, _, _ = make_source(tmp_path)
    instrument = source.instrument("BTCUSDT")
    assert instrument.instrument_id == "cx_binance_BTC-USDT"
    assert master.get("cx_binance_BTC-USDT").quote == "USDT"
    assert source.instrument("BTC-USDT").instrument_id == instrument.instrument_id


def test_a_usd_pair_is_refused_with_the_correct_quote(tmp_path) -> None:
    source, _, _, _ = make_source(tmp_path)
    with pytest.raises(ConfigError, match="USDT"):
        source.instrument("BTC-USD")


def test_bars_fetch_then_cache(tmp_path) -> None:
    source, master, store, calls = make_source(tmp_path)
    instrument = source.instrument("BTCUSDT")
    artifact = source.bars(
        instrument_ids=[instrument.instrument_id],
        start="2024-01-01",
        end="2024-01-03",
        freq="1d",
        adjustment="none",
        fields=None,
        as_of="2024-01-03T23:59:59Z",
    )
    rows = read_table_rows(store, artifact)
    assert len(rows) == 3
    assert rows[0]["ts"] == "2024-01-01"
    assert rows[0]["close"] == 100.0
    assert artifact.provenance.args["source"] == "binance"
    assert artifact.provenance.data_hash
    assert len(calls) == 1
    url, params = calls[0]
    assert url.endswith("/api/v3/klines")
    assert params["symbol"] == "BTCUSDT"
    assert params["interval"] == "1d"

    source.bars(
        instrument_ids=[instrument.instrument_id],
        start="2024-01-01",
        end="2024-01-03",
        freq="1d",
        adjustment="none",
        fields=None,
        as_of="2024-01-03T23:59:59Z",
    )
    assert len(calls) == 1  # the lake answered the second request


def test_a_future_end_is_refused(tmp_path) -> None:
    source, _, _, calls = make_source(tmp_path)
    instrument = source.instrument("BTCUSDT")
    with pytest.raises(LookAheadError):
        source.bars(
            instrument_ids=[instrument.instrument_id],
            start="2024-01-01",
            end="2024-01-05",
            freq="1d",
            adjustment="none",
            fields=None,
            as_of="2024-01-03T23:59:59Z",
        )
    assert calls == []


@pytest.mark.network
@pytest.mark.skipif(not os.environ.get("UPWELL_NETWORK"), reason="set UPWELL_NETWORK=1")
def test_live_binance_smoke(tmp_path) -> None:
    source, _, store, _ = make_source(tmp_path)
    source.fetch = BinanceSource._http_get
    instrument = source.instrument("BTCUSDT")
    artifact = source.bars(
        instrument_ids=[instrument.instrument_id],
        start="2024-01-01",
        end="2024-01-03",
        freq="1d",
        adjustment="none",
        fields=None,
        as_of="2024-01-03T23:59:59Z",
    )
    assert read_table_rows(store, artifact)
