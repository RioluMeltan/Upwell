"""Binance public market data — the zero-key live source for crypto.

Uses ``data-api.binance.vision`` (public market data, no account). Every request
is cached into the parquet lake; a second call for a covered window never
touches the network. The fetcher is injectable so tests stay offline.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Any, cast

from upwell._optional import require
from upwell.domain.core.artifact import Artifact, ArtifactStore, Provenance
from upwell.domain.core.errors import ConfigError, InstrumentNotFound, LookAheadError
from upwell.domain.core.hashing import hash_value
from upwell.domain.core.tables import write_table_artifact
from upwell.domain.data.instruments import Instrument, InstrumentMaster
from upwell.domain.data.store import LakeStore
from upwell.domain.data.view import as_datetime

DEFAULT_BASE_URL = "https://data-api.binance.vision"
_MAX_PAGES = 60
_QUOTES = ("USDT", "USDC", "FDUSD", "BUSD", "BTC", "ETH", "BNB")
_INTERVALS = {"1m", "5m", "15m", "1h", "4h", "1d", "1w"}


def _clean_pair(symbol: str) -> tuple[str, str]:
    raw = re.sub(r"[-/_]", "", symbol.strip().upper())
    for quote in _QUOTES:
        if raw.endswith(quote) and len(raw) > len(quote):
            return raw[: -len(quote)], quote
    if raw.endswith("USD"):
        raise ConfigError(
            f"{symbol!r} is a USD pair; Binance lists it as USDT (e.g. {raw[:-3]}USDT)"
        )
    raise ConfigError(f"cannot read a base/quote pair from {symbol!r}")


def _millis(value: str) -> int:
    return int(as_datetime(value).timestamp() * 1000)


def _stamp(millis: int, freq: str) -> str:
    moment = datetime.fromtimestamp(millis / 1000, UTC)
    return moment.date().isoformat() if freq == "1d" else moment.isoformat()


class BinanceSource:
    def __init__(
        self,
        lake: LakeStore,
        instruments: InstrumentMaster,
        store: ArtifactStore,
        *,
        base_url: str = DEFAULT_BASE_URL,
        fetch: Callable[[str, dict[str, Any]], list[list[Any]]] | None = None,
    ) -> None:
        self.lake = lake
        self.instruments = instruments
        self.store = store
        self.base_url = base_url.rstrip("/")
        self.fetch = fetch or self._http_get

    @staticmethod
    def _http_get(url: str, params: dict[str, Any]) -> list[list[Any]]:
        httpx = require("httpx", extra="data")
        response = httpx.get(url, params=params, timeout=30.0)
        response.raise_for_status()
        return cast("list[list[Any]]", response.json())

    def instrument(self, symbol: str) -> Instrument:
        base, quote = _clean_pair(symbol)
        instrument_id = f"cx_binance_{base}-{quote}"
        try:
            return self.instruments.get(instrument_id)
        except InstrumentNotFound:
            instrument = Instrument.crypto("binance", base, quote)
            self.instruments.add(instrument)
            return instrument

    def bars(
        self,
        *,
        instrument_ids: Sequence[str],
        start: Any,
        end: Any,
        freq: str,
        adjustment: str,
        fields: Sequence[str] | None,
        as_of: str,
    ) -> Artifact:
        if freq not in _INTERVALS:
            raise ConfigError(f"Binance does not serve freq={freq!r}; use {sorted(_INTERVALS)}")
        start_day = as_datetime(start).date().isoformat()
        end_day = as_datetime(end).date().isoformat()
        if end_day > as_datetime(as_of).date().isoformat():
            raise LookAheadError(f"bars read ends at {end_day}, after as_of {as_of}")

        rows: list[dict[str, Any]] = []
        for instrument_id in instrument_ids:
            instrument = self.instruments.get(instrument_id)
            symbol = f"{instrument.base}{instrument.quote}"
            if not self._is_cached(instrument, start_day, end_day, freq):
                fetched = self._download(
                    symbol,
                    instrument.instrument_id,
                    start_day,
                    end_day,
                    freq,
                )
                if fetched:
                    self.lake.put(
                        fetched,
                        instrument_id=instrument.instrument_id,
                        asset_class=instrument.asset_class,
                        venue=instrument.venue,
                        freq=freq,
                    )
            table = self.lake.read(
                instrument.instrument_id,
                asset_class=instrument.asset_class,
                venue=instrument.venue,
                freq=freq,
            )
            if table is None:
                continue
            for record in table.to_pylist():
                day = str(record["ts"])[:10]
                if start_day <= day <= end_day:
                    rows.append(record)
        rows.sort(key=lambda row: (str(row["ts"]), str(row["instrument_id"])))
        if not rows:
            raise ValueError(
                f"no Binance bars for {list(instrument_ids)} in {start_day}..{end_day}"
            )
        if fields:
            rows = [{key: row[key] for key in fields if key in row} for row in rows]
        data_hash = hash_value(rows)
        return write_table_artifact(
            self.store,
            rows,
            name=f"bars_binance_{freq}",
            as_of=as_of,
            provenance=Provenance(
                tool="bars",
                args={
                    "source": "binance",
                    "instrument_ids": list(instrument_ids),
                    "start": start_day,
                    "end": end_day,
                    "freq": freq,
                    "as_of": as_of,
                },
                data_hash=data_hash,
            ),
        )

    def _is_cached(
        self,
        instrument: Instrument,
        start_day: str,
        end_day: str,
        freq: str,
    ) -> bool:
        coverage = self.lake.coverage(
            instrument.instrument_id,
            asset_class=instrument.asset_class,
            venue=instrument.venue,
            freq=freq,
        )
        return bool(coverage and coverage[0][:10] <= start_day and coverage[1][:10] >= end_day)

    def _download(
        self,
        symbol: str,
        instrument_id: str,
        start_day: str,
        end_day: str,
        freq: str,
    ) -> list[dict[str, Any]]:
        cursor = _millis(start_day)
        end_ms = _millis(end_day) + 86_400_000 - 1
        rows: list[dict[str, Any]] = []
        for _ in range(_MAX_PAGES):
            if cursor > end_ms:
                break
            payload = self.fetch(
                f"{self.base_url}/api/v3/klines",
                {
                    "symbol": symbol,
                    "interval": freq,
                    "startTime": cursor,
                    "endTime": end_ms,
                    "limit": 1000,
                },
            )
            if not payload:
                break
            for kline in payload:
                rows.append(
                    {
                        "instrument_id": instrument_id,
                        "ts": _stamp(int(kline[0]), freq),
                        "open": float(kline[1]),
                        "high": float(kline[2]),
                        "low": float(kline[3]),
                        "close": float(kline[4]),
                        "volume": float(kline[5]),
                    }
                )
            if len(payload) < 1000:
                break
            last_open = int(payload[-1][0])
            next_cursor = last_open + 1
            if next_cursor <= cursor:
                break
            cursor = next_cursor
        return rows
