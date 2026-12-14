"""The bundled demo source: reads the lake, writes artifact handles, never the network."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from upwell.domain.core.artifact import Artifact, ArtifactStore, Provenance
from upwell.domain.core.errors import LookAheadError
from upwell.domain.core.hashing import hash_value
from upwell.domain.core.tables import write_table_artifact
from upwell.domain.data.calendar import VenueCalendar
from upwell.domain.data.instruments import InstrumentMaster
from upwell.domain.data.store import LakeStore
from upwell.domain.data.view import as_datetime

_BAR_COLUMNS = ["instrument_id", "ts", "open", "high", "low", "close", "volume"]


class FixtureSource:
    def __init__(
        self,
        lake: LakeStore,
        instruments: InstrumentMaster,
        store: ArtifactStore,
        calendars: dict[str, VenueCalendar] | None = None,
    ) -> None:
        self.lake = lake
        self.instruments = instruments
        self.store = store
        self.calendars = calendars or {
            "us": VenueCalendar.equity_us("us"),
            "coinbase": VenueCalendar.crypto("coinbase"),
            "binance": VenueCalendar.crypto("binance"),
        }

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
        start_day = as_datetime(start).date().isoformat()
        end_day = as_datetime(end).date().isoformat()
        as_of_day = as_datetime(as_of).date().isoformat()
        if end_day > as_of_day:
            raise LookAheadError(f"bars read ends at {end_day}, after as_of {as_of}")

        rows: list[dict[str, Any]] = []
        for instrument_id in instrument_ids:
            instrument = self.instruments.get(instrument_id)
            table = self.lake.read(
                instrument_id,
                asset_class=instrument.asset_class,
                venue=instrument.venue,
                freq=freq,
            )
            if table is None:
                continue
            for record in table.to_pylist():
                day = str(record["ts"])[:10]
                if start_day <= day <= end_day:
                    rows.append({key: record[key] for key in _BAR_COLUMNS if key in record})
        rows.sort(key=lambda row: (str(row["ts"]), str(row["instrument_id"])))
        if not rows:
            raise ValueError(
                f"no bars for {list(instrument_ids)} between {start_day} and {end_day}"
            )
        if fields:
            rows = [{key: row[key] for key in fields if key in row} for row in rows]
        data_hash = hash_value(rows)
        return write_table_artifact(
            self.store,
            rows,
            name=f"bars_{freq}",
            as_of=as_of,
            provenance=Provenance(
                tool="bars",
                args={
                    "instrument_ids": list(instrument_ids),
                    "start": start_day,
                    "end": end_day,
                    "freq": freq,
                    "adjustment": adjustment,
                    "as_of": as_of,
                },
                data_hash=data_hash,
            ),
        )

    def calendar(self, *, venue: str, start: Any, end: Any) -> Artifact:
        calendar = self.calendars.get(venue) or VenueCalendar.crypto(venue)
        start_day = as_datetime(start).date()
        end_day = as_datetime(end).date()
        rows = [
            {"day": day.isoformat(), "half_day": half_day}
            for day in calendar.sessions(start_day, end_day)
            for half_day in [calendar.is_half_day(day)]
        ]
        return write_table_artifact(
            self.store,
            rows,
            name=f"calendar_{venue}",
            provenance=Provenance(
                tool="calendar",
                args={
                    "venue": venue,
                    "start": start_day.isoformat(),
                    "end": end_day.isoformat(),
                    "annualisation": calendar.annualisation,
                },
            ),
        )

    def universe(self, *, spec: str, as_of: str) -> Artifact:
        day = as_datetime(as_of).date()
        asset_class = spec if spec in {"equity", "crypto"} else None
        instruments = self.instruments.at(day, asset_class=asset_class)
        rows = [
            {
                "instrument_id": instrument.instrument_id,
                "asset_class": instrument.asset_class.value,
                "venue": instrument.venue,
                "ticker": instrument.display_ticker,
                "currency": instrument.currency,
                "valid_from": instrument.valid_from.isoformat() if instrument.valid_from else None,
                "valid_to": instrument.valid_to.isoformat() if instrument.valid_to else None,
                "delisted_at": (
                    instrument.delisted_at.isoformat() if instrument.delisted_at else None
                ),
            }
            for instrument in instruments
        ]
        return write_table_artifact(
            self.store,
            rows,
            name=f"universe_{spec}",
            as_of=as_of,
            provenance=Provenance(tool="universe", args={"spec": spec, "as_of": as_of}),
        )
