"""Minimal CSV market-data source plugin for Upwell.

Implements the ``MarketDataSource`` protocol (``bars``, ``universe``,
``calendar``). Every method returns an ``Artifact`` handle written through
``ArtifactStore`` and ``write_table_artifact`` — never inline rows.

The CSV has a header ``instrument_id,ts,open,high,low,close,volume`` where
``ts`` is ISO-8601 (e.g. ``2024-01-02T00:00:00Z``). stdlib only at import
time; pyarrow is required lazily by ``write_table_artifact`` (``[data]`` extra).
No network. Run directly for an offline self-test: ``python examples/csv_source.py``.
"""

from __future__ import annotations

import csv
import tempfile
from collections.abc import Sequence
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from upwell.domain.core.artifact import Artifact, ArtifactStore, Provenance
from upwell.domain.core.errors import LookAheadError, SchemaError
from upwell.domain.core.hashing import hash_value
from upwell.domain.core.tables import read_table_rows, write_table_artifact
from upwell.domain.data.view import as_datetime

_COLUMNS = ("instrument_id", "ts", "open", "high", "low", "close", "volume")
_NUMERIC = ("open", "high", "low", "close", "volume")


class CsvSource:
    """Read bars from one CSV file and write them as artifact handles."""

    def __init__(self, csv_path: str | Path, store: ArtifactStore, *, venue: str = "us") -> None:
        self.csv_path = Path(csv_path)
        self.store = store
        self.venue = venue

    def _load_rows(self) -> list[dict[str, Any]]:
        if not self.csv_path.exists():
            raise SchemaError(f"CSV source file not found: {self.csv_path}")
        rows: list[dict[str, Any]] = []
        with self.csv_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            missing = [column for column in _COLUMNS if column not in (reader.fieldnames or [])]
            if missing:
                raise SchemaError(f"CSV missing required columns: {', '.join(missing)}")
            for raw in reader:
                row: dict[str, Any] = {
                    "instrument_id": raw["instrument_id"].strip(),
                    "ts": raw["ts"].strip(),
                }
                for key in _NUMERIC:
                    row[key] = float(raw[key])
                rows.append(row)
        return rows

    def bars(
        self,
        *,
        instrument_ids: Sequence[str],
        start: date | datetime | str,
        end: date | datetime | str,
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
        if freq != "1d":
            raise SchemaError(f"CsvSource only serves 1d bars, got freq={freq!r}")

        wanted = set(instrument_ids)
        rows = [
            row
            for row in self._load_rows()
            if row["instrument_id"] in wanted and start_day <= row["ts"][:10] <= end_day
        ]
        rows.sort(key=lambda row: (row["ts"], row["instrument_id"]))
        if not rows:
            raise ValueError(
                f"no bars for {list(instrument_ids)} between {start_day} and {end_day}"
            )
        if fields:
            rows = [{key: row[key] for key in fields if key in row} for row in rows]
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
                    "source": "csv",
                },
                data_hash=hash_value(rows),
            ),
        )

    def universe(self, *, spec: str, as_of: str) -> Artifact:
        day = as_datetime(as_of).date().isoformat()
        seen: dict[str, list[str]] = {}
        for row in self._load_rows():
            if row["ts"][:10] <= day:
                days = seen.setdefault(row["instrument_id"], [])
                days.append(row["ts"][:10])
        rows = [
            {
                "instrument_id": instrument_id,
                "asset_class": "equity",
                "venue": self.venue,
                "ticker": instrument_id,
                "currency": "USD",
                "valid_from": min(days),
                "valid_to": None,
                "delisted_at": None,
            }
            for instrument_id, days in sorted(seen.items())
        ]
        return write_table_artifact(
            self.store,
            rows,
            name=f"universe_{spec}",
            as_of=as_of,
            provenance=Provenance(
                tool="universe",
                args={"spec": spec, "as_of": as_of, "source": "csv"},
            ),
        )

    def calendar(
        self,
        *,
        venue: str,
        start: date | datetime | str,
        end: date | datetime | str,
    ) -> Artifact:
        start_day = as_datetime(start).date()
        end_day = as_datetime(end).date()
        rows = []
        day = start_day
        while day <= end_day:
            if day.weekday() < 5:
                rows.append({"day": day.isoformat(), "half_day": False})
            day += timedelta(days=1)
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
                    "source": "csv",
                },
            ),
        )


def _self_test() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        csv_path = root / "bars.csv"
        lines = ["instrument_id,ts,open,high,low,close,volume"]
        day = date(2024, 1, 2)
        price = 100.0
        for _ in range(10):
            if day.weekday() < 5:
                for symbol in ("SPY", "QQQ"):
                    lines.append(
                        f"{symbol},{day.isoformat()}T00:00:00Z,"
                        f"{price:.2f},{price + 1:.2f},{price - 1:.2f},"
                        f"{price + 0.5:.2f},{1000 + int(price)}"
                    )
                price += 0.5
            day += timedelta(days=1)
        csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        store = ArtifactStore("run_csv_example", root=root)
        source = CsvSource(csv_path, store)
        bars = source.bars(
            instrument_ids=["SPY"],
            start="2024-01-02",
            end="2024-01-12",
            freq="1d",
            adjustment="none",
            fields=None,
            as_of="2024-01-12",
        )
        rows = read_table_rows(store, bars)
        assert bars.kind == "table" and bars.rows == len(rows) and len(rows) == 8
        universe = source.universe(spec="equity", as_of="2024-01-12")
        assert universe.rows == 2
        calendar = source.calendar(venue="us", start="2024-01-02", end="2024-01-12")
        assert calendar.kind == "table" and calendar.rows == 9
        try:
            source.bars(
                instrument_ids=["SPY"],
                start="2024-01-02",
                end="2024-01-31",
                freq="1d",
                adjustment="none",
                fields=None,
                as_of="2024-01-12",
            )
        except LookAheadError:
            pass
        else:
            raise AssertionError("bars read past as_of must raise LookAheadError")
        print(
            f"csv_source self-test ok: bars={bars.rows} rows, "
            f"universe={universe.rows}, calendar={calendar.rows}, "
            f"artifact={bars.id} sha256={bars.sha256[:12]}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(_self_test())
