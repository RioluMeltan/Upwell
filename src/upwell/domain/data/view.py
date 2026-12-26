"""``DataView(as_of)``: the only door to data, and it cannot express the future."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, date, datetime
from typing import Any, Protocol, runtime_checkable

from upwell.domain.core.artifact import Artifact
from upwell.domain.core.clock import to_iso
from upwell.domain.core.errors import LookAheadError, SchemaError

from .instruments import InstrumentMaster


@runtime_checkable
class MarketDataSource(Protocol):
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
    ) -> Artifact: ...

    def universe(self, *, spec: str, as_of: str) -> Artifact: ...

    def calendar(
        self,
        *,
        venue: str,
        start: date | datetime | str,
        end: date | datetime | str,
    ) -> Artifact: ...


def as_datetime(value: date | datetime | str) -> datetime:
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("as_of has no timezone; pass a UTC or offset-aware ISO timestamp")
        return value.astimezone(UTC)
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day, tzinfo=UTC)
    text = value.strip()
    if "T" not in text:
        try:
            parsed_date = date.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(f"not an ISO-8601 date or datetime: {value!r}") from exc
        return datetime(parsed_date.year, parsed_date.month, parsed_date.day, tzinfo=UTC)
    if text.endswith("Z"):
        text = f"{text[:-1]}+00:00"
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("datetime has no timezone; attach a UTC or offset-aware timezone")
    return parsed.astimezone(UTC)


class DataView:
    """Bound every read to ``as_of``. A read that ends later is a structural error."""

    def __init__(
        self,
        as_of: date | datetime | str,
        *,
        source: MarketDataSource,
        instruments: InstrumentMaster | None = None,
        venue: str | None = None,
    ) -> None:
        self._as_of = as_datetime(as_of)
        self.source = source
        self.instruments = instruments
        self.venue = venue

    @property
    def as_of(self) -> str:
        return to_iso(self._as_of)

    def _guard(self, end: date | datetime | str, what: str) -> None:
        if as_datetime(end) > self._as_of:
            raise LookAheadError(f"{what} read ends at {end}, after as_of {self.as_of}")

    @staticmethod
    def _checked(result: Any) -> Artifact:
        if not isinstance(result, Artifact):
            raise SchemaError(
                f"data source returned {type(result).__name__}, not an artifact handle; "
                "tools return handles, payloads are fetched by id"
            )
        return result

    def _resolve(self, symbols: Sequence[str]) -> list[str]:
        if self.instruments is None:
            return list(symbols)
        return [
            self.instruments.resolve(
                symbol,
                venue=self.venue,
                as_of=self._as_of.date(),
            ).instrument_id
            for symbol in symbols
        ]

    def bars(
        self,
        symbols: Sequence[str],
        start: date | datetime | str,
        end: date | datetime | str,
        *,
        freq: str = "1d",
        adjustment: str = "none",
        fields: Sequence[str] | None = None,
    ) -> Artifact:
        self._guard(end, "bars")
        return self._checked(
            self.source.bars(
                instrument_ids=self._resolve(symbols),
                start=start,
                end=end,
                freq=freq,
                adjustment=adjustment,
                fields=fields,
                as_of=self.as_of,
            )
        )

    def universe(self, spec: str) -> Artifact:
        return self._checked(self.source.universe(spec=spec, as_of=self.as_of))

    def calendar(
        self,
        venue: str,
        start: date | datetime | str,
        end: date | datetime | str,
    ) -> Artifact:
        self._guard(end, "calendar")
        return self._checked(self.source.calendar(venue=venue, start=start, end=end))
