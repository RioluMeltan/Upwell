"""Instruments: the identity a ticker is not.

``BTC-USD`` (Coinbase), ``BTCUSDT`` (Binance) and ``XBTUSD`` (Kraken) are three
instruments; ``USDT`` is not ``USD``; ``FB`` and ``META`` are one instrument with
two names. Nothing downstream joins on a bare ticker string.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import StrEnum

from upwell.domain.core.errors import AmbiguousInstrument, InstrumentNotFound

_SEPARATORS = re.compile(r"[-/_@.\s]+")


def _normalise_ticker(value: str) -> str:
    return value.strip().upper()


def _comparable(value: str) -> str:
    return _SEPARATORS.sub("", value).upper()


def _as_date(value: date | datetime | str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(value.strip()[:10])


class AssetClass(StrEnum):
    EQUITY = "equity"
    CRYPTO = "crypto"


@dataclass(frozen=True, slots=True)
class Alias:
    """A former (or venue-specific) name, valid over a closed date range."""

    ticker: str
    venue: str | None = None
    valid_from: date | None = None
    valid_to: date | None = None

    def __post_init__(self) -> None:
        if not self.ticker.strip():
            raise ValueError("alias is missing a ticker; give the alias a ticker or omit it")
        if self.valid_from and self.valid_to and self.valid_from > self.valid_to:
            raise ValueError(
                "alias valid_from is after valid_to; put the start date on or before the end date"
            )
        object.__setattr__(self, "ticker", _normalise_ticker(self.ticker))
        if self.venue is not None:
            object.__setattr__(self, "venue", self.venue.strip().lower())

    def valid_at(self, when: date | datetime | str) -> bool:
        at = _as_date(when)
        if self.valid_from and at < self.valid_from:
            return False
        return not (self.valid_to and at > self.valid_to)


@dataclass(frozen=True, slots=True)
class Instrument:
    instrument_id: str
    asset_class: AssetClass
    venue: str
    ticker: str | None = None
    base: str | None = None
    quote: str | None = None
    aliases: tuple[Alias, ...] = field(default_factory=tuple)
    valid_from: date | None = None
    valid_to: date | None = None
    delisted_at: date | None = None
    currency: str | None = None
    fractional: bool = False
    funding: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "asset_class", AssetClass(self.asset_class))
        object.__setattr__(self, "venue", self.venue.strip().lower())
        object.__setattr__(self, "aliases", tuple(self.aliases))

        if not self.instrument_id.strip():
            raise ValueError(
                "instrument is missing an instrument_id; "
                "provide one such as eq_us_SPY or cx_binance_BTC-USDT"
            )
        if not self.venue:
            raise ValueError("instrument is missing a venue; provide the exchange or data venue id")

        if self.asset_class is AssetClass.EQUITY:
            if not self.ticker or not self.ticker.strip():
                raise ValueError(
                    "equity instrument is missing a ticker; provide a ticker such as SPY"
                )
            object.__setattr__(self, "ticker", _normalise_ticker(self.ticker))
            if self.base or self.quote:
                raise ValueError(
                    "equity instrument was given base/quote fields; "
                    "use ticker for equities and leave base/quote empty"
                )
            if not self.currency:
                object.__setattr__(self, "currency", "USD")
        else:
            if not self.base or not self.base.strip():
                raise ValueError(
                    "crypto instrument is missing a base asset; provide base (for example, BTC)"
                )
            if not self.quote or not self.quote.strip():
                raise ValueError(
                    "crypto instrument is missing a quote asset; provide quote (for example, USD)"
                )
            object.__setattr__(self, "base", _normalise_ticker(self.base))
            object.__setattr__(self, "quote", _normalise_ticker(self.quote))
            if self.ticker:
                raise ValueError(
                    "crypto instrument was given a ticker; use base and quote fields instead"
                )

        if self.valid_from and self.valid_to and self.valid_from > self.valid_to:
            raise ValueError(
                "instrument valid_from is after valid_to; "
                "put the start date on or before the end date"
            )

    @classmethod
    def equity(
        cls,
        venue: str,
        ticker: str,
        *,
        currency: str = "USD",
        valid_from: date | None = None,
        valid_to: date | None = None,
        delisted_at: date | None = None,
        aliases: Iterable[Alias] = (),
        fractional: bool = False,
        instrument_id: str | None = None,
    ) -> Instrument:
        normalised = _normalise_ticker(ticker)
        return cls(
            instrument_id=instrument_id or f"eq_{venue.strip().lower()}_{normalised}",
            asset_class=AssetClass.EQUITY,
            venue=venue,
            ticker=normalised,
            aliases=tuple(aliases),
            valid_from=valid_from,
            valid_to=valid_to,
            delisted_at=delisted_at,
            currency=currency,
            fractional=fractional,
        )

    @classmethod
    def crypto(
        cls,
        venue: str,
        base: str,
        quote: str,
        *,
        valid_from: date | None = None,
        valid_to: date | None = None,
        delisted_at: date | None = None,
        aliases: Iterable[Alias] = (),
        fractional: bool = True,
        funding: str | None = "8h",
        instrument_id: str | None = None,
    ) -> Instrument:
        upper_base = _normalise_ticker(base)
        upper_quote = _normalise_ticker(quote)
        return cls(
            instrument_id=instrument_id or f"cx_{venue.strip().lower()}_{upper_base}-{upper_quote}",
            asset_class=AssetClass.CRYPTO,
            venue=venue,
            base=upper_base,
            quote=upper_quote,
            aliases=tuple(aliases),
            valid_from=valid_from,
            valid_to=valid_to,
            delisted_at=delisted_at,
            fractional=fractional,
            funding=funding,
        )

    @property
    def display_ticker(self) -> str:
        if self.asset_class is AssetClass.EQUITY:
            return self.ticker or ""
        return f"{self.base}/{self.quote}"

    def valid_at(self, when: date | datetime | str) -> bool:
        at = _as_date(when)
        if self.valid_from and at < self.valid_from:
            return False
        return not (self.valid_to and at > self.valid_to)

    def matches(self, name: str, when: date | datetime | str) -> bool:
        wanted = _comparable(name)
        if (
            self.asset_class is AssetClass.EQUITY
            and self.ticker
            and wanted == _comparable(self.ticker)
        ):
            return True
        if self.base and self.quote and wanted == _comparable(f"{self.base}{self.quote}"):
            return True
        return any(
            alias.valid_at(when) and wanted == _comparable(alias.ticker) for alias in self.aliases
        )


class InstrumentMaster:
    """Registry of every instrument an install knows about, dead ones included."""

    def __init__(self) -> None:
        self._by_id: dict[str, Instrument] = {}

    def add(self, instrument: Instrument) -> None:
        if instrument.instrument_id in self._by_id:
            raise ValueError(f"instrument already registered: {instrument.instrument_id}")
        self._by_id[instrument.instrument_id] = instrument

    def get(self, instrument_id: str) -> Instrument:
        try:
            return self._by_id[instrument_id]
        except KeyError as exc:
            raise InstrumentNotFound(instrument_id) from exc

    def __len__(self) -> int:
        return len(self._by_id)

    def __iter__(self) -> Iterator[Instrument]:
        return iter(self._by_id.values())

    def at(
        self,
        as_of: date | datetime | str,
        *,
        asset_class: str | AssetClass | None = None,
        venue: str | None = None,
    ) -> list[Instrument]:
        wanted_class = AssetClass(asset_class) if asset_class is not None else None
        wanted_venue = venue.strip().lower() if venue else None
        return [
            instrument
            for instrument in self._by_id.values()
            if instrument.valid_at(as_of)
            and (wanted_class is None or instrument.asset_class is wanted_class)
            and (wanted_venue is None or instrument.venue == wanted_venue)
        ]

    def resolve(
        self,
        name: str,
        *,
        as_of: date | datetime | str,
        venue: str | None = None,
        asset_class: str | AssetClass | None = None,
    ) -> Instrument:
        when = as_of
        wanted_class = AssetClass(asset_class) if asset_class is not None else None
        wanted_venue = venue.strip().lower() if venue else None
        matches = [
            instrument
            for instrument in self._by_id.values()
            if instrument.valid_at(when)
            and instrument.matches(name, when)
            and (wanted_class is None or instrument.asset_class is wanted_class)
            and (wanted_venue is None or instrument.venue == wanted_venue)
        ]
        if not matches:
            raise InstrumentNotFound(f"{name} at {_as_date(when).isoformat()}")
        if len(matches) > 1:
            ids = ", ".join(instrument.instrument_id for instrument in matches)
            raise AmbiguousInstrument(f"{name} resolves to more than one instrument: {ids}")
        return matches[0]
