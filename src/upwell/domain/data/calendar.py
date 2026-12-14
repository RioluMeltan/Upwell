"""Venue calendars: sessions, holidays, half-days, and the annualisation count.

The annualisation count is the number that silently changes every Sharpe in the
app. It belongs to the venue (252 for US equities, 365 for 24/7 crypto), never
to a global constant.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta


def _observed(day: date) -> date:
    if day.weekday() == 5:  # Saturday -> Friday
        return day - timedelta(days=1)
    if day.weekday() == 6:  # Sunday -> Monday
        return day + timedelta(days=1)
    return day


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    last = date(year, 12, 31) if month == 12 else date(year, month + 1, 1) - timedelta(days=1)
    offset = (last.weekday() - weekday) % 7
    return last - timedelta(days=offset)


def _easter(year: int) -> date:
    """Anonymous Gregorian algorithm. Good Friday is Easter - 2 days."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    ell = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * ell) // 451
    month = (h + ell - 7 * m + 114) // 31
    day = ((h + ell - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _us_equity_holidays(year: int) -> set[date]:
    holidays = {
        _observed(date(year, 1, 1)),
        _nth_weekday(year, 1, 0, 3),  # Martin Luther King Jr.
        _nth_weekday(year, 2, 0, 3),  # Washington's Birthday
        _easter(year) - timedelta(days=2),  # Good Friday
        _last_weekday(year, 5, 0),  # Memorial Day
        _observed(date(year, 7, 4)),
        _nth_weekday(year, 9, 0, 1),  # Labor Day
        _nth_weekday(year, 11, 3, 4),  # Thanksgiving
        _observed(date(year, 12, 25)),
    }
    if year >= 2022:
        holidays.add(_observed(date(year, 6, 19)))  # Juneteenth
    return holidays


@dataclass(frozen=True, slots=True)
class Session:
    day: date
    half_day: bool = False


class VenueCalendar:
    def __init__(self, venue: str, annualisation: int, *, equity: bool) -> None:
        self.venue = venue
        self.annualisation = annualisation
        self._equity = equity

    @classmethod
    def equity_us(cls, venue: str = "us") -> VenueCalendar:
        return cls(venue, 252, equity=True)

    @classmethod
    def crypto(cls, venue: str = "binance") -> VenueCalendar:
        return cls(venue, 365, equity=False)

    def _closed(self, day: date) -> bool:
        if self._equity:
            holidays = _us_equity_holidays(day.year) | _us_equity_holidays(day.year + 1)
            return day in holidays
        return False

    def is_session(self, day: date) -> bool:
        if not self._equity:
            return True
        return day.weekday() < 5 and not self._closed(day)

    def is_half_day(self, day: date) -> bool:
        if not self._equity or not self.is_session(day):
            return False
        thanksgiving = _nth_weekday(day.year, 11, 3, 4)
        candidates = {
            date(day.year, 7, 3),
            date(day.year, 12, 24),
            thanksgiving + timedelta(days=1),
        }
        return day in candidates

    def sessions(self, start: date, end: date) -> list[date]:
        if end < start:
            return []
        days: list[date] = []
        current = start
        while current <= end:
            if self.is_session(current):
                days.append(current)
            current += timedelta(days=1)
        return days

    def session_count(self, start: date, end: date) -> int:
        return len(self.sessions(start, end))

    def session_objects(self, start: date, end: date) -> Sequence[Session]:
        return [
            Session(day=day, half_day=self.is_half_day(day)) for day in self.sessions(start, end)
        ]

    def to_dict(self) -> dict[str, object]:
        return {
            "venue": self.venue,
            "annualisation": self.annualisation,
            "asset_class": "equity" if self._equity else "crypto",
        }
