"""Time is injected, never read directly inside engines or the ledger."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Protocol, runtime_checkable

UTC = UTC


def to_iso(value: datetime) -> str:
    """UTC, ISO-8601, fixed microsecond precision. One representation, everywhere."""
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("datetime has no timezone; attach a UTC or offset-aware timezone")
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


@runtime_checkable
class Clock(Protocol):
    def now(self) -> datetime: ...

    def iso(self) -> str: ...


class SystemClock:
    def now(self) -> datetime:
        return datetime.now(UTC)

    def iso(self) -> str:
        return to_iso(self.now())


@dataclass(slots=True)
class FixedClock:
    """A clock that does not move unless a test moves it."""

    at: datetime
    _tick: timedelta = field(default=timedelta(0), repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.at.tzinfo is None or self.at.utcoffset() is None:
            raise ValueError(
                "FixedClock received a naive datetime; pass a timezone-aware datetime (UTC is fine)"
            )
        self.at = self.at.astimezone(UTC)

    def now(self) -> datetime:
        return self.at

    def iso(self) -> str:
        return to_iso(self.at)

    def advance(self, delta: timedelta) -> None:
        self.at = self.at + delta
