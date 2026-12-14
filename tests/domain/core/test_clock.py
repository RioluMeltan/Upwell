"""Time is injected, never read directly inside engines."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import pytest

from upwell.domain.core.clock import FixedClock, SystemClock, to_iso

CST = timezone(timedelta(hours=8))


def test_to_iso_normalises_to_utc_microseconds() -> None:
    dt = datetime(2026, 12, 13, 12, 42, 11, 123456, tzinfo=CST)
    assert to_iso(dt) == "2026-12-13T04:42:11.123456Z"


def test_to_iso_rejects_naive_datetimes() -> None:
    with pytest.raises(ValueError, match="timezone"):
        to_iso(datetime(2026, 1, 1))


def test_fixed_clock_is_deterministic() -> None:
    at = datetime(2026, 12, 13, 4, 42, 11, tzinfo=UTC)
    clock = FixedClock(at)
    assert clock.now() == at
    assert clock.iso() == "2026-12-13T04:42:11.000000Z"


def test_fixed_clock_advances() -> None:
    clock = FixedClock(datetime(2026, 1, 1, tzinfo=UTC))
    clock.advance(timedelta(seconds=5))
    assert clock.iso() == "2026-01-01T00:00:05.000000Z"


def test_system_clock_returns_aware_utc() -> None:
    now = SystemClock().now()
    assert now.tzinfo is not None
    assert now.utcoffset() == timedelta(0)
