"""Calendars carry the annualisation count; 252 and 365 are not interchangeable."""

from __future__ import annotations

from datetime import date

from upwell.domain.data.calendar import VenueCalendar


def test_crypto_is_open_every_day_and_annualises_on_365() -> None:
    calendar = VenueCalendar.crypto("binance")
    assert calendar.annualisation == 365
    assert calendar.is_session(date(2024, 1, 1)) is True
    assert calendar.session_count(date(2024, 1, 1), date(2024, 12, 31)) == 366


def test_equity_2024_has_252_sessions_and_annualises_on_252() -> None:
    calendar = VenueCalendar.equity_us()
    assert calendar.annualisation == 252
    assert calendar.session_count(date(2024, 1, 1), date(2024, 12, 31)) == 252


def test_weekends_are_not_equity_sessions() -> None:
    calendar = VenueCalendar.equity_us()
    assert calendar.is_session(date(2024, 1, 6)) is False  # Saturday
    assert calendar.is_session(date(2024, 1, 8)) is True  # Monday


def test_market_holidays_are_closed() -> None:
    calendar = VenueCalendar.equity_us()
    assert calendar.is_session(date(2024, 7, 4)) is False
    assert calendar.is_session(date(2024, 3, 29)) is False  # Good Friday
    assert calendar.is_session(date(2024, 12, 25)) is False


def test_a_saturday_holiday_is_observed_on_friday() -> None:
    calendar = VenueCalendar.equity_us()
    assert calendar.is_session(date(2026, 7, 3)) is False
    assert calendar.is_session(date(2026, 7, 4)) is False


def test_half_days_are_sessions_but_flagged() -> None:
    calendar = VenueCalendar.equity_us()
    assert calendar.is_session(date(2024, 12, 24)) is True
    assert calendar.is_half_day(date(2024, 12, 24)) is True
    assert calendar.is_half_day(date(2024, 12, 23)) is False


def test_sessions_are_sorted_and_match_the_count() -> None:
    calendar = VenueCalendar.equity_us()
    sessions = calendar.sessions(date(2024, 1, 1), date(2024, 3, 31))
    assert sessions == sorted(sessions)
    assert len(sessions) == calendar.session_count(date(2024, 1, 1), date(2024, 3, 31))
    assert all(calendar.is_session(day) for day in sessions)
