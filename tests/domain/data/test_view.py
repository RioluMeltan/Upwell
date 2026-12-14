"""``DataView(as_of)`` is a guard, not a policy flag: it cannot express a future read."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from upwell.domain.core.artifact import Artifact
from upwell.domain.core.errors import InstrumentNotFound, LookAheadError, SchemaError
from upwell.domain.data.instruments import Instrument, InstrumentMaster
from upwell.domain.data.view import DataView


def make_artifact() -> Artifact:
    return Artifact(
        id="art_test",
        kind="table",
        path="runs/run_x/artifacts/a.parquet",
        sha256="0" * 64,
        bytes=1,
        run_id="run_x",
        created_at="2026-01-01T00:00:00.000000Z",
    )


class FakeSource:
    def __init__(self, result: object | None = None) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.result = result if result is not None else make_artifact()

    def bars(self, **kwargs):
        self.calls.append(("bars", kwargs))
        return self.result

    def universe(self, **kwargs):
        self.calls.append(("universe", kwargs))
        return self.result

    def calendar(self, **kwargs):
        self.calls.append(("calendar", kwargs))
        return self.result


def test_a_bar_read_ending_after_as_of_is_rejected() -> None:
    source = FakeSource()
    view = DataView(date(2024, 12, 31), source=source)
    with pytest.raises(LookAheadError, match="2025-01-02"):
        view.bars(["SPY"], start="2024-01-01", end="2025-01-02")
    assert source.calls == []


def test_a_bar_read_on_the_as_of_day_is_allowed_and_carries_the_cursor() -> None:
    source = FakeSource()
    view = DataView("2024-12-31T16:00:00Z", source=source)
    artifact = view.bars(["SPY"], start="2024-01-01", end="2024-12-31")
    assert artifact.id == "art_test"
    name, kwargs = source.calls[0]
    assert name == "bars"
    assert kwargs["as_of"] == "2024-12-31T16:00:00.000000Z"
    assert kwargs["instrument_ids"] == ["SPY"]


def test_symbols_resolve_to_instrument_ids_when_a_master_is_given() -> None:
    master = InstrumentMaster()
    master.add(Instrument.equity("us", "SPY"))
    source = FakeSource()
    view = DataView(date(2024, 12, 31), source=source, instruments=master, venue="us")
    view.bars(["spy"], start="2024-01-01", end="2024-12-31")
    _, kwargs = source.calls[0]
    assert kwargs["instrument_ids"] == ["eq_us_SPY"]


def test_an_unknown_symbol_fails_before_the_source_is_called() -> None:
    master = InstrumentMaster()
    source = FakeSource()
    view = DataView(date(2024, 12, 31), source=source, instruments=master, venue="us")
    with pytest.raises(InstrumentNotFound):
        view.bars(["NOPE"], start="2024-01-01", end="2024-12-31")
    assert source.calls == []


def test_a_calendar_read_cannot_name_the_future_either() -> None:
    source = FakeSource()
    view = DataView(date(2024, 12, 31), source=source)
    with pytest.raises(LookAheadError):
        view.calendar("us", start="2024-01-01", end="2025-01-01")


def test_a_source_that_returns_raw_data_is_a_schema_error() -> None:
    view = DataView(date(2024, 12, 31), source=FakeSource(result={"not": "an artifact"}))
    with pytest.raises(SchemaError, match="artifact handle"):
        view.bars(["SPY"], start="2024-01-01", end="2024-12-31")


def test_universe_reads_are_point_in_time() -> None:
    source = FakeSource()
    view = DataView(date(2024, 12, 31), source=source)
    view.universe("sp500")
    _, kwargs = source.calls[0]
    assert kwargs["as_of"] == "2024-12-31T00:00:00.000000Z"
    assert kwargs["spec"] == "sp500"


def test_naive_as_of_is_rejected() -> None:
    with pytest.raises(ValueError, match="timezone"):
        DataView(datetime(2024, 12, 31, 16, 0), source=FakeSource())


def test_as_of_is_exposed_in_one_representation() -> None:
    view = DataView(datetime(2024, 12, 31, 16, 0, tzinfo=UTC), source=FakeSource())
    assert view.as_of == "2024-12-31T16:00:00.000000Z"
