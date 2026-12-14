"""The fixture source serves point-in-time handles from the lake, with stable hashes."""

from __future__ import annotations

from datetime import date

import pytest

from upwell.assets.demo_data import install_demo, load_instruments
from upwell.domain.core.artifact import ArtifactStore
from upwell.domain.core.errors import LookAheadError
from upwell.domain.core.tables import read_table_rows
from upwell.domain.data.sources.fixture import FixtureSource
from upwell.domain.data.store import LakeStore

AS_OF = "2024-12-31T21:00:00Z"


@pytest.fixture()
def source(tmp_path):
    lake = LakeStore(tmp_path / "data")
    master = load_instruments()
    install_demo(lake, master)
    store = ArtifactStore("run_91ab", root=tmp_path)
    return FixtureSource(lake, master, store), store


def test_bars_are_filtered_to_the_window_and_hashed(source) -> None:
    fixture, store = source
    artifact = fixture.bars(
        instrument_ids=["eq_us_SPY"],
        start="2024-01-01",
        end="2024-01-31",
        freq="1d",
        adjustment="none",
        fields=None,
        as_of=AS_OF,
    )
    rows = read_table_rows(store, artifact)
    assert rows
    assert {row["instrument_id"] for row in rows} == {"eq_us_SPY"}
    assert all(
        date(2024, 1, 1).isoformat() <= row["ts"] <= date(2024, 1, 31).isoformat() for row in rows
    )
    assert artifact.provenance.data_hash


def test_a_read_past_as_of_is_refused(source) -> None:
    fixture, _ = source
    with pytest.raises(LookAheadError):
        fixture.bars(
            instrument_ids=["eq_us_SPY"],
            start="2024-01-01",
            end="2025-01-02",
            freq="1d",
            adjustment="none",
            fields=None,
            as_of=AS_OF,
        )


def test_the_same_window_hashes_the_same_across_runs(tmp_path) -> None:
    lake = LakeStore(tmp_path / "data")
    master = load_instruments()
    install_demo(lake, master)
    hashes = []
    for run_id in ("run_a", "run_b"):
        fixture = FixtureSource(lake, master, ArtifactStore(run_id, root=tmp_path))
        artifact = fixture.bars(
            instrument_ids=["eq_us_SPY"],
            start="2024-01-01",
            end="2024-01-31",
            freq="1d",
            adjustment="none",
            fields=None,
            as_of=AS_OF,
        )
        hashes.append(artifact.sha256)
    assert len(set(hashes)) == 1


def test_calendar_reports_sessions_and_half_days(source) -> None:
    fixture, store = source
    artifact = fixture.calendar(venue="us", start="2024-12-20", end="2024-12-31")
    rows = read_table_rows(store, artifact)
    days = {row["day"]: row["half_day"] for row in rows}
    assert "2024-12-24" in days and days["2024-12-24"] is True
    assert "2024-12-25" not in days


def test_universe_includes_instruments_valid_at_the_date(source) -> None:
    fixture, store = source
    artifact = fixture.universe(spec="equity", as_of=AS_OF)
    rows = read_table_rows(store, artifact)
    assert [row["instrument_id"] for row in rows] == ["eq_us_SPY"]
