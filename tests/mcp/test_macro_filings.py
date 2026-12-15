"""Macro and filings adapters: offline fixtures, as_of and rate limiting."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest

from upwell.agent.keys import KeyStore
from upwell.domain.core.clock import FixedClock
from upwell.domain.core.errors import ConfigError, LookAheadError, ToolUnavailable
from upwell.domain.data.sources.edgar import RateLimiter
from upwell.mcp.toolbox import Toolbox

FIXED = FixedClock(datetime(2026, 12, 14, 9, 0, tzinfo=UTC))
AS_OF = "2024-12-31T21:00:00Z"


def _box(tmp_path, **kwargs: Any) -> Toolbox:
    box = Toolbox(tmp_path, clock=FIXED, **kwargs)
    box.open_run("macro-filings")
    return box


def test_macro_fixture_round_trip_vintage_and_cache(tmp_path, monkeypatch) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    def fake_fetch(url: str, params: dict[str, Any]) -> dict[str, Any]:
        calls.append((url, params))
        if url.endswith("/fred/series"):
            return {
                "seriess": [
                    {
                        "id": params["series_id"],
                        "title": "10-Year Treasury",
                        "units": "Percent",
                        "frequency": "Daily",
                    }
                ]
            }
        assert url.endswith("/fred/series/observations")
        return {
            "observations": [
                {
                    "date": "2024-01-02",
                    "value": "4.02",
                    "realtime_start": params["realtime_start"],
                    "realtime_end": params["realtime_end"],
                },
                {
                    "date": "2024-01-03",
                    "value": ".",
                    "realtime_start": params["realtime_start"],
                    "realtime_end": params["realtime_end"],
                },
            ]
        }

    monkeypatch.setenv("FRED_API_KEY", "fake")
    box = _box(tmp_path, fred_fetch=fake_fetch)
    handle = box.macro(["DGS10"], as_of="2024-01-31")
    assert handle["rows"] == 2
    assert handle["columns"] == [
        "ts",
        "series_id",
        "value",
        "realtime_start",
        "realtime_end",
    ]
    rows = box.artifact(handle["id"], as_="table")
    assert rows[0]["value"] == pytest.approx(4.02)
    assert rows[1]["value"] is None
    assert handle["provenance"]["args"]["source"] == "fred"
    assert handle["provenance"]["args"]["feed"] == "fred"
    assert handle["provenance"]["args"]["as_of"] == "2024-01-31"
    assert handle["provenance"]["args"]["metadata"]["DGS10"]["units"] == "Percent"
    obs_params = [p for url, p in calls if url.endswith("/observations")][0]
    assert obs_params["realtime_start"] == "2024-01-31"
    assert obs_params["realtime_end"] == "2024-01-31"
    assert (tmp_path / "data" / "macro").exists()

    calls.clear()
    again = box.macro(["DGS10"], as_of="2024-01-31")
    assert again["rows"] == 2
    assert calls == []

    with pytest.raises(LookAheadError):
        box.macro(["DGS10"], vintage="2024-02-01", as_of="2024-01-31")
    box.macro(["DGS10"], vintage="2024-01-15", as_of="2024-01-31")
    vintage_params = [p for url, p in calls if url.endswith("/observations")][0]
    assert vintage_params["realtime_start"] == "2024-01-15"
    assert vintage_params["realtime_end"] == "2024-01-15"


def test_macro_missing_key_is_structured_and_401_is_clean(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    monkeypatch.setattr(KeyStore, "get", lambda self, provider, env_var: None)
    box = _box(tmp_path)
    with pytest.raises(ToolUnavailable) as missing:
        box.macro(["DGS10"], as_of="2024-12-31T21:00:00Z")
    assert "needs FRED_API_KEY" in str(missing.value)
    assert "Settings" in str(missing.value) and "Access" in str(missing.value)

    monkeypatch.setenv("FRED_API_KEY", "fake")

    class FakeHttpError(Exception):
        response = SimpleNamespace(status_code=401)

    def fail_401(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise FakeHttpError("unauthorized")

    box2 = _box(tmp_path, fred_fetch=fail_401)
    with pytest.raises(ConfigError) as denied:
        box2.macro(["DGS10"], as_of="2024-12-31T21:00:00Z")
    assert str(denied.value) == "401 from provider"


def test_filings_fixture_as_of_forms_cache_and_empty(tmp_path, monkeypatch) -> None:
    calls: list[tuple[str, dict[str, str]]] = []

    def fake_fetch(url: str, params: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
        calls.append((url, headers))
        assert headers.get("User-Agent") == "Test User test@example.com"
        if "company_tickers.json" in url:
            return {"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple"}}
        assert "submissions/CIK0000320193.json" in url
        return {
            "filings": {
                "recent": {
                    "form": ["10-K", "8-K", "10-Q", "10-K"],
                    "filingDate": ["2024-01-10", "2024-02-15", "2024-03-01", "2024-04-01"],
                    "acceptanceDateTime": [
                        "2024-01-10T16:00:00.000Z",
                        "2024-02-15T16:05:00.000Z",
                        "2024-03-01T17:00:00.000Z",
                        "2024-04-01T12:00:00.000Z",
                    ],
                    "accessionNumber": [
                        "0000320193-24-000001",
                        "0000320193-24-000002",
                        "0000320193-24-000003",
                        "0000320193-24-000004",
                    ],
                    "primaryDocument": ["a.htm", "b.htm", "c.htm", "d.htm"],
                }
            }
        }

    monkeypatch.setenv("SEC_USER_AGENT", "Test User test@example.com")
    box = _box(tmp_path, edgar_fetch=fake_fetch)
    handle = box.filings(
        "AAPL",
        forms=["10-K", "8-K"],
        since="2024-01-01",
        as_of="2024-02-29T23:59:59Z",
    )
    assert handle["rows"] == 2
    rows = box.artifact(handle["id"], as_="table")
    assert [row["form"] for row in rows] == ["10-K", "8-K"]
    assert rows[0]["cik"] == "0000320193"
    assert rows[0]["primary_document_url"] == (
        "https://www.sec.gov/Archives/edgar/data/320193/000032019324000001/a.htm"
    )
    assert handle["provenance"]["args"]["source"] == "sec"
    assert handle["provenance"]["args"]["feed"] == "edgar"
    assert handle["provenance"]["args"]["as_of"] == "2024-02-29T23:59:59Z"
    assert (tmp_path / "data" / "filings").exists()

    calls.clear()
    later = box.filings("0000320193", as_of="2024-12-31T21:00:00Z")
    assert later["rows"] == 4
    assert calls == []

    empty = box.filings("AAPL", forms=["13F"], as_of=AS_OF)
    assert empty["rows"] == 0
    assert empty["columns"] == [
        "cik",
        "form",
        "filing_date",
        "acceptance_datetime",
        "accession_number",
        "primary_document_url",
    ]
    assert box.artifact(empty["id"], as_="table") == []


def test_filings_missing_contact_is_structured(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    monkeypatch.setattr(KeyStore, "get", lambda self, provider, env_var: None)
    box = _box(tmp_path)
    with pytest.raises(ToolUnavailable) as missing:
        box.filings("AAPL", as_of="2024-12-31T21:00:00Z")
    assert "needs SEC_USER_AGENT" in str(missing.value)


def test_sources_list_includes_fred_and_edgar(tmp_path) -> None:
    box = _box(tmp_path)
    sources = {source["name"]: source for source in box.sources()}
    assert sources["fred"]["requires_key"] is True
    assert sources["edgar"]["requires_key"] is False
    assert "SEC_USER_AGENT" in sources["edgar"]["notes"]


def test_rate_limiter_caps_at_ten_per_second_with_fake_clock() -> None:
    now = [0.0]

    def clock() -> float:
        return now[0]

    def sleep(delay: float) -> None:
        now[0] += delay

    limiter = RateLimiter(10.0, clock=clock, sleep=sleep)
    times: list[float] = []
    for _ in range(25):
        limiter.wait()
        times.append(now[0])
    gaps = [b - a for a, b in zip(times, times[1:], strict=False)]
    assert all(gap >= 0.1 - 1e-9 for gap in gaps)
    for moment in times:
        in_window = [t for t in times if moment <= t < moment + 1.0]
        assert len(in_window) <= 10
