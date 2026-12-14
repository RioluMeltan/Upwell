"""The toolbox is the one implementation behind CLI, MCP and agent."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from upwell.domain.core.clock import FixedClock
from upwell.domain.core.errors import ArtifactNotFound, InstrumentNotFound
from upwell.mcp.toolbox import Toolbox

FIXED = FixedClock(datetime(2026, 12, 14, 9, 0, tzinfo=UTC))
AS_OF = "2024-12-31T21:00:00Z"


@pytest.fixture()
def box(tmp_path):
    toolbox = Toolbox(tmp_path, clock=FIXED)
    toolbox.open_run("test")
    return toolbox


def test_construction_installs_the_offline_fixture(tmp_path) -> None:
    Toolbox(tmp_path, clock=FIXED)
    assert (tmp_path / "data" / "bars").is_dir()
    assert list((tmp_path / "data" / "bars").rglob("*.parquet"))


def test_bars_returns_an_artifact_handle(box) -> None:
    handle = box.bars(["SPY"], "2024-01-01", "2024-01-31", AS_OF)
    assert handle["kind"] == "table"
    assert handle["rows"] > 0
    assert handle["provenance"]["tool"] == "bars"
    assert handle["provenance"]["data_hash"]


def test_unknown_symbol_is_refused(box) -> None:
    with pytest.raises(InstrumentNotFound):
        box.bars(["NOPE"], "2024-01-01", "2024-01-31", AS_OF)


def test_calendar_carries_the_annualisation_count(box) -> None:
    handle = box.calendar("us", "2024-01-01", "2024-12-31")
    assert handle["rows"] == 252
    assert handle["provenance"]["args"]["annualisation"] == 252


def test_backtest_reads_a_bars_artifact_and_writes_a_result(box) -> None:
    bars = box.bars(["SPY"], "2024-01-01", "2024-12-31", AS_OF)
    output = box.backtest(bars["id"], params={"lookback": 20})
    result = output["result"]
    assert result["spec"]["annualisation"] == 252
    assert result["metrics"]["sharpe"] is not None
    assert box.artifact(result["equity"], as_="table")
    report = box.artifact(output["result_artifact"], as_="json")
    assert report["run_id"] == box.run.run_id


def test_crypto_backtest_annualises_on_365(box) -> None:
    bars = box.bars(["BTC-USD"], "2024-01-01", "2024-12-31", "2024-12-31T23:59:59Z")
    result = box.backtest(bars["id"])["result"]
    assert result["spec"]["annualisation"] == 365


def test_artifact_views(box) -> None:
    bars = box.bars(["SPY"], "2024-01-01", "2024-01-31", AS_OF)
    assert box.artifact(bars["id"], as_="meta")["id"] == bars["id"]
    assert box.artifact(bars["id"], as_="path").endswith(".parquet")
    assert box.artifact(bars["id"], as_="table")
    with pytest.raises(ArtifactNotFound):
        box.artifact("art_nope")


def test_artifacts_are_found_across_runs(box) -> None:
    bars = box.bars(["SPY"], "2024-01-01", "2024-01-31", AS_OF)
    box.finish("ok")
    box.open_run("second")
    assert box.artifact(bars["id"], as_="meta")["id"] == bars["id"]


def test_exec_runs_python_and_reports_files(box) -> None:
    output = box.execute("print('hi')\nopen('out.txt','w').write('x')")
    assert output["exit_code"] == 0
    assert "hi" in output["stdout"]
    assert output["files"][0]["path"] == "out.txt"
    assert output["timed_out"] is False


def test_exec_times_out(box) -> None:
    output = box.execute("import time; time.sleep(2)", timeout_s=1)
    assert output["timed_out"] is True
    assert output["exit_code"] is None


def test_sweep_records_every_trial_and_deflates(box) -> None:
    bars = box.bars(["SPY"], "2024-01-01", "2024-12-31", AS_OF)
    result = box.sweep(bars["id"], {"lookback": [5, 10, 20]})
    assert result["n_trials"] == 3
    assert result["objective"] == "sharpe"
    assert result["best"]["metrics"]["n_trials"] == 3
    assert result["best"]["metrics"]["dsr"] is not None
    trials = box.artifact(result["trials"]["id"], as_="table")
    assert [row["trial"] for row in trials] == [0, 1, 2]


def test_finish_records_the_run(box) -> None:
    bars = box.bars(["SPY"], "2024-01-01", "2024-01-31", AS_OF)
    finished = box.finish("ok")
    assert finished.status == "ok"
    assert bars["id"] in finished.artifacts
    assert box.ledger.get(finished.run_id).calls >= 1
